#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Train the paper's multi-step Mars ozone forecasting model.

The default configuration reproduces the frozen three-position additive
shared-gate model. Dataset files are supplied separately and selected with
``--data-root``. Run ``python src/train.py --help`` for all options.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import importlib.machinery
import importlib.util
import json
import math
import os
import re
import shutil
import sys
import time
import traceback
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

try:
    import netCDF4
except Exception as exc:  # pragma: no cover - 环境缺失时明确报错
    netCDF4 = None
    _NETCDF_IMPORT_ERROR = exc
else:
    _NETCDF_IMPORT_ERROR = None

try:
    from scipy.interpolate import interp1d
except Exception:  # pragma: no cover
    interp1d = None

from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# 与平台一致的常量
# ---------------------------------------------------------------------------
MARS_CHECKPOINT_SCHEMA = "astraatmos_mars_forecast_checkpoint_v1"
OPENMARS_WINDOW_POLICY = "openmars_ls_year_segments_v2"
MARS_LEGACY_SPLIT_POLICY = "legacy_compatibility"
STRICT_TIMELINE_SPLIT_POLICY = "strict_timeline_windows_v1"
ROLLING_ORIGIN_SPLIT_POLICY = "rolling_origin_timeline_windows_v1"
# P0-5 年份外推：按火星年切分窗口（train/validation 取训练年份，test 取测试年份）
MARS_YEAR_SPLIT_POLICY = "mars_year_windows_v1"
MARS_AUXILIARY_CHANNEL_ORDER = ("U", "V", "D", "S", "T")
CHANNEL_ORDER = list(MARS_AUXILIARY_CHANNEL_ORDER)
MCD_VARS_MAP = {
    "U": ("U_Wind", "u"),
    "V": ("V_Wind", "v"),
    "D": ("Dust_Optical_Depth", "dustq"),
    "S": ("Solar_Flux_DN", "fluxsurf_dn_sw"),
    "T": ("Temperature", "temp"),
}
SPLIT_RATIO_KEYS = ("train_ratio", "validation_ratio", "test_ratio")

SCRIPT_DIR = Path(__file__).resolve().parent
REPOSITORY_ROOT = SCRIPT_DIR.parent
DEFAULT_DATA_ROOT = REPOSITORY_ROOT / "data"
DEFAULT_MAIN_CONFIG = SCRIPT_DIR / "main_model.json"
DEFAULT_TOPOGRAPHY = Path("topography") / "project_assets" / "mola_topography_5deg.nc"
DEFAULT_REFERENCE_CHECKPOINT = REPOSITORY_ROOT / "data" / "reference_checkpoint.pth"

_LOG_HANDLE = None
_LOG_PATH: Path | None = None


class MarsDataError(ValueError):
    """数据不满足训练契约。"""


class TrainingSplitError(ValueError):
    """时间划分不合法。"""


# ---------------------------------------------------------------------------
# 日志
# ---------------------------------------------------------------------------
def _log(msg: str) -> None:
    print(msg, flush=True)
    if _LOG_HANDLE is not None:
        _LOG_HANDLE.write(msg + "\n")
        _LOG_HANDLE.flush()


def _set_log(path: Path) -> None:
    global _LOG_HANDLE, _LOG_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    _LOG_HANDLE = open(path, "w", encoding="utf-8")
    _LOG_PATH = path


def _close_log() -> None:
    global _LOG_HANDLE
    if _LOG_HANDLE is not None:
        _LOG_HANDLE.close()
        _LOG_HANDLE = None


class _Chdir:
    """中文路径下 netCDF4 需用相对路径读取：进入数据根目录再打开文件。"""

    def __init__(self, path: Any) -> None:
        self.path = str(path)
        self.previous: str | None = None

    def __enter__(self) -> "_Chdir":
        self.previous = os.getcwd()
        os.chdir(self.path)
        return self

    def __exit__(self, *exc: Any) -> None:
        if self.previous:
            os.chdir(self.previous)


# ---------------------------------------------------------------------------
# 时间划分（逐行复刻 services/training_split.py）
# ---------------------------------------------------------------------------
def normalize_split_ratios(raw: dict[str, Any] | None, *, require_unity: bool = True) -> dict[str, float]:
    values: dict[str, float] = {}
    for key in SPLIT_RATIO_KEYS:
        value = float((raw or {}).get(key, {"train_ratio": 0.7, "validation_ratio": 0.2, "test_ratio": 0.1}[key]))
        if not math.isfinite(value) or value < 0 or (value == 0 and key != "validation_ratio"):
            raise TrainingSplitError(f"{key} must be finite and non-negative")
        values[key] = value
    if require_unity and abs(sum(values.values()) - 1.0) > 1e-6:
        raise TrainingSplitError("train_ratio, validation_ratio and test_ratio must sum to 1")
    if values["train_ratio"] <= 0 or values["test_ratio"] <= 0:
        raise TrainingSplitError("train_ratio and test_ratio must be positive")
    return values


def split_sample_ranges(sample_count: int, ratios: dict[str, float]) -> dict[str, tuple[int, int]]:
    count = int(sample_count)
    if count < 3:
        raise TrainingSplitError("at least three samples are required")
    normalized = normalize_split_ratios(ratios)
    exact = [normalized[key] * count for key in SPLIT_RATIO_KEYS]
    sizes = [int(value) for value in exact]
    remainder = count - sum(sizes)
    order = sorted(range(3), key=lambda index: (exact[index] - sizes[index], -index), reverse=True)
    for index in order[:remainder]:
        sizes[index] += 1
    if sizes[0] < 1 or sizes[2] < 1 or (normalized["validation_ratio"] > 0 and sizes[1] < 1):
        raise TrainingSplitError("train and test splits must contain samples; validation may be empty")
    ranges = {}
    start = 0
    for key, size in zip(SPLIT_RATIO_KEYS, sizes):
        ranges[key.removesuffix("_ratio")] = (start, start + size)
        start += size
    return ranges


def strict_window_split_metadata(
    time_count: int,
    window: int,
    horizon: int,
    ratios: dict[str, float],
) -> dict[str, Any]:
    window, horizon = int(window), int(horizon)
    if window <= 0 or horizon <= 0:
        raise TrainingSplitError("window and horizon must be positive")
    legal_starts = list(range(0, int(time_count) - window - horizon + 1))
    if not legal_starts:
        raise TrainingSplitError("no complete windows are available")
    normalized = normalize_split_ratios(ratios)
    active_names = ["train"]
    if normalized["validation_ratio"] > 0:
        active_names.append("validation")
    active_names.append("test")
    boundary_gap = window + horizon - 1
    usable_count = len(legal_starts) - (len(active_names) - 1) * boundary_gap
    if usable_count < len(active_names):
        raise TrainingSplitError("not enough non-overlapping windows for the requested strict splits")
    if len(active_names) == 3:
        sample_ranges = split_sample_ranges(usable_count, normalized)
        counts = {name: int(right - left) for name, (left, right) in sample_ranges.items()}
    else:  # pragma: no cover - 本任务恒为三段
        raise TrainingSplitError("only three-way strict split is supported here")
    selected: dict[str, list[int]] = {}
    cursor = 0
    for index, name in enumerate(("train", "validation", "test")):
        count = counts.get(name, 0)
        selected[name] = legal_starts[cursor:cursor + count]
        cursor += count
        if name in active_names and name != active_names[-1]:
            cursor += boundary_gap
    if cursor > len(legal_starts) or any(not selected[name] for name in active_names):
        raise TrainingSplitError("requested ratios cannot produce non-overlapping splits")
    metadata: dict[str, Any] = {"policy": STRICT_TIMELINE_SPLIT_POLICY, "window": window, "horizon": horizon}
    for name in ("train", "validation", "test"):
        starts = selected[name]
        raw_start = min(starts) if starts else None
        raw_end = max(starts) + window + horizon if starts else None
        runs: list[list[int]] = []
        for start in starts:
            if runs and start == runs[-1][1]:
                runs[-1][1] = start + 1
            else:
                runs.append([start, start + 1])
        metadata[name] = {
            "raw_start": int(raw_start) if raw_start is not None else None,
            "raw_end": int(raw_end) if raw_end is not None else None,
            "window_count": int(len(starts)),
            "window_ranges": runs,
            "input_time_start": int(min(starts)) if starts else None,
            "input_time_end": int(max(starts) + window) if starts else None,
            "target_time_start": int(min(starts) + window) if starts else None,
            "target_time_end": int(max(starts) + window + horizon) if starts else None,
        }
    return metadata


def origin_window_split_metadata(
    time_count: int,
    window: int,
    horizon: int,
    ratios: dict[str, float],
    origin_ratio: float,
) -> dict[str, Any]:
    """Rolling-origin 时间前推划分（论文复核 P1）。

    ``origin_ratio`` 表示 test 段第一个窗口起点占合法窗口起点总数的比例；
    validation/test 的窗口数仍按 ratios 的 validation_ratio/test_ratio 在
    「可分配窗口数」上取整（与冻结 70/15/15 的 strict 划分整数化一致），
    train 从第 0 个合法起点铺满 validation 之前，test 之后的尾部窗口全部丢弃。
    三段之间保留 boundary_gap = window + horizon - 1 个窗口起点，保证窗口不跨界。
    """
    window, horizon = int(window), int(horizon)
    if window <= 0 or horizon <= 0:
        raise TrainingSplitError("window and horizon must be positive")
    legal_starts = list(range(0, int(time_count) - window - horizon + 1))
    if not legal_starts:
        raise TrainingSplitError("no complete windows are available")
    normalized = normalize_split_ratios(ratios, require_unity=False)
    origin = float(origin_ratio)
    if not math.isfinite(origin) or not 0.0 < origin < 1.0:
        raise TrainingSplitError("split_origin_ratio must be finite and in (0, 1)")
    active_names = ["train"]
    if normalized["validation_ratio"] > 0:
        active_names.append("validation")
    active_names.append("test")
    if len(active_names) != 3:
        raise TrainingSplitError("only three-way strict split is supported here")
    if normalized["validation_ratio"] + normalized["test_ratio"] >= 1.0 - 1e-12:
        raise TrainingSplitError("validation_ratio + test_ratio must be below 1 for origin splits")
    boundary_gap = window + horizon - 1
    total = len(legal_starts)
    usable_count = total - (len(active_names) - 1) * boundary_gap
    if usable_count < len(active_names):
        raise TrainingSplitError("not enough non-overlapping windows for the requested origin splits")
    allocation = split_sample_ranges(
        usable_count,
        {
            "train_ratio": float(max(0.0, 1.0 - normalized["validation_ratio"] - normalized["test_ratio"])),
            "validation_ratio": normalized["validation_ratio"],
            "test_ratio": normalized["test_ratio"],
        },
    )
    validation_size = int(allocation["validation"][1] - allocation["validation"][0])
    test_size = int(allocation["test"][1] - allocation["test"][0])
    test_start = int(round(origin * total))
    test_end = test_start + test_size
    validation_start = test_start - boundary_gap - validation_size
    train_count = validation_start - boundary_gap
    if train_count < 1:
        raise TrainingSplitError("split_origin_ratio too small: no room for the train split")
    if test_end > total:
        raise TrainingSplitError(
            f"split_origin_ratio too large: test segment needs {test_end} window starts, "
            f"but only {total} are available"
        )
    selected = {
        "train": legal_starts[:train_count],
        "validation": legal_starts[validation_start:validation_start + validation_size],
        "test": legal_starts[test_start:test_end],
    }
    metadata: dict[str, Any] = {
        "policy": ROLLING_ORIGIN_SPLIT_POLICY,
        "window": window,
        "horizon": horizon,
        "split_origin_ratio": origin,
        "legal_window_count": int(total),
        "usable_window_count": int(usable_count),
        "boundary_gap": int(boundary_gap),
        "test_start_index": int(test_start),
        "dropped_tail_windows": int(total - test_end),
    }
    for name in ("train", "validation", "test"):
        starts = selected[name]
        raw_start = min(starts) if starts else None
        raw_end = max(starts) + window + horizon if starts else None
        runs: list[list[int]] = []
        for start in starts:
            if runs and start == runs[-1][1]:
                runs[-1][1] = start + 1
            else:
                runs.append([start, start + 1])
        metadata[name] = {
            "raw_start": int(raw_start) if raw_start is not None else None,
            "raw_end": int(raw_end) if raw_end is not None else None,
            "window_count": int(len(starts)),
            "window_ranges": runs,
            "input_time_start": int(min(starts)) if starts else None,
            "input_time_end": int(max(starts) + window) if starts else None,
            "target_time_start": int(min(starts) + window) if starts else None,
            "target_time_end": int(max(starts) + window + horizon) if starts else None,
        }
    return metadata


# ---------------------------------------------------------------------------
# 数据集身份（复刻 services/mars_dataset_identity.py）
# ---------------------------------------------------------------------------
# P0-5 年份外推（mars_year_windows_v1）
# ---------------------------------------------------------------------------
def mars_year_ranges(blocks: Any, count: int) -> dict[int, tuple[int, int]]:
    """把按文件切分的 MarsYearBlock 合并成每个火星年的连续 timeline 区间。

    OpenMARS 一年会跨多个 nc 文件（MY27 有 23 个 block），这些 block 在时间上首尾相接，
    所以按年份取 min(start)/max(end) 得到该年完整区间；中间没有空洞。
    """
    ranges: dict[int, tuple[int, int]] = {}
    for block in blocks:
        year = int(block.mars_year)
        start = max(0, int(block.start))
        end = min(int(count), int(block.end))
        if end <= start:
            continue
        if year in ranges:
            left, right = ranges[year]
            ranges[year] = (min(left, start), max(right, end))
        else:
            ranges[year] = (start, end)
    return ranges


def year_window_split_metadata(
    count: int,
    window: int,
    horizon: int,
    year_ranges: dict[int, tuple[int, int]],
    train_years: list[int],
    test_years: list[int],
    *,
    validation_ratio: float,
    test_max_windows: int = 1000,
) -> dict[str, Any]:
    """按火星年切分：train/validation 取训练年份（validation = 训练年份时间序列末尾的一段），
    test 取测试年份。测试年份窗口数超过 test_max_windows 时做等间隔抽样，控制内存。

    返回结构与 strict_window_split_metadata 一致（policy + train/validation/test 三段描述），
    额外带 train_years/test_years/validation_ratio/test_stride/year_ranges 用于记录。
    """
    window, horizon = int(window), int(horizon)
    train_years = [int(year) for year in train_years]
    test_years = [int(year) for year in test_years]
    missing = [year for year in (*train_years, *test_years) if year not in year_ranges]
    if missing:
        raise TrainingSplitError(
            f"requested Mars years not present in the dataset: {missing}; "
            f"available={sorted(year_ranges)}"
        )
    overlap = sorted(set(train_years) & set(test_years))
    if overlap:
        raise TrainingSplitError(f"train and test Mars years must be disjoint, got overlap={overlap}")

    def year_pool(years: list[int]) -> list[int]:
        starts: list[int] = []
        for year in years:
            left, right = year_ranges[year]
            first = int(left)
            last = int(right) - window - horizon
            if last < first:
                raise TrainingSplitError(
                    f"Mars year MY{year} has no complete window: span=[{left}, {right}) "
                    f"window+horizon={window + horizon}"
                )
            starts.extend(range(first, last + 1))
        return starts

    train_pool = year_pool(train_years)
    test_pool = year_pool(test_years)
    if len(train_pool) < 2:
        raise TrainingSplitError(f"not enough training windows for a year split: {len(train_pool)}")
    if not test_pool:
        raise TrainingSplitError("empty test pool for a year split")

    ratio = min(max(float(validation_ratio), 0.0), 0.9)
    validation_count = 0
    if ratio > 0.0:
        validation_count = int(round(len(train_pool) * ratio))
        validation_count = max(1, min(validation_count, len(train_pool) - 1))
    train_starts = train_pool[: len(train_pool) - validation_count]
    validation_starts = train_pool[len(train_pool) - validation_count :]

    stride = 1
    max_windows = int(test_max_windows or 0)
    if max_windows > 0 and len(test_pool) > max_windows:
        stride = int(math.ceil(len(test_pool) / float(max_windows)))
    test_starts = test_pool[::stride]

    def describe(starts: list[int], stride_value: int = 1) -> dict[str, Any]:
        first = int(starts[0])
        last = int(starts[-1])
        return {
            "raw_start": first,
            "raw_end": last + window + horizon,
            "window_count": int(len(starts)),
            "stride": int(stride_value),
            "window_ranges": [[first, last + 1]],
            "window_starts": [int(start) for start in starts],
            "input_time_start": first,
            "input_time_end": last + window,
            "target_time_start": first + window,
            "target_time_end": last + window + horizon,
        }

    return {
        "policy": MARS_YEAR_SPLIT_POLICY,
        "train_years": train_years,
        "test_years": test_years,
        "validation_ratio": float(ratio),
        "test_stride": int(stride),
        "year_ranges": {int(year): [int(left), int(right)] for year, (left, right) in sorted(year_ranges.items())},
        "train": describe(train_starts),
        "validation": describe(validation_starts) if validation_starts else describe(train_starts),
        "test": describe(test_starts, stride_value=stride),
    }


# ---------------------------------------------------------------------------
def _natural_key(value: Any) -> list[Any]:
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"([0-9]+)", str(value))]


def file_manifest_for_directory(directory: Any) -> list[dict[str, Any]]:
    entries = []
    for path in sorted(Path(directory).glob("*.nc"), key=_natural_key):
        stat = path.stat()
        entries.append({"name": path.name, "size": int(stat.st_size), "mtime_ns": int(stat.st_mtime_ns)})
    return entries


def canonical_dataset_identity(*, training_dataset: Any, openmars_dir: Any = None, mcd_dir: Any = None) -> dict[str, Any]:
    dataset = str(training_dataset or "openmars_mcd").strip().lower()
    if dataset != "openmars_mcd":
        raise ValueError(f"local script only supports openmars_mcd, got {training_dataset!r}")
    directories = [str(Path(openmars_dir).expanduser().resolve()), str(Path(mcd_dir).expanduser().resolve())]
    manifest = [
        {"root": root, **entry}
        for root, directory in zip(("openmars", "mcd"), directories)
        for entry in file_manifest_for_directory(directory)
    ]
    payload = {"openmars_dir": directories[0], "mcd_dir": directories[1], "files": manifest}
    import hashlib

    fingerprint = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return {
        "dataset_id": dataset,
        "planet": "mars",
        "source_type": "openmars_mcd",
        "data_directories": directories,
        "file_manifest": manifest,
        "dataset_fingerprint": fingerprint,
        "data_dir": directories[-1],
    }


# ---------------------------------------------------------------------------
# Mars 数据读取（复刻 services/mars_data_service.py 的 openmars_mcd 路径）
# ---------------------------------------------------------------------------
def _clean(value: Any) -> np.ndarray:
    array = np.asanyarray(value)
    if np.ma.isMaskedArray(array) and np.any(np.ma.getmaskarray(array)):
        raise MarsDataError("Mars data contains masked or missing values; complete finite fields are required")
    try:
        result = np.asarray(array, dtype=np.float32)
    except (TypeError, ValueError, OverflowError) as exc:
        raise MarsDataError("Mars data contains non-numeric values") from exc
    if not np.all(np.isfinite(result)):
        raise MarsDataError("Mars data contains NaN or Inf values")
    return result


def _raw_ls(dataset: Any, path: Path, *, required: bool = False) -> np.ndarray | None:
    for name in ("LS", "Ls", "ls"):
        if name in dataset.variables:
            return _clean(dataset.variables[name][:]).reshape(-1)
    if required:
        raise MarsDataError(f"Missing Ls variable in {path}")
    return None


def _unwrap(values: Any) -> np.ndarray:
    raw = np.asarray(values, dtype=np.float32).reshape(-1)
    out = raw.copy()
    offset = 0.0
    for index in range(1, len(out)):
        if raw[index] < raw[index - 1] - 180.0:
            offset += 360.0
        out[index] += offset
    return out


def _expand_ls(dataset: Any, path: Path, variable_name: str) -> np.ndarray:
    values = _raw_ls(dataset, path, required=True)
    shape = dataset.variables[variable_name].shape
    if len(shape) < 4:
        if len(values) < int(shape[0]):
            raise MarsDataError(f"Not enough Ls values in {path}")
        return values[: int(shape[0])]
    solar_count, hour_count = int(shape[0]), int(shape[1])
    if len(values) == solar_count * hour_count:
        return values
    if len(values) < solar_count:
        raise MarsDataError(f"Not enough Ls values in {path}")
    expanded = np.zeros(solar_count * hour_count, dtype=np.float32)
    for index in range(solar_count):
        start = float(values[index])
        if index < solar_count - 1:
            end = float(values[index + 1])
            if end < start:
                end += 360.0
        else:
            step = float(values[1] - values[0]) if solar_count > 1 else 0.5
            if step <= 0:
                step += 360.0
            end = start + step
        expanded[index * hour_count:(index + 1) * hour_count] = np.linspace(start, end, hour_count, endpoint=False)
    return expanded % 360.0


def _merge_hours(value: Any) -> np.ndarray:
    array = _clean(value)
    if array.ndim == 4:
        return array.reshape(array.shape[0] * array.shape[1], array.shape[2], array.shape[3])
    if array.ndim == 3:
        return array
    raise MarsDataError(f"Expected MCD variable to be 3D or 4D, got shape {array.shape}")


def _coords(dataset: Any) -> tuple[np.ndarray | None, np.ndarray | None]:
    lat_name = "lat" if "lat" in dataset.variables else "latitude" if "latitude" in dataset.variables else None
    lon_name = "lon" if "lon" in dataset.variables else "longitude" if "longitude" in dataset.variables else None
    if not lat_name or not lon_name:
        return None, None

    def axis(name: str) -> np.ndarray:
        return _clean(dataset.variables[name][:])

    return axis(lat_name), axis(lon_name)


def _mars_years_from_name(path: Path) -> tuple[int, ...]:
    matches = re.findall(r"(?:^|[_-])MY(\d{1,3})(?=[_\.-]|$)", path.name, re.IGNORECASE)
    if not matches:
        raise MarsDataError(f"Unable to identify Mars year from data file: {path.name}")
    return tuple(int(year) for year in matches)


def _openmars_year_segments(path: Path, ls: np.ndarray, start: int) -> tuple["MarsYearSegment", ...]:
    years = _mars_years_from_name(path)
    if not np.all(np.isfinite(ls)) or np.any(ls < 0) or np.any(ls > 360):
        raise MarsDataError(f"OpenMARS Ls must be finite and within 0..360 in {path.name}")
    differences = np.diff(ls)
    if np.any((differences < 0) & (differences >= -180.0)):
        raise MarsDataError(f"OpenMARS Ls moves backwards without a year wrap in {path.name}")
    cuts = np.flatnonzero(differences < -180.0) + 1
    first_year = years[0]
    if len(years) > 1 and (years[-1] != first_year + len(cuts) or any(a > b for a, b in zip(years, years[1:]))):
        raise MarsDataError(f"OpenMARS filename Mars years disagree with Ls year boundaries in {path.name}")
    edges = [0, *cuts.tolist(), len(ls)]
    return tuple(
        MarsYearSegment(first_year + index, start + left, start + right, path, left, right)
        for index, (left, right) in enumerate(zip(edges, edges[1:]))
    )


@dataclass(frozen=True)
class MarsYearSegment:
    mars_year: int
    start: int
    end: int
    source_file: Path
    file_start: int
    file_end: int

    def to_metadata(self) -> dict[str, Any]:
        return {
            "mars_year": self.mars_year,
            "start": self.start,
            "end": self.end,
            "source_file": self.source_file.name,
            "file_start": self.file_start,
            "file_end": self.file_end,
        }


@dataclass(frozen=True)
class MarsYearBlock:
    mars_year: int
    start: int
    end: int
    source_files: tuple[str, ...]
    segments: tuple[MarsYearSegment, ...] = ()


@dataclass(frozen=True)
class MarsArrays:
    ozone: np.ndarray
    ls: np.ndarray | None
    features: dict[str, np.ndarray]
    latitude: np.ndarray | None
    longitude: np.ndarray | None
    dataset_id: str
    source_type: str
    data_dir: Path
    manifest: tuple[dict[str, Any], ...]
    fingerprint: str
    blocks: tuple[MarsYearBlock, ...]
    data_directories: tuple[Path, ...]


@dataclass
class MarsScaledVolume:
    values: np.ndarray            # (T, H, W, C) float32，已标准化
    y_scaled: np.ndarray          # (T, H, W) float32
    ls: np.ndarray | None
    y_mean: float
    y_std: float
    height: int
    width: int
    latitude: np.ndarray | None
    longitude: np.ndarray | None
    split_idx: int
    input_means: tuple[np.ndarray, ...]
    input_stds: tuple[np.ndarray, ...]
    dataset_id: str
    source_type: str
    data_dir: Path
    manifest: tuple[dict[str, Any], ...]
    fingerprint: str
    sample_starts: np.ndarray
    sample_mars_years: tuple[int, ...]
    blocks: tuple[MarsYearBlock, ...]
    train_sample_end: int
    data_directories: tuple[Path, ...]
    split_ranges: dict[str, dict[str, Any]]
    split_window_starts: dict[str, tuple[int, ...]]
    split_policy: str
    split_origin_ratio: float | None = None
    dropped_tail_windows: int | None = None
    split_years: dict[str, Any] | None = None
    input_channel_order: tuple[str, ...] = ()
    target_mode: str = "absolute"
    target_offset: np.ndarray | None = None
    climatology_inputs: bool = False
    climatology_channel_stats: dict[str, float] | None = None
    input_standardization: str = "per_point"


def parse_channels(value: Any) -> list[str]:
    if value is None:
        raw: list[Any] = []
    elif isinstance(value, str):
        try:
            parsed = json.loads(value) if value.strip().startswith("[") else None
        except Exception:
            parsed = None
        raw = parsed if isinstance(parsed, list) else value.replace("+", ",").split(",")
    elif isinstance(value, (list, tuple, set)):
        raw = list(value)
    else:
        raw = []
    selected = {str(item).strip().upper() for item in raw if str(item).strip()}
    return [channel for channel in CHANNEL_ORDER if channel in selected]


def parse_zero_input_channels(value: Any, available: list[str]) -> list[str]:
    """解析输入通道置零清单，并按输入通道规范顺序返回。

    仅允许 available 中的通道名；空串/None 表示不置零。
    """
    if value is None:
        raw: list[Any] = []
    elif isinstance(value, str):
        raw = [item for item in re.split(r"[,，+;\s]+", value) if item.strip()]
    elif isinstance(value, (list, tuple, set)):
        raw = list(value)
    else:
        raw = []
    requested = {str(item).strip().upper() for item in raw if str(item).strip()}
    unknown = sorted(requested - {str(channel).upper() for channel in available})
    if unknown:
        raise ValueError(
            f"zero_input_channels contains unknown channel(s) {unknown}; "
            f"available input channels: {available}"
        )
    return [channel for channel in available if str(channel).upper() in requested]


def load_openmars(directory: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, tuple[MarsYearSegment, ...]]:
    ozone_parts, ls_parts = [], []
    latitude = longitude = None
    segments: list[MarsYearSegment] = []
    start = 0
    for path in sorted(Path(directory).glob("*.nc"), key=_natural_key):
        with netCDF4.Dataset(str(path)) as ds:
            if "o3col" not in ds.variables:
                continue
            ozone = _clean(ds.variables["o3col"][:])
            if ozone.ndim == 4:
                ozone = np.nanmean(ozone, axis=1)
            if ozone.ndim != 3:
                raise MarsDataError(f"Invalid OpenMars o3col shape in {path}: {ozone.shape}")
            file_latitude, file_longitude = _coords(ds)
            if not ozone_parts:
                latitude, longitude = file_latitude, file_longitude
            elif not np.array_equal(latitude, file_latitude) or not np.array_equal(longitude, file_longitude):
                raise MarsDataError(f"Spatial grid mismatch in {path}")
            raw_ls = _raw_ls(ds, path, required=True)
            if len(raw_ls) != int(ozone.shape[0]):
                raise MarsDataError(f"OpenMARS Ls length does not match ozone time steps in {path.name}")
            segments.extend(_openmars_year_segments(path, raw_ls, start))
            ozone_parts.append(ozone)
            ls_parts.append(raw_ls)
            start += int(ozone.shape[0])
    if not ozone_parts:
        raise FileNotFoundError(f"No OpenMars .nc files found in {directory}")
    ozone = _clean(np.concatenate(ozone_parts, axis=0))
    ls = np.concatenate(ls_parts, axis=0).astype(np.float32).reshape(-1)
    count = min(len(ozone), len(ls))
    return ozone[:count], ls[:count], latitude, longitude, tuple(segments)


def load_mcd_features(directory: Path, selected: list[str], target_ls: np.ndarray) -> dict[str, np.ndarray]:
    if not selected:
        return {}
    if interp1d is None:
        raise RuntimeError("scipy is required for MCD interpolation (pip install scipy)")
    mcd_ls_parts: list[np.ndarray] = []
    parts: dict[str, list[np.ndarray]] = {MCD_VARS_MAP[ch][1]: [] for ch in selected}
    first = MCD_VARS_MAP[selected[0]][0]
    for path in sorted(Path(directory).glob("*.nc"), key=_natural_key):
        with netCDF4.Dataset(str(path)) as ds:
            if first not in ds.variables:
                continue
            missing = [MCD_VARS_MAP[ch][0] for ch in selected if MCD_VARS_MAP[ch][0] not in ds.variables]
            if missing:
                raise MarsDataError(f"MCD file {path} is missing variables: {missing}")
            for ch in selected:
                name, short = MCD_VARS_MAP[ch]
                parts[short].append(_merge_hours(ds.variables[name][:]))
            mcd_ls_parts.append(_expand_ls(ds, path, first))
    if not mcd_ls_parts:
        raise FileNotFoundError(f"No usable MCD files found in {directory}")
    mcd_ls = _unwrap(np.concatenate(mcd_ls_parts, axis=0))
    order = np.argsort(mcd_ls)
    mcd_ls_sorted = mcd_ls[order]
    features = {}
    for short, values in parts.items():
        concatenated = np.concatenate(values, axis=0)[order]
        features[short] = _clean(
            interp1d(mcd_ls_sorted, concatenated, axis=0, bounds_error=False, fill_value="extrapolate")(target_ls)
        )
    return features


def make_year_blocks(data: MarsArrays, segments: tuple[MarsYearSegment, ...]) -> tuple[MarsYearBlock, ...]:
    expected = sum(segment.end - segment.start for segment in segments)
    if expected != len(data.ozone):
        raise MarsDataError(
            "Mars-year file lengths do not match the aligned data timeline: "
            f"files={expected}, timeline={len(data.ozone)}"
        )
    return tuple(
        MarsYearBlock(
            mars_year=segment.mars_year,
            start=segment.start,
            end=segment.end,
            source_files=(segment.source_file.name,),
            segments=(segment,),
        )
        for segment in segments
    )


def load_mars_arrays(*, openmars_dir: Any, mcd_dir: Any, selected_channels: Any) -> MarsArrays:
    identity = canonical_dataset_identity(training_dataset="openmars_mcd", openmars_dir=openmars_dir, mcd_dir=mcd_dir)
    selected = parse_channels(selected_channels)
    openmars_path = Path(openmars_dir).expanduser()
    ozone, ls, latitude, longitude, segments = load_openmars(openmars_path)
    features = load_mcd_features(Path(mcd_dir).expanduser(), selected, _unwrap(ls))
    data = MarsArrays(
        ozone=ozone,
        ls=ls,
        features=features,
        latitude=latitude,
        longitude=longitude,
        dataset_id="openmars_mcd",
        source_type="openmars_mcd",
        data_dir=Path(mcd_dir).expanduser().resolve(),
        manifest=tuple(identity["file_manifest"]),
        fingerprint=identity["dataset_fingerprint"],
        blocks=(),
        data_directories=tuple(Path(value) for value in identity["data_directories"]),
    )
    return MarsArrays(**{**data.__dict__, "blocks": make_year_blocks(data, segments)})


def prepare_scaled_volume(
    *,
    openmars_dir: Any,
    mcd_dir: Any,
    selected_channels: Any,
    window: int,
    horizon: int,
    split_ratios: dict[str, Any],
    split_origin_ratio: float | None = None,
    normalization: dict[str, Any] | None = None,
    year_split: dict[str, Any] | None = None,
    target_mode: str = "absolute",
    climatology_inputs: bool = False,
    input_standardization: str = "per_point",
) -> MarsScaledVolume:
    data = load_mars_arrays(openmars_dir=openmars_dir, mcd_dir=mcd_dir, selected_channels=selected_channels)
    if data.ls is None:
        raise MarsDataError("Mars dataset does not contain Ls values")
    selected = parse_channels(selected_channels)
    input_channel_order = ["O3", *selected]
    arrays = [data.ozone if channel == "O3" else data.features[MCD_VARS_MAP[channel][1]] for channel in input_channel_order]
    count = min(len(array) for array in arrays)
    height = min(array.shape[1] for array in arrays)
    width = min(array.shape[2] for array in arrays)
    raw = np.stack([_clean(array[:count, :height, :width]) for array in arrays], axis=-1)
    ls = np.asarray(data.ls[:count], dtype=np.float32).reshape(-1)
    legal_starts = list(range(0, count - int(window) - int(horizon) + 1))
    if not legal_starts:
        raise MarsDataError(f"No complete windows: time={count}, window={window}, horizon={horizon}")
    prepared_blocks = tuple(
        MarsYearBlock(
            mars_year=int(block.mars_year),
            start=int(block.start),
            end=min(int(block.end), count),
            source_files=block.source_files,
            segments=block.segments,
        )
        for block in data.blocks
    )
    origin_metadata: dict[str, Any] | None = None
    year_metadata: dict[str, Any] | None = None
    try:
        if year_split is not None:
            strict = year_window_split_metadata(
                count,
                int(window),
                int(horizon),
                mars_year_ranges(prepared_blocks, count),
                [int(year) for year in year_split["train_years"]],
                [int(year) for year in year_split["test_years"]],
                validation_ratio=float(year_split["validation_ratio"]),
                test_max_windows=int(year_split["test_max_windows"]),
            )
            year_metadata = strict
            split_policy = str(strict["policy"])
            # 年份模式允许 test 等间隔抽样，窗口起点不连续，必须用显式列表
            split_window_starts = {
                name: tuple(int(start) for start in strict[name].pop("window_starts"))
                for name in ("train", "validation", "test")
            }
        elif split_origin_ratio is None:
            strict = strict_window_split_metadata(count, int(window), int(horizon), split_ratios)
        else:
            strict = origin_window_split_metadata(
                count, int(window), int(horizon), split_ratios, split_origin_ratio
            )
            origin_metadata = strict
        if year_split is None:
            split_policy = str(strict["policy"])
            split_window_starts = {
                name: tuple(
                    start
                    for left, right in strict[name]["window_ranges"]
                    for start in range(int(left), int(right))
                )
                for name in ("train", "validation", "test")
            }
        split_ranges = {name: dict(strict[name]) for name in ("train", "validation", "test")}
    except TrainingSplitError:
        if split_origin_ratio is not None or year_split is not None:
            # rolling-origin / 年份外推必须显式报错，不允许静默退回 legacy 划分
            raise
        # 与平台一致：数据过少时退回 legacy 划分（本数据集不会走到这里）
        legacy_ranges = split_sample_ranges(len(legal_starts), split_ratios)
        sample_starts_all = np.asarray(legal_starts, dtype=np.int64)
        split_window_starts = {
            name: tuple(sample_starts_all[left:right].tolist())
            for name, (left, right) in legacy_ranges.items()
        }
        split_policy = MARS_LEGACY_SPLIT_POLICY
        split_ranges = {
            name: {
                "raw_start": int(sample_starts_all[left]) if right > left else None,
                "raw_end": int(sample_starts_all[right - 1] + window + horizon) if right > left else None,
                "window_count": int(right - left),
                "window_ranges": [[int(sample_starts_all[left]), int(sample_starts_all[right - 1] + 1)]] if right > left else [],
                "input_time_start": int(sample_starts_all[left]) if right > left else None,
                "input_time_end": int(sample_starts_all[right - 1] + window) if right > left else None,
                "target_time_start": int(sample_starts_all[left] + window) if right > left else None,
                "target_time_end": int(sample_starts_all[right - 1] + window + horizon) if right > left else None,
            }
            for name, (left, right) in legacy_ranges.items()
        }
    sample_starts = np.asarray(legal_starts, dtype=np.int64)
    train_starts = np.asarray(split_window_starts["train"], dtype=np.int64)
    fit_input_indices = np.unique(np.concatenate([np.arange(start, start + int(window)) for start in train_starts]))
    fit_target_indices = np.unique(
        np.concatenate([np.arange(start + int(window), start + int(window) + int(horizon)) for start in train_starts])
    )
    if input_standardization not in ("per_point", "global"):
        raise ValueError(f"input_standardization must be 'per_point' or 'global', got {input_standardization!r}")
    split_idx = min(count, int(fit_input_indices[-1]) + 1)
    scaled = np.empty_like(raw, dtype=np.float32)
    means, stds = [], []
    use_saved = normalization is not None
    _log(f"input_standardization={input_standardization}")
    for idx, channel in enumerate(input_channel_order):
        if use_saved:
            saved_idx = normalization["input_channel_order"].index(channel)
            mean = np.asarray(normalization["input_mean"][saved_idx], dtype=np.float32)
            scale = np.asarray(normalization["input_scale"][saved_idx], dtype=np.float32)
        elif input_standardization == "global":
            scaler = StandardScaler().fit(raw[fit_input_indices, ..., idx].reshape(-1, 1))
            mean = np.full((height, width), scaler.mean_[0], dtype=np.float32)
            scale = np.full((height, width), scaler.scale_[0], dtype=np.float32)
            _log(
                f"  global {channel}: mean={float(scaler.mean_[0]):.6f} "
                f"scale={float(scaler.scale_[0]):.6f}"
            )
        else:
            scaler = StandardScaler().fit(raw[fit_input_indices, ..., idx].reshape(len(fit_input_indices), -1))
            mean = scaler.mean_.reshape(height, width).astype(np.float32)
            scale = scaler.scale_.reshape(height, width).astype(np.float32)
        scaled[..., idx] = ((raw[..., idx] - mean) / (scale + 1e-6)).astype(np.float32)
        means.append(mean)
        stds.append(scale)
    mu_o3 = means[0]
    sd_o3 = stds[0]
    climatology_channel_stats: dict[str, float] | None = None
    if climatology_inputs:
        t = scaled.shape[0]
        mu_mean = float(mu_o3.mean())
        mu_std = float(mu_o3.std())
        sd_mean = float(sd_o3.mean())
        sd_std = float(sd_o3.std())
        mu_channel = ((mu_o3 - mu_mean) / (mu_std + 1e-6)).astype(np.float32)
        sd_channel = ((sd_o3 - sd_mean) / (sd_std + 1e-6)).astype(np.float32)
        scaled = np.concatenate(
            [
                scaled,
                np.broadcast_to(mu_channel, (t, height, width))[..., None],
                np.broadcast_to(sd_channel, (t, height, width))[..., None],
            ],
            axis=-1,
        ).astype(np.float32)
        input_channel_order = [*input_channel_order, "O3clim_mean", "O3clim_std"]
        means = [*means, np.zeros_like(mu_o3, dtype=np.float32), np.ones_like(sd_o3, dtype=np.float32)]
        stds = [*stds, np.ones_like(sd_o3, dtype=np.float32), np.ones_like(sd_o3, dtype=np.float32)]
        climatology_channel_stats = {
            "mu_mean": mu_mean,
            "mu_std": mu_std,
            "sd_mean": sd_mean,
            "sd_std": sd_std,
        }
    target = raw[..., 0]
    target_offset: np.ndarray | None = None
    if target_mode == "anomaly":
        y_mean = 0.0
        y_std = 1.0
        y_scaled = (target - mu_o3).astype(np.float32)
        target_offset = mu_o3.astype(np.float32)
    else:
        y_mean = float((normalization or {}).get("target_mean", target[fit_target_indices].mean()))
        y_std = float((normalization or {}).get("target_scale", target[fit_target_indices].std()))
        y_scaled = ((target - y_mean) / (y_std + 1e-6)).astype(np.float32)
    return MarsScaledVolume(
        values=scaled,
        y_scaled=y_scaled,
        ls=ls,
        y_mean=y_mean,
        y_std=y_std,
        height=height,
        width=width,
        latitude=data.latitude,
        longitude=data.longitude,
        split_idx=split_idx,
        input_means=tuple(means),
        input_stds=tuple(stds),
        dataset_id=data.dataset_id,
        source_type=data.source_type,
        data_dir=data.data_dir,
        manifest=data.manifest,
        fingerprint=data.fingerprint,
        sample_starts=sample_starts,
        sample_mars_years=tuple(
            next((int(block.mars_year) for block in data.blocks if int(block.start) <= int(start) < int(block.end)), -1)
            for start in legal_starts
        ),
        blocks=prepared_blocks,
        train_sample_end=len(train_starts),
        data_directories=data.data_directories,
        split_ranges=split_ranges,
        split_window_starts=split_window_starts,
        split_policy=split_policy,
        split_origin_ratio=float(origin_metadata["split_origin_ratio"]) if origin_metadata else None,
        dropped_tail_windows=int(origin_metadata["dropped_tail_windows"]) if origin_metadata else None,
        split_years=year_metadata,
        input_channel_order=tuple(input_channel_order),
        target_mode=target_mode,
        target_offset=target_offset,
        climatology_inputs=climatology_inputs,
        climatology_channel_stats=climatology_channel_stats,
        input_standardization=input_standardization,
    )


# ---------------------------------------------------------------------------
# 模型加载（复刻 training_backbones/user_model_runner.load_uploaded_model）
# ---------------------------------------------------------------------------
AUXILIARY_INPUT_SPECS = {
    "ls": {"required": True, "shape": ["batch", "window"], "dtype": "float32", "unit": "degree"},
    "topography": {"required": True, "shape": ["batch", 1, "height", "width"], "dtype": "float32", "unit": "meter"},
}
CONTRACT_ATTRIBUTE = "_astraatmos_auxiliary_inputs"


def load_model_module(model_path: Path) -> Any:
    path = Path(model_path)
    module_name = f"astraatmos_local_runner_{uuid.uuid4().hex}"
    loader = importlib.machinery.SourceFileLoader(module_name, str(path))
    spec = importlib.util.spec_from_loader(module_name, loader)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load uploaded model from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(module_name, None)
    return module


def build_model(module: Any, config: dict[str, Any]) -> nn.Module:
    model_spec = getattr(module, "MODEL_SPEC", None)
    if not isinstance(model_spec, dict):
        raise ValueError("MODEL_SPEC must be a dict")
    build = getattr(module, "build_model", None)
    if not callable(build):
        raise TypeError("model file must export build_model(config)")
    model = build(config)
    if not isinstance(model, nn.Module):
        raise TypeError("build_model(config) must return torch.nn.Module")
    raw_aux = model_spec.get("auxiliary_inputs", {})
    if not isinstance(raw_aux, dict):
        raise ValueError("MODEL_SPEC.auxiliary_inputs must be a dict")
    unsupported = sorted(set(raw_aux) - set(AUXILIARY_INPUT_SPECS))
    if unsupported:
        raise ValueError(f"unsupported auxiliary inputs: {unsupported}")
    contract: dict[str, dict[str, Any]] = {}
    for name in AUXILIARY_INPUT_SPECS:
        if name in raw_aux:
            actual = raw_aux[name]
            expected = AUXILIARY_INPUT_SPECS[name]
            if actual != expected:
                raise ValueError(f"MODEL_SPEC.auxiliary_inputs.{name} expected {expected!r}, got {actual!r}")
            contract[name] = dict(expected)
    setattr(model, CONTRACT_ATTRIBUTE, contract)
    return model


def requires_ls(model: nn.Module) -> bool:
    return "ls" in getattr(model, CONTRACT_ATTRIBUTE, {})


def requires_topography(model: nn.Module) -> bool:
    return "topography" in getattr(model, CONTRACT_ATTRIBUTE, {})


# 条件输入消融（--aux-mask）：把 Ls / topography 输入置零，隔离“条件信息”，
# 不删除网络分支、不改参数量、不改数据与归一化。默认 none 与冻结协议逐位一致。
AUX_MASK_MODES = ("none", "ls", "topography", "both")
_aux_mask = "none"


def set_aux_mask(mode: str) -> None:
    """设置条件输入置零模式（none / ls / topography / both）。"""
    global _aux_mask
    if mode not in AUX_MASK_MODES:
        raise ValueError(f"aux mask mode must be one of {AUX_MASK_MODES}, got {mode!r}")
    _aux_mask = mode


def get_aux_mask() -> str:
    return _aux_mask


def _apply_aux_mask(
    ls: torch.Tensor | None, topography: torch.Tensor | None
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    if _aux_mask in ("ls", "both") and ls is not None:
        ls = torch.zeros_like(ls)
    if _aux_mask in ("topography", "both") and topography is not None:
        topography = torch.zeros_like(topography)
    return ls, topography


def run_model(model: nn.Module, x: torch.Tensor, ls: torch.Tensor | None, topography: torch.Tensor | None) -> torch.Tensor:
    ls, topography = _apply_aux_mask(ls, topography)
    need_ls, need_topo = requires_ls(model), requires_topography(model)
    if need_ls and need_topo:
        return model(x, ls, topography)
    if need_ls:
        return model(x, ls)
    if need_topo:
        return model(x, topography)
    return model(x)


# ---------------------------------------------------------------------------
# MOLA 地形（复刻 training_backbones/mola_topography.py）
# ---------------------------------------------------------------------------
def _as_finite_1d(values: Any, name: str, context: str) -> np.ndarray:
    array = np.asanyarray(values)
    if np.ma.isMaskedArray(array):
        array = array.filled(np.nan)
    array = np.asarray(array, dtype=np.float64)
    if array.ndim != 1 or array.size < 2:
        raise ValueError(f"{context} {name} must be one-dimensional with at least two values")
    if not np.isfinite(array).all():
        raise ValueError(f"{context} {name} must contain only finite values")
    return array


def validate_rectilinear_grid(latitude: Any, longitude: Any, *, context: str, require_global_longitude: bool = False):
    lat = _as_finite_1d(latitude, "latitude", context)
    lon = _as_finite_1d(longitude, "longitude", context)
    if np.any(lat < -90.0) or np.any(lat > 90.0):
        raise ValueError(f"{context} latitude must stay within [-90, 90]")
    lat_steps = np.diff(lat)
    if not (np.all(lat_steps > 0.0) or np.all(lat_steps < 0.0)):
        raise ValueError(f"{context} latitude must be strictly monotonic")
    normalized_lon = np.mod(lon, 360.0)
    sorted_lon = np.sort(normalized_lon)
    if np.any(np.diff(sorted_lon) <= 1e-8):
        raise ValueError(f"{context} longitude must contain unique positions modulo 360")
    if require_global_longitude:
        cyclic_gaps = np.diff(np.concatenate((sorted_lon, [sorted_lon[0] + 360.0])))
        spacing = float(np.median(cyclic_gaps))
        if not np.allclose(cyclic_gaps, spacing, rtol=0.0, atol=1e-4):
            raise ValueError(f"{context} longitude must cover a uniform complete global period")
        if not np.isclose(spacing * len(lon), 360.0, rtol=0.0, atol=1e-4):
            raise ValueError(f"{context} longitude must cover a complete global period")
    return lat, lon


def load_mola_asset(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    asset_path = Path(path)
    if not asset_path.is_file():
        raise FileNotFoundError(f"MOLA topography asset not found: {asset_path}")
    with netCDF4.Dataset(str(asset_path)) as dataset:
        missing = [name for name in ("elevation", "latitude", "longitude") if name not in dataset.variables]
        if missing:
            raise ValueError(f"MOLA asset {asset_path} is missing variables: {missing}")
        elevation_variable = dataset.variables["elevation"]
        elevation_dtype = np.dtype(elevation_variable.dtype)
        if elevation_dtype != np.dtype(np.float32):
            raise ValueError(f"MOLA asset elevation.dtype expected float32, got {elevation_dtype.name}")
        unit = str(getattr(elevation_variable, "units", ""))
        if unit != "meter":
            raise ValueError(f"MOLA asset elevation.units expected 'meter', got {unit!r}")
        elevation_value = np.asanyarray(elevation_variable[:])
        if np.ma.isMaskedArray(elevation_value):
            elevation_value = elevation_value.filled(np.nan)
        elevation = np.asarray(elevation_value)
        latitude, longitude = validate_rectilinear_grid(
            dataset.variables["latitude"][:],
            dataset.variables["longitude"][:],
            context=f"MOLA asset {asset_path}",
            require_global_longitude=True,
        )
    if elevation.shape != (len(latitude), len(longitude)):
        raise ValueError("MOLA asset elevation shape mismatch")
    if not np.isfinite(elevation).all():
        raise ValueError("MOLA asset elevation must contain only finite values")
    return elevation, latitude, longitude


def resample_mola(
    source_elevation: Any,
    source_latitude: Any,
    source_longitude: Any,
    target_latitude: Any,
    target_longitude: Any,
) -> np.ndarray:
    source_lat, source_lon = validate_rectilinear_grid(
        source_latitude, source_longitude, context="MOLA source grid", require_global_longitude=True
    )
    elevation = np.asarray(source_elevation, dtype=np.float32)
    if elevation.shape != (len(source_lat), len(source_lon)):
        raise ValueError("MOLA source elevation shape mismatch")
    if not np.isfinite(elevation).all():
        raise ValueError("MOLA source elevation must contain only finite values")
    target_lat = np.asanyarray(target_latitude)
    target_lon = np.asanyarray(target_longitude)
    if np.ma.isMaskedArray(target_lat):
        target_lat = target_lat.filled(np.nan)
    if np.ma.isMaskedArray(target_lon):
        target_lon = target_lon.filled(np.nan)
    target_lat = np.asarray(target_lat, dtype=np.float64)
    target_lon = np.asarray(target_lon, dtype=np.float64)
    if target_lat.ndim != 1 or target_lon.ndim != 1 or target_lat.size == 0 or target_lon.size == 0:
        raise ValueError("MOLA target latitude/longitude must be non-empty 1-D arrays")
    if not np.isfinite(target_lat).all() or not np.isfinite(target_lon).all():
        raise ValueError("MOLA target coordinates must be finite")
    source_min, source_max = float(np.min(source_lat)), float(np.max(source_lat))
    if np.any(target_lat < source_min) or np.any(target_lat > source_max):
        raise ValueError(f"MOLA target latitude outside source-center range [{source_min}, {source_max}]")
    lat_order = np.argsort(source_lat)
    normalized_lon = np.mod(source_lon, 360.0)
    lon_order = np.argsort(normalized_lon)
    lat_sorted = source_lat[lat_order]
    lon_sorted = normalized_lon[lon_order]
    elevation_sorted = elevation[np.ix_(lat_order, lon_order)]
    lon_extended = np.concatenate(([lon_sorted[-1] - 360.0], lon_sorted, [lon_sorted[0] + 360.0]))
    elevation_extended = np.concatenate(
        (elevation_sorted[:, -1:], elevation_sorted, elevation_sorted[:, :1]), axis=1
    )
    normalized_target_lon = np.mod(target_lon, 360.0)
    along_longitude = np.stack(
        [np.interp(normalized_target_lon, lon_extended, row) for row in elevation_extended], axis=0
    )
    output = np.stack(
        [np.interp(target_lat, lat_sorted, along_longitude[:, index]) for index in range(len(normalized_target_lon))],
        axis=1,
    ).astype(np.float32)
    if output.shape != (len(target_lat), len(target_lon)) or not np.isfinite(output).all():
        raise ValueError("MOLA resampling produced invalid output")
    return output


def prepare_topography_grid(target_latitude: Any, target_longitude: Any, *, asset_path: Path) -> torch.Tensor:
    elevation, source_latitude, source_longitude = load_mola_asset(asset_path)
    output = resample_mola(elevation, source_latitude, source_longitude, target_latitude, target_longitude)
    return torch.from_numpy(output).unsqueeze(0)


# ---------------------------------------------------------------------------
# Checkpoint 构建（复刻 services/mars_checkpoint.build_mars_checkpoint）
# ---------------------------------------------------------------------------
def _json_array(value: Any) -> list:
    return np.asarray(value, dtype=np.float32).tolist()


def build_checkpoint(
    *,
    model_state_dict: dict,
    volume: MarsScaledVolume,
    selected_channels: list[str],
    window: int,
    horizon: int,
    split_ratios: dict[str, Any],
    seed: int,
    zero_input_channels: list[str] | None = None,
) -> dict[str, Any]:
    input_channel_order = list(volume.input_channel_order) or ["O3", *selected_channels]
    input_mean = [_json_array(value) for value in volume.input_means]
    input_scale = [_json_array(value) for value in volume.input_stds]
    sample_starts = np.asarray(volume.sample_starts)
    payload = {
        "schema": MARS_CHECKPOINT_SCHEMA,
        "model_state_dict": model_state_dict,
        "normalization": {
            "method": "spatial_standard",
            "fit_split": "train",
            "input_channel_order": input_channel_order,
            "input_mean": input_mean,
            "input_scale": input_scale,
            "target_mean": float(volume.y_mean),
            "target_scale": float(volume.y_std),
            "target_mode": str(volume.target_mode),
            "target_offset": _json_array(volume.target_offset) if volume.target_offset is not None else None,
            "climatology_channel_stats": dict(volume.climatology_channel_stats or {}),
            "split_idx": int(volume.split_idx),
            "constant_channel_mask": [bool(np.all(np.asarray(scale) <= 1e-6)) for scale in input_scale],
        },
        "training_contract": {
            "training_dataset": str(volume.dataset_id),
            "selected_channels": list(selected_channels),
            "target_mode": str(volume.target_mode),
            "climatology_inputs": bool(volume.climatology_inputs),
            "input_standardization": str(volume.input_standardization),
            "zero_input_channels": list(zero_input_channels or []),
            "window": int(window),
            "horizon": int(horizon),
            "train_ratio": float(split_ratios["train_ratio"]),
            "validation_ratio": float(split_ratios["validation_ratio"]),
            "test_ratio": float(split_ratios["test_ratio"]),
            "grid_shape": [int(volume.height), int(volume.width)],
            "window_policy": OPENMARS_WINDOW_POLICY,
            "split_policy": str(volume.split_policy),
            **(
                {
                    "split_origin_ratio": float(volume.split_origin_ratio),
                    "dropped_tail_windows": int(volume.dropped_tail_windows),
                }
                if volume.split_origin_ratio is not None
                else {}
            ),
            "split_window_counts": {name: int(len(starts)) for name, starts in volume.split_window_starts.items()},
            "split_ranges": {name: dict(value) for name, value in volume.split_ranges.items()},
        },
        "data_binding": {
            "dataset_id": volume.dataset_id,
            "planet": "mars",
            "source_type": volume.source_type,
            "data_directories": [str(path) for path in volume.data_directories],
            "file_manifest": [dict(entry) for entry in volume.manifest],
            "dataset_fingerprint": volume.fingerprint,
            "data_source_type": volume.source_type,
            "file_fingerprint": volume.fingerprint,
            "data_dir": str(volume.data_dir),
            "year_blocks": [
                {
                    "mars_year": int(block.mars_year),
                    "start": int(block.start),
                    "end": int(block.end),
                    "source_files": list(block.source_files),
                    "segments": [segment.to_metadata() for segment in block.segments],
                    "window_count": int(
                        np.sum((sample_starts >= block.start) & (sample_starts < block.end))
                    ),
                }
                for block in volume.blocks
            ],
        },
        "run": {"seed": int(seed), "created_utc": datetime.now(timezone.utc).isoformat()},
    }
    _validate_checkpoint_payload(payload)
    return payload


def _validate_checkpoint_payload(payload: dict[str, Any]) -> None:
    if payload.get("schema") != MARS_CHECKPOINT_SCHEMA:
        raise ValueError("checkpoint schema invalid")
    contract = payload.get("training_contract") or {}
    normalization = payload.get("normalization") or {}
    channels = contract.get("selected_channels")
    expected = [ch for ch in MARS_AUXILIARY_CHANNEL_ORDER if ch in (channels or [])]
    if channels != expected:
        raise ValueError("selected_channels must be distinct auxiliary channels in canonical order")
    expected_order = ["O3", *expected]
    if contract.get("climatology_inputs"):
        expected_order = [*expected_order, "O3clim_mean", "O3clim_std"]
    if normalization.get("input_channel_order") != expected_order:
        raise ValueError("input_channel_order mismatch")
    grid_shape = tuple(contract.get("grid_shape") or ())
    for mean, scale in zip(normalization.get("input_mean", []), normalization.get("input_scale", [])):
        mean_array = np.asarray(mean, dtype=np.float32)
        scale_array = np.asarray(scale, dtype=np.float32)
        if mean_array.shape != grid_shape or scale_array.shape != grid_shape:
            raise ValueError("normalization array shape invalid")
        if not np.all(np.isfinite(mean_array)) or np.any(scale_array <= 0):
            raise ValueError("normalization values invalid")
    if contract.get("split_policy") in (STRICT_TIMELINE_SPLIT_POLICY, ROLLING_ORIGIN_SPLIT_POLICY):
        counts = contract.get("split_window_counts") or {}
        ranges = contract.get("split_ranges") or {}
        for name in ("train", "validation", "test"):
            entry = ranges.get(name) or {}
            if int(entry.get("window_count", -1)) != int(counts.get(name, -1)):
                raise ValueError(f"split window count mismatch for {name}")


# ---------------------------------------------------------------------------
# 窗口数据集与指标
# ---------------------------------------------------------------------------
class MarsWindowDataset(Dataset):
    """按窗口起点懒加载：只保留连续体积，避免物化 6.3k 份滑窗。"""

    def __init__(self, values_chw: np.ndarray, y_scaled: np.ndarray, ls: np.ndarray, starts: np.ndarray, window: int, horizon: int):
        self.values = values_chw          # (T, C, H, W) float32
        self.y_scaled = y_scaled          # (T, H, W) float32
        self.ls = ls                      # (T,) float32
        self.starts = np.asarray(starts, dtype=np.int64)
        self.window = int(window)
        self.horizon = int(horizon)

    def __len__(self) -> int:
        return int(self.starts.size)

    def __getitem__(self, index: int):
        start = int(self.starts[index])
        x = torch.from_numpy(self.values[start:start + self.window])
        ls = torch.from_numpy(self.ls[start:start + self.window])
        y = torch.from_numpy(self.y_scaled[start + self.window:start + self.window + self.horizon]).unsqueeze(1)
        return x, ls, y


def area_weighted_rmse(
    y_true_scaled: np.ndarray,
    y_pred_scaled: np.ndarray,
    y_mean: float,
    y_std: float,
    latitude: np.ndarray,
) -> float:
    """余弦纬度加权的 RMSE（只在 test 段评估；与训练无关）。"""
    y_true = y_true_scaled.astype(np.float64) * (y_std + 1e-6) + y_mean
    y_pred = y_pred_scaled.astype(np.float64) * (y_std + 1e-6) + y_mean
    lat = np.asarray(latitude, dtype=np.float64)
    if lat.ndim == 2:
        lat = lat[:, 0]
    lat = lat.reshape(-1)
    if y_true.shape[-2] != lat.size:
        raise ValueError(f"latitude length {lat.size} does not match height {y_true.shape[-2]}")
    weights = np.maximum(np.cos(np.deg2rad(lat)), 0.0)
    weights = weights / weights.sum()
    error = y_true - y_pred
    weighted_mse = float(
        np.sum((error * error) * weights.reshape(1, 1, 1, -1, 1))
        / (error.shape[0] * error.shape[1] * error.shape[2] * error.shape[4])
    )
    return float(np.sqrt(weighted_mse))


def evaluate_metrics(y_true_scaled: np.ndarray, y_pred_scaled: np.ndarray, y_mean: float, y_std: float) -> dict[str, float]:
    y_true = y_true_scaled.flatten() * (y_std + 1e-6) + y_mean
    y_pred = y_pred_scaled.flatten() * (y_std + 1e-6) + y_mean
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    try:
        r2 = float(r2_score(y_true, y_pred))
    except Exception:
        r2 = 0.0
    mae = float(np.mean(np.abs(y_true - y_pred)))
    mape = float(np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + 1e-8))) * 100.0)
    smape = float(np.mean(2.0 * np.abs(y_pred - y_true) / (np.abs(y_true) + np.abs(y_pred) + 1e-8)) * 100.0)
    return {"mse": mse, "rmse": rmse, "r2": r2, "mae": mae, "mape": mape, "smape": smape}


def per_step_metrics(y_true_scaled: np.ndarray, y_pred_scaled: np.ndarray, y_mean: float, y_std: float) -> list[dict[str, float]]:
    steps = []
    for step in range(int(y_true_scaled.shape[1])):
        steps.append(
            {"step": step + 1, **evaluate_metrics(y_true_scaled[:, step], y_pred_scaled[:, step], y_mean, y_std)}
        )
    return steps


class StreamingMetrics:
    """流式累计反归一化后的预测指标，避免每个 epoch 保存全部验证预测。"""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.count = 0
        self.sum_target = 0.0
        self.sum_pred = 0.0
        self.sum_target_sq = 0.0
        self.sum_pred_sq = 0.0
        self.sum_target_pred = 0.0
        self.sum_abs_err = 0.0
        self.sum_ape = 0.0
        self.sum_sape = 0.0

    def update(self, prediction: Any, target: Any, y_mean: float, y_std: float) -> None:
        pred = np.asarray(prediction.detach().float().cpu().numpy(), dtype=np.float64) * (y_std + 1e-6) + y_mean
        true = np.asarray(target.detach().float().cpu().numpy(), dtype=np.float64) * (y_std + 1e-6) + y_mean
        abs_err = np.abs(true - pred)
        self.count += int(true.size)
        self.sum_target += float(true.sum())
        self.sum_pred += float(pred.sum())
        self.sum_target_sq += float(np.square(true).sum())
        self.sum_pred_sq += float(np.square(pred).sum())
        self.sum_target_pred += float((true * pred).sum())
        self.sum_abs_err += float(abs_err.sum())
        self.sum_ape += float((abs_err / (np.abs(true) + 1e-8)).sum())
        self.sum_sape += float((2.0 * abs_err / (np.abs(true) + np.abs(pred) + 1e-8)).sum())

    def result(self) -> dict[str, float]:
        count = max(1, self.count)
        sse = self.sum_target_sq - 2.0 * self.sum_target_pred + self.sum_pred_sq
        mse = sse / count
        sst = self.sum_target_sq - self.sum_target * self.sum_target / count
        r2 = 0.0 if sst <= 0 else 1.0 - sse / sst
        return {
            "mse": float(mse),
            "rmse": float(np.sqrt(max(0.0, mse))),
            "r2": float(r2),
            "mae": float(self.sum_abs_err / count),
            "mape": float(self.sum_ape / count * 100.0),
            "smape": float(self.sum_sape / count * 100.0),
            "samples": int(self.count),
        }


# ---------------------------------------------------------------------------
# 训练主流程
# ---------------------------------------------------------------------------
def _build_config(module: Any, *, in_channels: int, window: int, horizon: int, height: int, width: int, selected_channels: list[str]) -> dict[str, Any]:
    model_spec = getattr(module, "MODEL_SPEC", {})
    schema = model_spec.get("parameters", {}) if isinstance(model_spec, dict) else {}
    config: dict[str, Any] = {
        "in_channels": int(in_channels),
        "window": int(window),
        "horizon": int(horizon),
        "height": int(height),
        "width": int(width),
        "selected_channels": list(selected_channels),
    }
    for key, param in schema.items():
        if isinstance(param, dict):
            config[key] = param.get("default")
    return config


def parse_model_params(items: Any, schema: Any) -> dict[str, Any]:
    """解析 --model-param KEY=VALUE 覆盖（按 MODEL_SPEC.parameters 的 type 转换）。"""
    params = dict(schema) if isinstance(schema, dict) else {}
    overrides: dict[str, Any] = {}
    for item in items or []:
        text = str(item)
        if "=" not in text:
            raise SystemExit(f"--model-param 需要 KEY=VALUE 形式：{text!r}")
        key, raw = text.split("=", 1)
        key, raw = key.strip(), raw.strip()
        if key not in params:
            raise SystemExit(f"未知模型参数 {key!r}，可用：{sorted(params)}")
        kind = params[key].get("type") if isinstance(params[key], dict) else None
        if kind == "int":
            value: Any = int(raw)
        elif kind == "float":
            value = float(raw)
        elif kind == "bool":
            value = raw.lower() in {"1", "true", "yes", "on"}
        else:
            value = raw
        overrides[key] = value
    return overrides


def _torch_load(path: Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:  # 旧版 torch
        return torch.load(path, map_location="cpu")


def _summarize_split(volume: MarsScaledVolume) -> None:
    if volume.split_years is not None:
        _log(
            f"Mars-year split: policy={volume.split_policy}, "
            f"train_years={volume.split_years['train_years']}, "
            f"test_years={volume.split_years['test_years']}, "
            f"validation_ratio={volume.split_years['validation_ratio']:.4f}, "
            f"test_stride={volume.split_years['test_stride']}, "
            f"year_ranges={volume.split_years['year_ranges']}"
        )
    elif volume.split_origin_ratio is not None:
        _log(
            f"Rolling-origin split: policy={volume.split_policy}, "
            f"origin_ratio={volume.split_origin_ratio:.4f}, "
            f"dropped_tail_windows={volume.dropped_tail_windows}"
        )
    _log(
        "Split: "
        + ", ".join(
            f"{name}: {len(volume.split_window_starts[name])} windows "
            f"(starts {volume.split_ranges[name]['input_time_start']}.."
            f"{volume.split_ranges[name]['input_time_end'] - 1})"
            for name in ("train", "validation", "test")
        )
    )
    _log(f"Normalization split_idx={volume.split_idx}, y_mean={volume.y_mean:.6f}, y_std={volume.y_std:.6f}")


def verify_against_checkpoint(volume: MarsScaledVolume, checkpoint_path: Path) -> dict[str, Any]:
    payload = _torch_load(checkpoint_path)
    if not isinstance(payload, dict) or "normalization" not in payload:
        raise ValueError(f"reference checkpoint has no normalization metadata: {checkpoint_path}")
    normalization = payload["normalization"]
    contract = payload.get("training_contract", {})
    report: dict[str, Any] = {"checkpoint": str(checkpoint_path), "checks": {}, "max_abs_diff": {}}
    ref_order = normalization.get("input_channel_order")
    report["reference_input_channel_order"] = ref_order
    report["checks"]["channel_order_match"] = ref_order == ["O3", "U", "V", "S", "T"]
    report["checks"]["grid_shape_match"] = tuple(contract.get("grid_shape", [])) == (volume.height, volume.width)
    report["checks"]["window_horizon_match"] = (
        int(contract.get("window", -1)) == 20 and int(contract.get("horizon", -1)) == 20
    )
    report["checks"]["split_counts_match"] = contract.get("split_window_counts") == {
        name: len(starts) for name, starts in volume.split_window_starts.items()
    }
    report["reference_split_counts"] = contract.get("split_window_counts")
    report["computed_split_counts"] = {name: len(starts) for name, starts in volume.split_window_starts.items()}
    target_mean_diff = abs(float(normalization.get("target_mean", 0.0)) - volume.y_mean)
    target_scale_diff = abs(float(normalization.get("target_scale", 0.0)) - volume.y_std)
    report["max_abs_diff"]["target_mean"] = target_mean_diff
    report["max_abs_diff"]["target_scale"] = target_scale_diff
    report["checks"]["target_normalization_match"] = target_mean_diff <= 1e-4 and target_scale_diff <= 1e-4
    channel_diffs: dict[str, float] = {}
    if report["checks"]["channel_order_match"]:
        for idx, channel in enumerate(ref_order):
            reference_mean = np.asarray(normalization["input_mean"][idx], dtype=np.float32)
            reference_scale = np.asarray(normalization["input_scale"][idx], dtype=np.float32)
            mean_diff = float(np.max(np.abs(reference_mean - volume.input_means[idx])))
            scale_diff = float(np.max(np.abs(reference_scale - volume.input_stds[idx])))
            channel_diffs[channel] = max(mean_diff, scale_diff)
    report["max_abs_diff"]["channels"] = channel_diffs
    report["checks"]["input_normalization_match"] = all(value <= 1e-4 for value in channel_diffs.values())
    report["checks"]["split_idx_match"] = int(normalization.get("split_idx", -1)) == int(volume.split_idx)
    report["reference_split_idx"] = normalization.get("split_idx")
    report["computed_split_idx"] = volume.split_idx
    report["all_match"] = all(
        value for key, value in report["checks"].items() if isinstance(value, bool)
    )
    return report


def _write_run_parameters(
    params_dir: Path,
    run_name: str,
    *,
    args: argparse.Namespace,
    data_root: Path,
    volume: MarsScaledVolume,
    model_spec: dict[str, Any],
    model_config: dict[str, Any],
    total_params: int,
    selected_channels: list[str],
    split_ratios: dict[str, float],
    output_dir: Path,
    device: str,
    zero_input_channels: list[str] | None = None,
) -> Path:
    """把本次训练的完整参数快照写到根目录的「参数」文件夹。"""
    params_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "run_name": run_name,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "output_dir": str(output_dir),
        "device": str(device),
        "zero_input_channels": list(zero_input_channels or []),
        "hyperparameters": {
            "epochs": int(args.epochs),
            "batch_size": int(args.batch_size),
            "micro_batch_size": int(args.batch_size) // max(1, int(getattr(args, "accum_steps", 1))),
            "accum_steps": int(getattr(args, "accum_steps", 1)),
            "learning_rate": float(args.learning_rate),
            "early_stopping_patience": int(args.early_stopping_patience),
            "seed": int(args.seed),
            "window": int(args.window),
            "horizon": int(args.horizon),
            "selected_channels": ["O3", *selected_channels],
            "zero_input_channels": list(zero_input_channels or []),
            "loss": "SmoothL1Loss",
            "optimizer": "Adam",
            "split_ratios": split_ratios,
            "split_policy": str(volume.split_policy),
        },
        "protocol": {
            "data_root": str(data_root),
            "openmars_dir": str(data_root / args.openmars_dir),
            "mcd_dir": str(data_root / args.mcd_dir),
            "topography_asset": str(data_root / args.topography),
            "model_file": str(Path(args.model)),
            "aux_mask": str(getattr(args, "aux_mask", "none")),
            "zero_input_channels": list(zero_input_channels or []),
            "max_batches": int(args.max_batches),
            "save_predictions": bool(args.save_predictions),
        },
        "data": {
            "time_steps": int(volume.values.shape[0]) if volume.values is not None else None,
            "grid_shape": [volume.height, volume.width],
            "input_channels": ["O3", *selected_channels],
            "dataset_id": volume.dataset_id,
            "dataset_fingerprint": volume.fingerprint,
            "split_window_counts": {name: len(starts) for name, starts in volume.split_window_starts.items()},
            "split_ranges": volume.split_ranges,
            "target_normalization": {"y_mean": volume.y_mean, "y_std": volume.y_std, "split_idx": volume.split_idx},
        },
        "model": {
            "name": model_spec.get("name"),
            "params": int(total_params),
            "file": str(Path(args.model)),
            "build_config": model_config,
            "param_schema": model_spec.get("parameters", {}),
            "auxiliary_inputs": model_spec.get("auxiliary_inputs", {}),
        },
        "outputs": {
            "train_log": str(output_dir / "train.log"),
            "epoch_metrics_csv": str(output_dir / "epoch_metrics.csv"),
            "metrics_json": str(output_dir / "metrics.json"),
            "checkpoint": str(output_dir / "mars_o3_best.pth"),
            "model_files_dir": str(output_dir / "models"),
            "save_formats": list(getattr(args, "save_formats", ["pth"])),
            "model_name": str(getattr(args, "model_name", None) or run_name),
        },
    }
    if volume.split_origin_ratio is not None:
        origin_info = {
            "split_origin_ratio": float(volume.split_origin_ratio),
            "dropped_tail_windows": int(volume.dropped_tail_windows),
        }
        payload["hyperparameters"].update(origin_info)
        payload["data"].update(origin_info)
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    timestamped = params_dir / f"train_config_{run_name}.json"
    timestamped.write_text(text, encoding="utf-8")
    (params_dir / "train_config.json").write_text(text, encoding="utf-8")
    return timestamped


# ---------------------------------------------------------------------------
# 模型多格式保存（--save-formats / --model-name）
# ---------------------------------------------------------------------------
SUPPORTED_SAVE_FORMATS = ("pth", "pt", "safetensors", "torchscript", "onnx")
_SAVE_FORMAT_ALIASES = {
    "checkpoint": "pth",
    "pickle": "pth",
    "pk": "pth",
    "weights": "pt",
    "state_dict": "pt",
    "statedict": "pt",
    "safe": "safetensors",
    "sft": "safetensors",
    "torch_script": "torchscript",
    "ts": "torchscript",
    "jit": "torchscript",
    "onnx_model": "onnx",
}
_SAVE_FORMAT_EXTENSIONS = {
    "pth": "pth",
    "pt": "pt",
    "safetensors": "safetensors",
    "torchscript": "torchscript.pt",
    "onnx": "onnx",
}
_SAFETENSORS_DTYPES = {
    torch.float32: "F32",
    torch.float64: "F64",
    torch.float16: "F16",
    torch.bfloat16: "BF16",
    torch.int64: "I64",
    torch.int32: "I32",
    torch.int16: "I16",
    torch.int8: "I8",
    torch.uint8: "U8",
    torch.bool: "BOOL",
}


def parse_save_formats(value: Any) -> list[str]:
    """解析 --save-formats（逗号/分号/空白分隔，支持常用别名）。"""
    formats: list[str] = []
    for raw in re.split(r"[,;，；\s]+", str(value or "")):
        token = raw.strip().lower()
        if not token:
            continue
        fmt = _SAVE_FORMAT_ALIASES.get(token, token)
        if fmt not in SUPPORTED_SAVE_FORMATS:
            raise argparse.ArgumentTypeError(
                f"unknown --save-formats entry {token!r}; supported: {', '.join(SUPPORTED_SAVE_FORMATS)}"
            )
        if fmt not in formats:
            formats.append(fmt)
    if not formats:
        raise argparse.ArgumentTypeError("--save-formats must contain at least one format")
    return formats


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_safetensors(path: Path, tensors: dict[str, torch.Tensor], metadata: dict[str, str] | None = None) -> None:
    """写标准 safetensors 文件（8 字节小端 header 长度 + JSON header + 张量字节），不依赖 safetensors 库。"""
    entries: dict[str, Any] = {}
    blobs: list[bytes] = []
    offset = 0
    for name, tensor in tensors.items():
        value = tensor.detach().to("cpu").contiguous()
        dtype = _SAFETENSORS_DTYPES.get(value.dtype)
        if dtype is None:
            raise ValueError(f"unsupported dtype for safetensors: {value.dtype}")
        if value.dtype == torch.bfloat16:
            blob = value.view(torch.uint16).numpy().tobytes()
        else:
            blob = value.numpy().tobytes()
        entries[str(name)] = {"dtype": dtype, "shape": list(value.shape), "data_offsets": [offset, offset + len(blob)]}
        blobs.append(blob)
        offset += len(blob)
    header: dict[str, Any] = dict(entries)
    if metadata:
        header["__metadata__"] = {str(key): str(val) for key, val in metadata.items()}
    header_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    with path.open("wb") as fh:
        fh.write(len(header_bytes).to_bytes(8, "little"))
        fh.write(header_bytes)
        for blob in blobs:
            fh.write(blob)


def _export_temp_path(filename: str) -> Path:
    """torch.jit.save 的 C++ 写盘不支持中文路径：先写 ASCII 临时目录，再移动到目标位置。"""
    temp_dir = SCRIPT_DIR.parent / ".tmp_model_export" / uuid.uuid4().hex
    temp_dir.mkdir(parents=True, exist_ok=True)
    return temp_dir / filename


class _ExportWrapper(nn.Module):
    """把 (x, ls, topography) 三个输入包成可导出模块（torchscript / onnx）。"""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor, ls: torch.Tensor, topography: torch.Tensor) -> torch.Tensor:
        return run_model(self.model, x, ls, topography)


def save_model_formats(
    *,
    output_dir: Path,
    model: nn.Module,
    checkpoint: dict[str, Any],
    model_name: str,
    formats: list[str],
    model_spec: dict[str, Any],
    build_config: dict[str, Any],
    in_channels: int,
    window: int,
    horizon: int,
    height: int,
    width: int,
    y_mean: float,
    y_std: float,
) -> list[dict[str, Any]]:
    """按 formats 顺序保存模型到 <run>/models/<model_name>.<ext>，并返回文件清单。

    格式说明：
      pth         完整平台 checkpoint（可直接交给 AstraAtmos 平台 / check_platform_compat.py）
      pt          权重 + 构建配置 + 归一化（torch.load 后 model.load_state_dict）
      safetensors 仅权重（标准 safetensors，不依赖第三方库，可直接被其它框架读取）
      torchscript 追踪后的推理模块（torch.jit.load 即可前向）
      onnx        ONNX 计算图（需要额外安装 onnx，缺失时记录错误但不影响其它格式）
    """
    models_dir = output_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    state_dict = {key: value.detach().to("cpu") for key, value in model.state_dict().items()}
    created = datetime.now(timezone.utc).isoformat()
    saved: list[dict[str, Any]] = []
    example = (
        torch.zeros(1, int(window), int(in_channels), int(height), int(width), dtype=torch.float32),
        torch.zeros(1, int(window), dtype=torch.float32),
        torch.zeros(1, 1, int(height), int(width), dtype=torch.float32),
    )
    for fmt in formats:
        path = models_dir / f"{model_name}.{_SAVE_FORMAT_EXTENSIONS[fmt]}"
        record: dict[str, Any] = {"format": fmt, "path": str(path), "model_name": model_name}
        try:
            if fmt == "pth":
                torch.save(checkpoint, path)
            elif fmt == "pt":
                torch.save(
                    {
                        "format": "astraatmos_state_dict_pt",
                        "model_state_dict": state_dict,
                        "model_spec": model_spec,
                        "build_config": build_config,
                        "normalization": checkpoint.get("normalization"),
                        "training_contract": checkpoint.get("training_contract"),
                        "data_binding": checkpoint.get("data_binding"),
                        "saved_utc": created,
                    },
                    path,
                )
            elif fmt == "safetensors":
                metadata = {
                    "format": "astraatmos_state_dict_safetensors",
                    "model_name": model_name,
                    "model_spec": json.dumps(model_spec, ensure_ascii=False),
                    "build_config": json.dumps(build_config, ensure_ascii=False),
                    "normalization": json.dumps(checkpoint.get("normalization", {}), ensure_ascii=False),
                    "target_mean": str(float(y_mean)),
                    "target_std": str(float(y_std)),
                    "saved_utc": created,
                }
                save_safetensors(path, state_dict, metadata)
            elif fmt == "torchscript":
                wrapper = _ExportWrapper(copy.deepcopy(model).to("cpu").eval())
                with torch.no_grad():
                    traced = torch.jit.trace(wrapper, example, strict=False, check_trace=False)
                temp_path = _export_temp_path(path.name)
                torch.jit.save(traced, str(temp_path))
                shutil.move(str(temp_path), str(path))
                shutil.rmtree(temp_path.parent, ignore_errors=True)
                record["inputs"] = "x=[1,window,C,H,W] float32, ls=[1,window] float32, topography=[1,1,H,W] float32"
            elif fmt == "onnx":
                try:
                    import onnx  # noqa: F401
                except Exception as exc:
                    raise RuntimeError("ONNX export requires the 'onnx' package: pip install onnx") from exc
                wrapper = _ExportWrapper(copy.deepcopy(model).to("cpu").eval())
                temp_path = _export_temp_path(path.name)
                original_deg2rad = torch.deg2rad
                torch.deg2rad = lambda value: value * (math.pi / 180.0)  # onnx 导出器不支持 aten::deg2rad
                try:
                    with torch.no_grad():
                        torch.onnx.export(
                            wrapper,
                            example,
                            str(temp_path),
                            input_names=["x", "ls", "topography"],
                            output_names=["prediction"],
                            opset_version=17,
                            do_constant_folding=False,
                        )
                finally:
                    torch.deg2rad = original_deg2rad
                shutil.move(str(temp_path), str(path))
                shutil.rmtree(temp_path.parent, ignore_errors=True)
                record["inputs"] = "x, ls, topography"
        except Exception as exc:  # 单格式失败不影响训练结果与其它格式
            record["error"] = f"{type(exc).__name__}: {exc}"
            _log(f"WARNING: save format {fmt!r} failed: {record['error']}")
            saved.append(record)
            continue
        record["size_bytes"] = int(path.stat().st_size)
        record["sha256"] = _sha256_file(path)
        _log(f"Model saved [{fmt}]: {path} ({record['size_bytes']:,} B)")
        saved.append(record)
    return saved


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train the paper's Mars ozone forecasting model")
    parser.add_argument("--data-root", default=DEFAULT_DATA_ROOT, help="dataset root (default: %(default)s)")
    parser.add_argument("--openmars-dir", default="OpenMARS", help="OpenMARS directory relative to data root")
    parser.add_argument("--mcd-dir", default="MCD", help="MCD directory relative to data root")
    parser.add_argument("--topography", default=str(DEFAULT_TOPOGRAPHY), help="MOLA asset relative to data root")
    parser.add_argument(
        "--model", default=None,
        help="model file path (omitted: use the frozen main model configuration)",
    )
    parser.add_argument("--output-dir", default=None, help="run output directory (default: <process-dir>/mars_o3_<run-name>)")
    parser.add_argument("--params-dir", default=str(REPOSITORY_ROOT / "outputs" / "parameters"), help="training parameters directory (default: %(default)s)")
    parser.add_argument("--process-dir", default=str(REPOSITORY_ROOT / "outputs"), help="training output directory (default: %(default)s)")
    parser.add_argument("--run-name", default=None, help="run name suffix")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--accum-steps",
        type=int,
        default=1,
        help="梯度累积步数：实际 micro-batch = batch_size/accum_steps，等效 batch 仍为 batch_size（显存不足时用）",
    )
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--validation-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument(
        "--split-origin-ratio",
        type=float,
        default=None,
        help=(
            "rolling-origin 时间前推复核：test 段第一个窗口起点占合法窗口起点总数的比例"
            "（默认 None = 冻结 70/15/15 strict 划分，行为不变）"
        ),
    )
    parser.add_argument(
        "--split-mode",
        default="ratio",
        choices=["ratio", "year"],
        help=(
            "ratio = 冻结 70/15/15 strict_timeline_windows_v1（默认，行为不变）；"
            "year = P0-5 按火星年切分（见 --year-train/--year-test）"
        ),
    )
    parser.add_argument(
        "--year-train",
        type=int,
        nargs="+",
        default=[],
        help="--split-mode year 时用于 train/validation 的火星年，如 27",
    )
    parser.add_argument(
        "--year-test",
        type=int,
        nargs="+",
        default=[],
        help="--split-mode year 时用于 test 的火星年，如 28",
    )
    parser.add_argument(
        "--year-validation-ratio",
        type=float,
        default=0.15,
        help="--split-mode year 时，训练年份时间序列末尾划给 validation 的比例",
    )
    parser.add_argument(
        "--year-test-max-windows",
        type=int,
        default=1000,
        help="--split-mode year 时 test 窗口等间隔抽样上限（0 = 不抽样；控制内存）",
    )
    parser.add_argument("--window", type=int, default=20)
    parser.add_argument("--horizon", type=int, default=20)
    parser.add_argument("--early-stopping-patience", type=int, default=5)
    parser.add_argument("--selected-channels", default="U,V,S,T")
    parser.add_argument(
        "--target-mode",
        default="absolute",
        choices=["absolute", "anomaly"],
        help="target 构造：absolute=全局标准化（原协议）；anomaly=逐格点距平 target-μ_O3",
    )
    parser.add_argument(
        "--climatology-inputs",
        action="store_true",
        help="追加 μ_O3/σ_O3 两个静态输入通道（配合 --target-mode anomaly）",
    )
    parser.add_argument(
        "--input-standardization",
        default="per_point",
        choices=["per_point", "global"],
        help="输入标准化：per_point=逐格点 z-score（原协议）；global=全格点共享标量 mean/scale",
    )
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument(
        "--model-param",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="覆盖模型参数（可重复），值按 MODEL_SPEC.parameters 的类型自动转换（int/float/bool/str）",
    )
    parser.add_argument("--max-batches", type=int, default=0, help="limit batches per epoch (0 = no limit, smoke tests)")
    parser.add_argument(
        "--aux-mask",
        default="none",
        choices=list(AUX_MASK_MODES),
        help=(
            "条件输入置零消融（默认 none=不置零，冻结协议不变）："
            "ls=Ls 输入置零；topography=地形输入置零；both=两者置零。"
            "仅影响模型 forward 的辅助输入，不改数据、归一化、参数量与网络结构。"
        ),
    )
    parser.add_argument(
        "--zero-input-channels",
        default="",
        metavar="CH[,CH...]",
        help=(
            "输入历史窗口通道置零消融（默认空=不置零）：逗号分隔，如 O3 或 U,V,S,T。"
            "置零发生在逐通道标准化之后、目标帧之外：仍保留 5 通道输入，"
            "target/y_scaled、损失、切分与评价均不变；通道名限定为 O3 与 --selected-channels。"
        ),
    )
    parser.add_argument(
        "--save-formats",
        type=parse_save_formats,
        default="pth",
        metavar="FMT[,FMT...]",
        help="模型保存格式（逗号分隔，默认 pth）：pth=完整平台checkpoint, pt=权重+配置, safetensors, torchscript, onnx",
    )
    parser.add_argument("--model-name", default=None, help="模型文件名（不含扩展名，默认使用 run_name）")
    parser.add_argument("--save-predictions", action="store_true", help="save test predictions to predictions.npz")
    parser.add_argument("--reference-checkpoint", default=DEFAULT_REFERENCE_CHECKPOINT, help="platform checkpoint for normalization verification")
    parser.add_argument("--verify-only", action="store_true", help="verify pipeline against reference checkpoint and exit")
    parser.add_argument("--dry-run", action="store_true", help="prepare data and run one forward pass, then exit")
    args = parser.parse_args(argv)
    frozen_model_params: dict[str, Any] = {}
    if args.model is None:
        # 默认入口以冻结文件为单一来源；显式 --model 的实验不继承主模型参数。
        # 再次解析让用户提供的 CLI 值始终优先于冻结协议的默认值。
        try:
            frozen = json.loads(DEFAULT_MAIN_CONFIG.read_text(encoding="utf-8"))
            protocol = frozen["protocol"]
            model_file = SCRIPT_DIR.parent / frozen["model_file"]
            defaults = {
                key: protocol[key]
                for key in (
                    "epochs", "batch_size", "accum_steps", "learning_rate",
                    "early_stopping_patience", "seed", "window", "horizon",
                )
            }
            defaults.update(
                model=str(model_file),
                selected_channels=",".join(protocol["selected_channels"]),
                train_ratio=protocol["split_ratios"]["train"],
                validation_ratio=protocol["split_ratios"]["validation"],
                test_ratio=protocol["split_ratios"]["test"],
            )
            # 输入维度与时窗由实际数据和 CLI 决定，其余参数采用冻结架构。
            runtime_keys = {"in_channels", "window", "horizon", "height", "width", "selected_channels"}
            frozen_model_params = {
                key: value for key, value in frozen["build_config"].items()
                if key not in runtime_keys
            }
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            raise SystemExit(f"cannot load frozen main-model defaults from {DEFAULT_MAIN_CONFIG}: {exc}") from exc
        if not model_file.is_file():
            raise SystemExit(f"frozen main-model file not found: {model_file}")
        parser.set_defaults(**defaults)
        args = parser.parse_args(argv)
    if int(args.batch_size) < 1:
        raise SystemExit("--batch-size must be >= 1")
    if int(args.accum_steps) < 1:
        raise SystemExit("--accum-steps must be >= 1")
    if int(args.batch_size) % int(args.accum_steps) != 0:
        raise SystemExit(
            f"--batch-size ({args.batch_size}) must be divisible by --accum-steps ({args.accum_steps})"
        )
    set_aux_mask(args.aux_mask)

    # 路径规范：netCDF4 的 C 库打不开中文绝对路径，读数据集时统一用「相对 data_root 的路径」
    # （训练期间会 chdir 到 data_root）；其余输出/模型路径规范成绝对路径，chdir 后仍可用。
    data_root_path = Path(args.data_root).expanduser().resolve()

    def _as_data_relative(value: str) -> str:
        path = Path(value).expanduser()
        if not path.is_absolute():
            return str(path)
        try:
            return str(path.resolve().relative_to(data_root_path))
        except ValueError:
            return str(path)

    args.data_root = str(data_root_path)
    args.openmars_dir = _as_data_relative(args.openmars_dir)
    args.mcd_dir = _as_data_relative(args.mcd_dir)
    args.topography = _as_data_relative(args.topography)
    model_path_arg = Path(args.model).expanduser()
    if not model_path_arg.is_absolute():
        candidate = SCRIPT_DIR / model_path_arg
        model_path_arg = candidate if candidate.exists() else model_path_arg.resolve()
    args.model = str(model_path_arg)
    args.params_dir = str(Path(args.params_dir).expanduser().resolve())
    args.process_dir = str(Path(args.process_dir).expanduser().resolve())
    if args.output_dir:
        args.output_dir = str(Path(args.output_dir).expanduser().resolve())
    args.reference_checkpoint = str(Path(args.reference_checkpoint).expanduser().resolve())

    run_name = args.run_name or datetime.now().strftime("%Y%m%d_%H%M%S")
    save_formats = list(args.save_formats)
    model_name = str(args.model_name or run_name)
    micro_batch = int(args.batch_size) // int(args.accum_steps)
    params_dir = Path(args.params_dir)
    process_dir = Path(args.process_dir)
    output_dir = Path(args.output_dir) if args.output_dir else process_dir / f"mars_o3_{run_name}"
    output_dir.mkdir(parents=True, exist_ok=True)
    _set_log(output_dir / "train.log")
    started = time.time()
    _log(f"=== Mars O3 local training | torch {torch.__version__} | cuda {torch.cuda.is_available()} ===")
    _log(f"data_root  = {args.data_root}")
    _log(f"openmars   = {args.openmars_dir}")
    _log(f"mcd        = {args.mcd_dir}")
    _log(f"model      = {args.model}")
    _log(f"aux_mask   = {args.aux_mask}")
    _log(f"zero_input = {args.zero_input_channels or 'none'}")
    _log(f"params_dir = {params_dir}")
    _log(f"process_dir= {process_dir}")
    _log(f"output_dir = {output_dir}")
    torch.manual_seed(max(0, int(args.seed)))
    np.random.seed(max(0, int(args.seed)))
    selected_channels = parse_channels(args.selected_channels)
    if not selected_channels:
        raise SystemExit("selected_channels must not be empty")
    split_ratios = {
        "train_ratio": float(args.train_ratio),
        "validation_ratio": float(args.validation_ratio),
        "test_ratio": float(args.test_ratio),
    }
    split_origin_ratio = None if args.split_origin_ratio is None else float(args.split_origin_ratio)
    if split_origin_ratio is not None:
        if not math.isfinite(split_origin_ratio) or not 0.0 < split_origin_ratio < 1.0:
            raise SystemExit(
                f"--split-origin-ratio must be finite and in (0, 1): {args.split_origin_ratio}"
            )
        _log(
            f"Rolling-origin mode: test starts at {split_origin_ratio:.4f} of legal window "
            "starts; windows after the test segment are dropped"
        )
    year_split: dict[str, Any] | None = None
    if args.split_mode == "year":
        if split_origin_ratio is not None:
            raise SystemExit("--split-mode year 与 --split-origin-ratio 不能同时使用")
        if not args.year_train or not args.year_test:
            raise SystemExit("--split-mode year 需要同时给出 --year-train 与 --year-test")
        year_validation_ratio = float(args.year_validation_ratio)
        if not math.isfinite(year_validation_ratio) or not 0.0 <= year_validation_ratio < 1.0:
            raise SystemExit(
                f"--year-validation-ratio must be finite and in [0, 1): {args.year_validation_ratio}"
            )
        year_split = {
            "train_years": [int(year) for year in args.year_train],
            "test_years": [int(year) for year in args.year_test],
            "validation_ratio": year_validation_ratio,
            "test_max_windows": int(args.year_test_max_windows),
        }
        _log(
            "Mars-year split mode: train/validation on MY"
            + "/".join(str(year) for year in year_split["train_years"])
            + ", test on MY"
            + "/".join(str(year) for year in year_split["test_years"])
            + f", validation_ratio={year_validation_ratio}, "
            f"test_max_windows={year_split['test_max_windows']}"
        )
    if netCDF4 is None:
        raise SystemExit(f"netCDF4 is required: {_NETCDF_IMPORT_ERROR}")
    data_root = Path(args.data_root)
    if not data_root.is_dir():
        raise SystemExit(f"data root not found: {data_root}")

    t0 = time.time()
    with _Chdir(data_root):
        _log("Loading Mars data (OpenMARS + MCD) ...")
        volume = prepare_scaled_volume(
            openmars_dir=args.openmars_dir,
            mcd_dir=args.mcd_dir,
            selected_channels=selected_channels,
            window=args.window,
            horizon=args.horizon,
            split_ratios=split_ratios,
            split_origin_ratio=split_origin_ratio,
            year_split=year_split,
            target_mode=args.target_mode,
            climatology_inputs=args.climatology_inputs,
            input_standardization=args.input_standardization,
        )
        _log(f"Data prepared in {time.time() - t0:.1f}s: time_steps={int(volume.values.shape[0])}, grid={volume.height}x{volume.width}, channels={volume.values.shape[3]}")
        _summarize_split(volume)
        zero_input_channels = parse_zero_input_channels(
            args.zero_input_channels, ["O3", *selected_channels]
        )
        args.zero_input_channels = ",".join(zero_input_channels)
        if zero_input_channels:
            input_order = ["O3", *selected_channels]
            indices = [input_order.index(channel) for channel in zero_input_channels]
            input_abs_max_before = {
                channel: float(np.max(np.abs(volume.values[..., input_order.index(channel)])))
                for channel in zero_input_channels
            }
            target_before = np.array(volume.y_scaled, copy=True)
            for idx in indices:
                # 只改输入历史窗口通道；target 由独立的 y_scaled 提供，不在此数组内。
                volume.values[..., idx] = 0.0
            input_abs_max_after = {
                channel: float(np.max(np.abs(volume.values[..., input_order.index(channel)])))
                for channel in zero_input_channels
            }
            target_unchanged = bool(np.array_equal(target_before, volume.y_scaled))
            audit = {
                "zero_input_channels": zero_input_channels,
                "zeroing_stage": "after_per_channel_spatial_standardization",
                "input_channel_order": input_order,
                "channel_indices": indices,
                "input_abs_max_before": input_abs_max_before,
                "input_abs_max_after": input_abs_max_after,
                "target_scaled_sha256_before": hashlib.sha256(
                    np.ascontiguousarray(target_before).tobytes()
                ).hexdigest(),
                "target_scaled_sha256_after": hashlib.sha256(
                    np.ascontiguousarray(volume.y_scaled).tobytes()
                ).hexdigest(),
                "target_scaled_shape": list(volume.y_scaled.shape),
                "target_scaled_abs_max": float(np.max(np.abs(volume.y_scaled))),
                "target_scaled_mean": float(np.mean(volume.y_scaled)),
                "target_scaled_std": float(np.std(volume.y_scaled)),
                "target_unchanged": target_unchanged,
                "target_y_mean": float(volume.y_mean),
                "target_y_std": float(volume.y_std),
                "grid_shape": [int(volume.height), int(volume.width)],
                "created_utc": datetime.now(timezone.utc).isoformat(),
            }
            (output_dir / "zero_input_check.json").write_text(
                json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            _log(
                "Zero-input channels: "
                + ",".join(zero_input_channels)
                + f" -> indices {indices}; input absmax "
                + json.dumps(input_abs_max_before, ensure_ascii=False)
                + " -> "
                + json.dumps(input_abs_max_after, ensure_ascii=False)
                + f"; target unchanged={target_unchanged}"
            )
            if not target_unchanged:
                raise RuntimeError("zero-input aborted: target/y_scaled was modified")
            if any(value != 0.0 for value in input_abs_max_after.values()):
                raise RuntimeError("zero-input aborted: selected input channel is not exactly zero")
            del target_before
        topography = None
        if Path(args.topography).is_file():
            topography = prepare_topography_grid(volume.latitude, volume.longitude, asset_path=Path(args.topography))
            _log(f"Topography prepared: shape={tuple(topography.shape)}, range=[{float(topography.min()):.1f}, {float(topography.max()):.1f}] m")
        else:
            _log(f"WARNING: topography asset not found at {args.topography}; model may require it")
        reference_report = None
        if Path(args.reference_checkpoint).is_file():
            try:
                reference_report = verify_against_checkpoint(volume, Path(args.reference_checkpoint))
                _log("Reference checkpoint pipeline verification:")
                for key, value in reference_report["checks"].items():
                    _log(f"  {key}: {value}")
                _log(f"  max_abs_diff: {json.dumps(reference_report['max_abs_diff'])}")
                _log(f"  all_match (tolerance 1e-4): {reference_report['all_match']}")
            except Exception as exc:  # pragma: no cover - 核验失败不阻断训练
                _log(f"WARNING: reference checkpoint verification failed: {exc}")
        else:
            _log(f"WARNING: reference checkpoint not found at {args.reference_checkpoint}; skip verification")
        (output_dir / "verify_pipeline.json").write_text(
            json.dumps(reference_report, ensure_ascii=False, indent=2), encoding="utf-8"
        ) if reference_report else None
        if args.verify_only:
            _log("verify-only: pipeline verification finished, exit.")
            _close_log()
            return 0

        model_path = Path(args.model)
        if not model_path.is_file():
            raise SystemExit(f"model file not found: {model_path}")
        module = load_model_module(model_path)
        config = _build_config(
            module,
            in_channels=int(volume.values.shape[3]),
            window=args.window,
            horizon=args.horizon,
            height=volume.height,
            width=volume.width,
            selected_channels=selected_channels,
        )
        model_schema = getattr(module, "MODEL_SPEC", {}).get("parameters", {})
        if frozen_model_params:
            unknown = sorted(set(frozen_model_params) - set(model_schema))
            if unknown:
                raise SystemExit(f"frozen main-model parameters not declared by MODEL_SPEC: {unknown}")
            config.update(frozen_model_params)
            _log(f"Main model defaults: {DEFAULT_MAIN_CONFIG}")
        model_param_overrides = parse_model_params(
            args.model_param, model_schema
        )
        if model_param_overrides:
            config.update(model_param_overrides)
            _log(f"Model param overrides: {json.dumps(model_param_overrides, ensure_ascii=False)}")
        if args.device == "cuda" and not torch.cuda.is_available():
            raise SystemExit("--device cuda requested but CUDA is not available")
        device = torch.device(
            "cuda"
            if (args.device == "auto" and torch.cuda.is_available()) or args.device == "cuda"
            else "cpu"
        )
        model = build_model(module, config).to(device)
        total_params = sum(param.numel() for param in model.parameters())
        _log(f"Model: {getattr(module, 'MODEL_SPEC', {}).get('name', '?')} | params={total_params:,} | device={device}")
        _log(f"Model config: {json.dumps(config, ensure_ascii=False)}")
        if total_params != 598754 and Path(args.model).name.startswith("05_"):
            _log(f"WARNING: params={total_params:,} != expected 598,754 (check model/channels)")
        params_path = _write_run_parameters(
            params_dir,
            run_name,
            args=args,
            data_root=data_root,
            volume=volume,
            model_spec=getattr(module, "MODEL_SPEC", {}) or {},
            model_config=config,
            total_params=total_params,
            selected_channels=selected_channels,
            split_ratios=split_ratios,
            output_dir=output_dir,
            device=str(device),
            zero_input_channels=zero_input_channels,
        )
        _log(f"Training parameters saved: {params_path}")
    values_chw = np.ascontiguousarray(volume.values.transpose(0, 3, 1, 2))
    del volume.values

    train_dataset = MarsWindowDataset(values_chw, volume.y_scaled, volume.ls, np.asarray(volume.split_window_starts["train"]), args.window, args.horizon)
    validation_dataset = MarsWindowDataset(values_chw, volume.y_scaled, volume.ls, np.asarray(volume.split_window_starts["validation"]), args.window, args.horizon)
    test_dataset = MarsWindowDataset(values_chw, volume.y_scaled, volume.ls, np.asarray(volume.split_window_starts["test"]), args.window, args.horizon)
    train_loader = DataLoader(train_dataset, batch_size=micro_batch, shuffle=True)
    validation_loader = DataLoader(validation_dataset, batch_size=micro_batch, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=micro_batch, shuffle=False)
    _log(
        f"Batches: train={len(train_loader)}, validation={len(validation_loader)}, test={len(test_loader)} "
        f"(micro batch {micro_batch} x accum {args.accum_steps} = effective batch {args.batch_size})"
    )
    topo_grid = topography.to(device) if topography is not None else None

    def forward_batch(batch: Any, context: str) -> tuple[torch.Tensor, torch.Tensor]:
        x_batch, ls_batch, target = batch
        x_device = x_batch.to(device)
        ls_device = ls_batch.to(device)
        target_device = target.to(device)
        topo_batch = None
        if requires_topography(model):
            if topo_grid is None:
                raise RuntimeError(f"{context}: model requires topography but asset is missing")
            topo_batch = topo_grid.unsqueeze(0).expand(int(x_device.shape[0]), -1, -1, -1)
        prediction = run_model(model, x_device, ls_device, topo_batch)
        if tuple(prediction.shape) != tuple(target_device.shape):
            raise ValueError(f"{context} prediction shape mismatch: expected {tuple(target_device.shape)}, got {tuple(prediction.shape)}")
        return prediction, target_device

    criterion = nn.SmoothL1Loss()
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=float(args.learning_rate))
    if args.dry_run:
        sample = next(iter(train_loader))
        with torch.no_grad():
            prediction, target = forward_batch(sample, "dry-run")
        loss = criterion(prediction, target)
        _log(f"dry-run OK: x={tuple(sample[0].shape)}, ls={tuple(sample[1].shape)}, y={tuple(sample[2].shape)}, pred={tuple(prediction.shape)}, loss={float(loss):.4f}")
        _close_log()
        return 0

    _log(
        f"\nStart training: epochs={args.epochs}, effective_batch_size={args.batch_size} "
        f"(micro={micro_batch} x accum={args.accum_steps}), lr={args.learning_rate}, patience={args.early_stopping_patience}"
    )
    epoch_metrics_path = output_dir / "epoch_metrics.csv"
    epoch_columns = [
        "epoch",
        "train_loss",
        "val_loss",
        "val_mse",
        "val_rmse",
        "val_r2",
        "val_mae",
        "val_mape",
        "val_smape",
        "val_samples",
        "elapsed_s",
    ]
    with epoch_metrics_path.open("w", newline="", encoding="utf-8") as metrics_fh:
        csv.writer(metrics_fh).writerow(epoch_columns)
    best_val_loss = float("inf")
    best_epoch = 0
    best_state = None
    patience_counter = 0
    history = []
    epoch_started = time.time()
    for epoch in range(1, max(1, int(args.epochs)) + 1):
        model.train()
        train_loss_sum, train_count = 0.0, 0
        optimizer.zero_grad(set_to_none=True)
        pending = 0
        for batch_idx, batch in enumerate(train_loader, start=1):
            prediction, target = forward_batch(batch, f"training epoch {epoch} batch {batch_idx}")
            loss = criterion(prediction, target)
            (loss / float(args.accum_steps)).backward()
            pending += 1
            if pending >= int(args.accum_steps):
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                pending = 0
            train_loss_sum += float(loss.item()) * int(prediction.numel())
            train_count += int(prediction.numel())
            if batch_idx % 20 == 0 or batch_idx == len(train_loader):
                _log(f"Epoch {epoch}/{args.epochs} Batch {batch_idx}/{len(train_loader)} Loss={loss.item():.4f}")
            if args.max_batches and batch_idx >= args.max_batches:
                break
        if pending:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        model.eval()
        val_loss_sum, val_count = 0.0, 0
        val_stream = StreamingMetrics()
        with torch.no_grad():
            for batch_idx, batch in enumerate(validation_loader, start=1):
                prediction, target = forward_batch(batch, f"validation epoch {epoch} batch {batch_idx}")
                val_loss = criterion(prediction, target)
                val_loss_sum += float(val_loss.item()) * int(prediction.numel())
                val_count += int(prediction.numel())
                val_stream.update(prediction, target, volume.y_mean, volume.y_std)
                if args.max_batches and batch_idx >= args.max_batches:
                    break
        train_loss = train_loss_sum / max(1, train_count)
        val_loss = val_loss_sum / max(1, val_count)
        val_metrics = val_stream.result()
        elapsed = time.time() - epoch_started
        _log(
            f"Epoch {epoch}/{args.epochs} Loss={train_loss:.4f} Val Loss={val_loss:.4f} | "
            f"Val RMSE={val_metrics['rmse']:.4f} R2={val_metrics['r2']:.4f} MAE={val_metrics['mae']:.4f} "
            f"MAPE={val_metrics['mape']:.2f}% sMAPE={val_metrics['smape']:.2f}% elapsed={elapsed:.1f}s"
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_metrics": val_metrics,
                "elapsed_s": round(elapsed, 1),
            }
        )
        with epoch_metrics_path.open("a", newline="", encoding="utf-8") as metrics_fh:
            csv.writer(metrics_fh).writerow(
                [
                    epoch,
                    f"{train_loss:.6f}",
                    f"{val_loss:.6f}",
                    f"{val_metrics['mse']:.6f}",
                    f"{val_metrics['rmse']:.6f}",
                    f"{val_metrics['r2']:.6f}",
                    f"{val_metrics['mae']:.6f}",
                    f"{val_metrics['mape']:.4f}",
                    f"{val_metrics['smape']:.4f}",
                    int(val_metrics["samples"]),
                    f"{elapsed:.1f}",
                ]
            )
        if args.early_stopping_patience > 0 and len(validation_dataset) > 0:
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch = epoch
                patience_counter = 0
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            else:
                patience_counter += 1
                if patience_counter >= args.early_stopping_patience:
                    _log(f"[Early Stopping] no improvement for {args.early_stopping_patience} epochs, stopped at epoch {epoch}")
                    break
    if best_state is not None:
        model.load_state_dict(best_state)
        _log(f"Restored best weights (best_val_loss={best_val_loss:.6f})")

    model.eval()
    true_batches, pred_batches = [], []
    with torch.no_grad():
        for batch_idx, batch in enumerate(test_loader, start=1):
            prediction, target = forward_batch(batch, f"metrics batch {batch_idx}")
            pred_batches.append(prediction.cpu().numpy())
            true_batches.append(target.cpu().numpy())
    if not true_batches:
        raise ValueError("no test batches available for metrics")
    y_true = np.concatenate(true_batches, axis=0)
    y_pred = np.concatenate(pred_batches, axis=0)
    metrics = evaluate_metrics(y_true, y_pred, volume.y_mean, volume.y_std)
    if volume.latitude is not None:
        metrics["area_rmse"] = round(
            area_weighted_rmse(y_true, y_pred, volume.y_mean, volume.y_std, volume.latitude), 6
        )
    else:
        metrics["area_rmse"] = None
    steps = per_step_metrics(y_true, y_pred, volume.y_mean, volume.y_std)
    _log("\nMetrics:")
    for key in ("mse", "rmse", "r2", "mae", "mape", "smape", "area_rmse"):
        value = metrics.get(key)
        _log(f"  {key.upper()}: {value:.4f}" if isinstance(value, (int, float)) else f"  {key.upper()}: n/a")
    _log("  RMSE by step: " + ", ".join(f"{item['step']}:{item['rmse']:.3f}" for item in steps))

    checkpoint = build_checkpoint(
        model_state_dict=model.state_dict(),
        volume=volume,
        selected_channels=selected_channels,
        window=args.window,
        horizon=args.horizon,
        split_ratios=split_ratios,
        seed=args.seed,
        zero_input_channels=zero_input_channels,
    )
    checkpoint_path = output_dir / "mars_o3_best.pth"
    torch.save(checkpoint, checkpoint_path)
    _log(f"Checkpoint saved: {checkpoint_path}")

    model_files = save_model_formats(
        output_dir=output_dir,
        model=model,
        checkpoint=checkpoint,
        model_name=model_name,
        formats=save_formats,
        model_spec=getattr(module, "MODEL_SPEC", {}) or {},
        build_config=config,
        in_channels=int(config.get("in_channels", len(["O3", *selected_channels]))),
        window=int(config.get("window", args.window)),
        horizon=int(config.get("horizon", args.horizon)),
        height=volume.height,
        width=volume.width,
        y_mean=volume.y_mean,
        y_std=volume.y_std,
    )
    (output_dir / "model_files.json").write_text(
        json.dumps(model_files, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _log("Model files: " + ", ".join(f"{item['format']} -> {item['path']}" for item in model_files))

    result = {
        "run": {
            "run_name": run_name,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "output_dir": str(output_dir),
            "device": str(device),
            "torch": torch.__version__,
            "cuda": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "elapsed_s": round(time.time() - started, 1),
        },
        "protocol": {
            "data_root": str(data_root),
            "openmars_dir": str(data_root / args.openmars_dir),
            "mcd_dir": str(data_root / args.mcd_dir),
            "topography_asset": str(data_root / args.topography),
            "model_file": str(Path(args.model)),
            "aux_mask": args.aux_mask,
            "zero_input_channels": list(zero_input_channels),
            "params_dir": str(params_dir),
            "process_dir": str(process_dir),
            "selected_channels": ["O3", *selected_channels],
            "window": args.window,
            "horizon": args.horizon,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "micro_batch_size": int(args.batch_size) // max(1, int(args.accum_steps)),
            "accum_steps": int(args.accum_steps),
            "learning_rate": args.learning_rate,
            "early_stopping_patience": args.early_stopping_patience,
            "seed": args.seed,
            "wave_split": (
                f"MY{'+'.join(str(year) for year in volume.split_years['train_years'])}"
                f"->MY{'+'.join(str(year) for year in volume.split_years['test_years'])} "
                f"{volume.split_policy}"
                if volume.split_years is not None
                else (
                    "70/15/15 strict_timeline_windows_v1"
                    if volume.split_origin_ratio is None
                    else (
                        f"origin={volume.split_origin_ratio:.2f} "
                        f"val/test={float(args.validation_ratio):.2f}/{float(args.test_ratio):.2f} "
                        f"{volume.split_policy}"
                    )
                )
            ),
            "loss": "SmoothL1Loss",
            "optimizer": "Adam",
        },
        "data": {
            "time_steps": int(values_chw.shape[0]),
            "grid_shape": [volume.height, volume.width],
            "dataset_id": volume.dataset_id,
            "dataset_fingerprint": volume.fingerprint,
            "split_window_counts": {name: len(starts) for name, starts in volume.split_window_starts.items()},
            "split_ranges": volume.split_ranges,
            "normalization": {
                "y_mean": volume.y_mean,
                "y_std": volume.y_std,
                "split_idx": volume.split_idx,
            },
            **(
                {
                    "split_origin_ratio": float(volume.split_origin_ratio),
                    "dropped_tail_windows": int(volume.dropped_tail_windows),
                }
                if volume.split_origin_ratio is not None
                else {}
            ),
            **(
                {
                    "split_years": {
                        key: value
                        for key, value in volume.split_years.items()
                        if key in ("policy", "train_years", "test_years", "validation_ratio", "test_stride", "year_ranges")
                    }
                }
                if volume.split_years is not None
                else {}
            ),
        },
        "model": {
            "name": getattr(module, "MODEL_SPEC", {}).get("name"),
            "params": total_params,
            "model_name": model_name,
            "save_formats": list(save_formats),
            "files": model_files,
        },
        "metrics": metrics,
        "per_step": steps,
        "history": history,
        "best_epoch": int(best_epoch),
        "checkpoint": str(checkpoint_path),
        "params_snapshot": str(params_path),
        "epoch_metrics": {"csv": str(epoch_metrics_path), "rows": len(history)},
    }
    (output_dir / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.save_predictions:
        np.savez_compressed(
            output_dir / "predictions_test.npz",
            y_true_scaled=y_true.astype(np.float32),
            y_pred_scaled=y_pred.astype(np.float32),
            y_mean=np.float32(volume.y_mean),
            y_std=np.float32(volume.y_std),
            y_mean_norm=np.asarray([volume.y_mean], dtype=np.float32),
        )
    _log(f"Metrics saved: {output_dir / 'metrics.json'}")
    _log(f"Epoch metrics saved: {epoch_metrics_path}")
    _log(f"Total elapsed: {time.time() - started:.1f}s")
    _close_log()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        traceback.print_exc()
        raise

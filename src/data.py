"""Loading and preprocessing for the paper's OpenMARS--MCD dataset."""

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re

import netCDF4
import numpy as np
from scipy.interpolate import interp1d
from sklearn.preprocessing import StandardScaler


MCD_VARIABLES = {
    "U": ("U_Wind", "u"),
    "V": ("V_Wind", "v"),
    "S": ("Solar_Flux_DN", "fluxsurf_dn_sw"),
    "T": ("Temperature", "temp"),
}
SPLIT_POLICY = "strict_timeline_windows_v1"


class DataError(ValueError):
    """Raised when a source file does not match the expected data layout."""


@dataclass
class PreparedData:
    inputs: np.ndarray
    target: np.ndarray
    ls: np.ndarray
    topography: np.ndarray
    latitude: np.ndarray
    split_starts: dict[str, np.ndarray]
    normalization: dict[str, object]


def _natural_key(value):
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"([0-9]+)", str(value))
    ]


def _clean(values, source):
    if np.ma.isMaskedArray(values) and np.any(np.ma.getmaskarray(values)):
        raise DataError(f"{source} contains missing values")
    array = np.asarray(values, dtype=np.float32)
    if not np.isfinite(array).all():
        raise DataError(f"{source} contains NaN or infinity")
    return array


def _read_ls(dataset, path):
    for name in ("LS", "Ls", "ls"):
        if name in dataset.variables:
            return _clean(dataset.variables[name][:], f"{path}:{name}").reshape(-1)
    raise DataError(f"Missing solar longitude in {path}")


def _unwrap_ls(values):
    values = np.asarray(values, dtype=np.float32).reshape(-1)
    unwrapped = values.copy()
    offset = 0.0
    for index in range(1, len(values)):
        if values[index] < values[index - 1] - 180.0:
            offset += 360.0
        unwrapped[index] += offset
    return unwrapped


def _expand_mcd_ls(dataset, path, variable_name):
    values = _read_ls(dataset, path)
    shape = dataset.variables[variable_name].shape
    if len(shape) < 4:
        if len(values) < shape[0]:
            raise DataError(f"Not enough solar longitude values in {path}")
        return values[: shape[0]]

    solar_count, hour_count = int(shape[0]), int(shape[1])
    if len(values) == solar_count * hour_count:
        return values
    if len(values) < solar_count:
        raise DataError(f"Not enough solar longitude values in {path}")

    expanded = np.zeros(solar_count * hour_count, dtype=np.float32)
    for index in range(solar_count):
        start = float(values[index])
        if index + 1 < solar_count:
            end = float(values[index + 1])
            if end < start:
                end += 360.0
        else:
            increment = float(values[1] - values[0]) if solar_count > 1 else 0.5
            if increment <= 0:
                increment += 360.0
            end = start + increment
        left = index * hour_count
        right = left + hour_count
        expanded[left:right] = np.linspace(start, end, hour_count, endpoint=False)
    return expanded % 360.0


def _merge_mcd_hours(values, source):
    array = _clean(values, source)
    if array.ndim == 4:
        return array.reshape(array.shape[0] * array.shape[1], *array.shape[2:])
    if array.ndim == 3:
        return array
    raise DataError(f"Expected a 3D or 4D MCD variable in {source}, got {array.shape}")


def _coordinate(dataset, names):
    for name in names:
        if name in dataset.variables:
            return _clean(dataset.variables[name][:], name)
    return None


def load_openmars(directory):
    ozone_parts = []
    ls_parts = []
    latitude = longitude = None

    for path in sorted(Path(directory).glob("*.nc"), key=_natural_key):
        with netCDF4.Dataset(str(path)) as dataset:
            if "o3col" not in dataset.variables:
                continue
            ozone = _clean(dataset.variables["o3col"][:], str(path))
            if ozone.ndim == 4:
                ozone = np.nanmean(ozone, axis=1)
            if ozone.ndim != 3:
                raise DataError(f"Invalid ozone grid in {path}: {ozone.shape}")

            file_latitude = _coordinate(dataset, ("lat", "latitude"))
            file_longitude = _coordinate(dataset, ("lon", "longitude"))
            if not ozone_parts:
                latitude, longitude = file_latitude, file_longitude
            elif not np.array_equal(latitude, file_latitude) or not np.array_equal(
                longitude, file_longitude
            ):
                raise DataError(f"Spatial grid mismatch in {path}")

            solar_longitude = _read_ls(dataset, path)
            if len(solar_longitude) != ozone.shape[0]:
                raise DataError(f"Ozone and solar longitude lengths differ in {path}")
            ozone_parts.append(ozone)
            ls_parts.append(solar_longitude)

    if not ozone_parts:
        raise FileNotFoundError(f"No OpenMARS NetCDF files found in {directory}")
    return (
        _clean(np.concatenate(ozone_parts), "OpenMARS ozone"),
        np.concatenate(ls_parts).astype(np.float32),
        latitude,
        longitude,
    )


def load_mcd(directory, target_ls):
    features_by_variable = {value[1]: [] for value in MCD_VARIABLES.values()}
    solar_longitude_parts = []
    first_variable = MCD_VARIABLES["U"][0]

    for path in sorted(Path(directory).glob("*.nc"), key=_natural_key):
        with netCDF4.Dataset(str(path)) as dataset:
            if first_variable not in dataset.variables:
                continue
            missing = [
                variable
                for variable, _ in MCD_VARIABLES.values()
                if variable not in dataset.variables
            ]
            if missing:
                raise DataError(f"MCD file {path} is missing variables {missing}")
            for variable, short_name in MCD_VARIABLES.values():
                features_by_variable[short_name].append(
                    _merge_mcd_hours(dataset.variables[variable][:], f"{path}:{variable}")
                )
            solar_longitude_parts.append(_expand_mcd_ls(dataset, path, first_variable))

    if not solar_longitude_parts:
        raise FileNotFoundError(f"No usable MCD NetCDF files found in {directory}")

    mcd_ls = _unwrap_ls(np.concatenate(solar_longitude_parts))
    order = np.argsort(mcd_ls)
    sorted_ls = mcd_ls[order]
    result = {}
    for short_name, chunks in features_by_variable.items():
        values = np.concatenate(chunks, axis=0)[order]
        result[short_name] = _clean(
            interp1d(
                sorted_ls,
                values,
                axis=0,
                bounds_error=False,
                fill_value="extrapolate",
            )(target_ls),
            f"interpolated MCD {short_name}",
        )
    return result


def split_window_starts(time_count, window=20, horizon=20):
    legal_count = int(time_count) - int(window) - int(horizon) + 1
    boundary_gap = int(window) + int(horizon) - 1
    usable_count = legal_count - 2 * boundary_gap
    if usable_count < 3:
        raise DataError("Not enough time steps for the chronological 70/15/15 split")

    exact = [0.70 * usable_count, 0.15 * usable_count, 0.15 * usable_count]
    counts = [int(value) for value in exact]
    remainder = usable_count - sum(counts)
    order = sorted(
        range(3), key=lambda index: (exact[index] - counts[index], -index), reverse=True
    )
    for index in order[:remainder]:
        counts[index] += 1

    all_starts = np.arange(legal_count, dtype=np.int64)
    train_end = counts[0]
    validation_start = train_end + boundary_gap
    validation_end = validation_start + counts[1]
    test_start = validation_end + boundary_gap
    return {
        "train": all_starts[:train_end],
        "validation": all_starts[validation_start:validation_end],
        "test": all_starts[test_start : test_start + counts[2]],
    }


def _load_topography(path, target_latitude, target_longitude):
    with netCDF4.Dataset(str(path)) as dataset:
        required = ("elevation", "latitude", "longitude")
        missing = [name for name in required if name not in dataset.variables]
        if missing:
            raise DataError(f"Topography file is missing variables {missing}")
        elevation = _clean(dataset.variables["elevation"][:], "MOLA elevation")
        latitude = _clean(dataset.variables["latitude"][:], "MOLA latitude")
        longitude = _clean(dataset.variables["longitude"][:], "MOLA longitude")

    if elevation.shape != (latitude.size, longitude.size):
        raise DataError("Topography dimensions do not match its coordinate axes")
    if latitude.ndim != 1 or longitude.ndim != 1:
        raise DataError("Topography coordinates must be one-dimensional")

    lat_order = np.argsort(latitude)
    lon_modulo = np.mod(longitude, 360.0)
    lon_order = np.argsort(lon_modulo)
    sorted_latitude = latitude[lat_order]
    sorted_longitude = lon_modulo[lon_order]
    sorted_elevation = elevation[np.ix_(lat_order, lon_order)]
    longitude_extended = np.concatenate(
        ([sorted_longitude[-1] - 360.0], sorted_longitude, [sorted_longitude[0] + 360.0])
    )
    elevation_extended = np.concatenate(
        (sorted_elevation[:, -1:], sorted_elevation, sorted_elevation[:, :1]), axis=1
    )
    target_lon = np.mod(target_longitude, 360.0)
    along_longitude = np.stack(
        [np.interp(target_lon, longitude_extended, row) for row in elevation_extended],
        axis=0,
    )
    output = np.stack(
        [
            np.interp(target_latitude, sorted_latitude, along_longitude[:, index])
            for index in range(len(target_lon))
        ],
        axis=1,
    )
    return _clean(output, "resampled MOLA elevation")


def load_dataset(data_root, openmars_dir, mcd_dir, topography_path):
    """Load files from data_root while keeping NetCDF paths ASCII and relative."""
    data_root = Path(data_root).resolve()
    previous_directory = Path.cwd()
    os.chdir(data_root)
    try:
        ozone, ls, latitude, longitude = load_openmars(openmars_dir)
        if latitude is None or longitude is None:
            raise DataError("OpenMARS files must include latitude and longitude")
        mcd = load_mcd(mcd_dir, _unwrap_ls(ls))

        channels = [ozone, mcd["u"], mcd["v"], mcd["fluxsurf_dn_sw"], mcd["temp"]]
        time_count = min(len(values) for values in channels)
        height = min(values.shape[1] for values in channels)
        width = min(values.shape[2] for values in channels)
        raw = np.stack(
            [values[:time_count, :height, :width] for values in channels], axis=-1
        ).astype(np.float32)
        if (height, width) != (36, 72):
            raise DataError(f"Expected the paper's 36 x 72 grid, got {height} x {width}")
        ls = ls[:time_count]
        latitude = latitude[:height]
        longitude = longitude[:width]
        topography = _load_topography(
            topography_path, latitude, longitude
        )
    finally:
        os.chdir(previous_directory)

    starts = split_window_starts(time_count)
    window, horizon = 20, 20
    fit_input_indices = np.unique(
        np.concatenate([np.arange(start, start + window) for start in starts["train"]])
    )
    fit_target_indices = np.unique(
        np.concatenate(
            [
                np.arange(start + window, start + window + horizon)
                for start in starts["train"]
            ]
        )
    )

    means = []
    scales = []
    inputs = np.empty_like(raw, dtype=np.float32)
    for channel in range(raw.shape[-1]):
        scaler = StandardScaler().fit(
            raw[fit_input_indices, ..., channel].reshape(len(fit_input_indices), -1)
        )
        mean = scaler.mean_.reshape(height, width).astype(np.float32)
        scale = scaler.scale_.reshape(height, width).astype(np.float32)
        inputs[..., channel] = (
            (raw[..., channel] - mean) / (scale + 1e-6)
        ).astype(np.float32)
        means.append(mean)
        scales.append(scale)

    target_mean = float(raw[fit_target_indices, ..., 0].mean())
    target_scale = float(raw[fit_target_indices, ..., 0].std())
    target = ((raw[..., 0] - target_mean) / (target_scale + 1e-6)).astype(np.float32)
    manifest = []
    for directory_name in (openmars_dir, mcd_dir):
        for path in sorted((data_root / directory_name).glob("*.nc"), key=_natural_key):
            stat = path.stat()
            manifest.append(
                {"directory": str(directory_name), "name": path.name, "size": stat.st_size}
            )
    fingerprint = hashlib.sha256(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()

    normalization = {
        "input_channel_order": ["O3", "U", "V", "S", "T"],
        "input_mean": [values.tolist() for values in means],
        "input_scale": [values.tolist() for values in scales],
        "target_mean": target_mean,
        "target_scale": target_scale,
        "dataset_fingerprint": fingerprint,
        "time_steps": time_count,
        "grid_shape": [height, width],
        "split_window_counts": {name: len(value) for name, value in starts.items()},
        "split_policy": SPLIT_POLICY,
    }
    return PreparedData(
        inputs=inputs.transpose(0, 3, 1, 2).copy(),
        target=target,
        ls=ls,
        topography=topography[None, ...],
        latitude=latitude,
        split_starts=starts,
        normalization=normalization,
    )

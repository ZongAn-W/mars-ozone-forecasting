"""Train and evaluate the paper's three-position shared-gate model."""

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from data import load_dataset
from models.gate_composition_cnn import build_model


ROOT = Path(__file__).resolve().parent.parent
CONFIG = json.loads((ROOT / "src" / "main_model.json").read_text(encoding="utf-8"))


class ForecastWindows(Dataset):
    def __init__(self, data, split):
        self.data = data
        self.starts = data.split_starts[split]

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, index):
        start = int(self.starts[index])
        history_end = start + 20
        return (
            torch.from_numpy(self.data.inputs[start:history_end]),
            torch.from_numpy(self.data.ls[start:history_end]),
            torch.from_numpy(self.data.target[history_end:history_end + 20, None]),
        )


def forward_batch(model, batch, topography, device):
    inputs, ls, target = (tensor.to(device) for tensor in batch)
    terrain = topography.unsqueeze(0).expand(inputs.shape[0], -1, -1, -1)
    return model(inputs, ls, terrain), target


def metrics_from_totals(totals):
    squared_error, absolute_error, target_sum, target_square, smape_sum, count = totals
    mse = squared_error / count
    variance = target_square - target_sum ** 2 / count
    return {
        "rmse": float(np.sqrt(mse)),
        "r2": float(1.0 - squared_error / variance) if variance > 0 else 0.0,
        "mae": float(absolute_error / count),
        "smape": float(100.0 * smape_sum / count),
    }


@torch.no_grad()
def evaluate(model, loader, topography, device, normalization):
    model.eval()
    loss_sum = 0.0
    count = 0
    totals = np.zeros((20, 6), dtype=np.float64)
    mean = normalization["target_mean"]
    scale = normalization["target_scale"] + 1e-6
    for batch in loader:
        prediction, target = forward_batch(model, batch, topography, device)
        loss = nn.functional.smooth_l1_loss(prediction, target)
        if not torch.isfinite(loss):
            raise FloatingPointError("Evaluation loss is not finite")
        loss_sum += loss.item() * target.numel()
        count += target.numel()
        predicted = prediction.cpu().numpy().astype(np.float64) * scale + mean
        observed = target.cpu().numpy().astype(np.float64) * scale + mean
        error = predicted - observed
        absolute_error = np.abs(error)
        axes = (0, 2, 3, 4)
        totals[:, 0] += np.square(error).sum(axis=axes)
        totals[:, 1] += absolute_error.sum(axis=axes)
        totals[:, 2] += observed.sum(axis=axes)
        totals[:, 3] += np.square(observed).sum(axis=axes)
        totals[:, 4] += (
            2.0 * absolute_error / (np.abs(observed) + np.abs(predicted) + 1e-8)
        ).sum(axis=axes)
        totals[:, 5] += target.numel() // 20
    per_step = [
        {"step": index + 1, **metrics_from_totals(values)}
        for index, values in enumerate(totals)
    ]
    return loss_sum / count, metrics_from_totals(totals.sum(axis=0)), per_step


def train(model, loaders, topography, device, data, output, protocol, log):
    optimizer = torch.optim.Adam(model.parameters(), lr=protocol["learning_rate"])
    best_loss = float("inf")
    best_epoch = 0
    patience = 0
    checkpoint = output / "best.pth"
    history_path = output / "history.csv"
    with history_path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["epoch", "train_loss", "validation_loss", "validation_rmse"])
        for epoch in range(1, protocol["epochs"] + 1):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            loss_sum = 0.0
            count = 0
            for batch_index, batch in enumerate(loaders["train"], start=1):
                prediction, target = forward_batch(model, batch, topography, device)
                loss = nn.functional.smooth_l1_loss(prediction, target)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Training loss is not finite")
                # Preserve the paper's accumulation rule, including the tail update.
                (loss / protocol["accum_steps"]).backward()
                if batch_index % protocol["accum_steps"] == 0 or batch_index == len(loaders["train"]):
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                loss_sum += loss.item() * target.numel()
                count += target.numel()
                if batch_index % 100 == 0:
                    log(f"Epoch {epoch}, batch {batch_index}/{len(loaders['train'])}")
            validation_loss, validation_metrics, _ = evaluate(
                model, loaders["validation"], topography, device, data.normalization
            )
            writer.writerow([epoch, loss_sum / count, validation_loss, validation_metrics["rmse"]])
            handle.flush()
            log(
                f"Epoch {epoch}: train loss {loss_sum / count:.6f}, "
                f"validation loss {validation_loss:.6f}, "
                f"validation RMSE {validation_metrics['rmse']:.6f}"
            )
            if validation_loss < best_loss:
                best_loss = validation_loss
                best_epoch = epoch
                patience = 0
                # Replace only after a complete checkpoint has been written.
                pending = output / "best.pending.pth"
                torch.save(model.state_dict(), pending)
                pending.replace(checkpoint)
            else:
                patience += 1
                if patience >= protocol["early_stopping_patience"]:
                    log(f"Early stopping at epoch {epoch}")
                    break
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    return best_epoch


def run_seed(args, data, seed, output):
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device(args.device)
    protocol = CONFIG["protocol"]
    model = build_model(CONFIG["build_config"]).to(device)
    topography = torch.from_numpy(data.topography).to(device)
    micro_batch = protocol["batch_size"] // protocol["accum_steps"]
    loaders = {
        split: DataLoader(
            ForecastWindows(data, split), batch_size=micro_batch, shuffle=split == "train"
        )
        for split in ("train", "validation", "test")
    }
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    with (output / "run.log").open("x", encoding="utf-8") as handle:
        def log(message):
            print(message, flush=True)
            handle.write(message + "\n")
            handle.flush()

        metadata = {
            "seed": seed,
            "configuration": CONFIG,
            "normalization": data.normalization,
            "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
            "torch_version": str(torch.__version__),
            "device": str(device),
            "mode": "evaluation" if args.checkpoint else "training",
        }
        (output / "run.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        log(f"Seed {seed}, device {device}, parameters {metadata['parameter_count']:,}")
        best_epoch = None
        if args.checkpoint:
            checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
            state = checkpoint.get(
                "model_state_dict", checkpoint.get("state_dict", checkpoint)
            )
            model.load_state_dict(state, strict=True)
        elif not args.dry_run:
            best_epoch = train(model, loaders, topography, device, data, output, protocol, log)
        if args.dry_run:
            model.eval()
            with torch.no_grad():
                prediction, target = forward_batch(
                    model, next(iter(loaders["train"])), topography, device
                )
            loss = nn.functional.smooth_l1_loss(prediction, target)
            if prediction.shape != target.shape or not torch.isfinite(loss):
                raise ValueError("Dry run produced an invalid forecast")
            log(f"Dry run passed, prediction shape {tuple(prediction.shape)}, loss {loss.item():.6f}")
            return None
        loss, metrics, per_step = evaluate(
            model, loaders["test"], topography, device, data.normalization
        )
        result = {
            "seed": seed,
            "best_epoch": best_epoch,
            "test_loss": loss,
            "metrics": metrics,
            "per_step": per_step,
            "elapsed_seconds": time.monotonic() - started,
        }
        (output / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        log(f"Test metrics {json.dumps(metrics)}")
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument(
        "--topography", type=Path,
        default=Path("topography/project_assets/mola_topography_5deg.nc"),
        help="MOLA NetCDF path, relative to data-root or absolute",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, choices=CONFIG["protocol"]["seeds"])
    parser.add_argument("--run-name", default=datetime.now().strftime("paper-main-%Y%m%d-%H%M%S-%f"))
    parser.add_argument("--checkpoint", type=Path, help="Evaluate existing weights on the test set")
    parser.add_argument("--dry-run", action="store_true", help="Load data and check one forward pass")
    args = parser.parse_args()
    if args.run_name in (".", "..") or Path(args.run_name).name != args.run_name:
        parser.error("--run-name must be a single directory name")
    if args.checkpoint and args.seed is None:
        parser.error("--checkpoint requires --seed to identify the evaluated run")
    data = load_dataset(
        args.data_root.resolve(), "OpenMARS", "MCD", args.topography
    )
    print(f"Data windows {data.normalization['split_window_counts']}", flush=True)
    seeds = [args.seed] if args.seed is not None else CONFIG["protocol"]["seeds"]
    if args.dry_run:
        seeds = seeds[:1]
    output = ROOT / "outputs" / args.run_name
    output.mkdir(parents=True, exist_ok=False)
    results = []
    for seed in seeds:
        result = run_seed(args, data, seed, output / f"seed-{seed}")
        if result is not None:
            results.append(result)
    if results:
        values = {name: [result["metrics"][name] for result in results] for name in results[0]["metrics"]}
        summary = {
            name: {"mean": float(np.mean(value)), "std": float(np.std(value, ddof=0))}
            for name, value in values.items()
        }
        (output / "summary.json").write_text(
            json.dumps({"seeds": seeds, "metrics": summary}, indent=2), encoding="utf-8"
        )
        print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

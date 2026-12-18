"""Run dataset training/evaluation and write weights and result tables."""
import csv
import json
from dataclasses import asdict

import numpy as np

from ..data.loading import load_data, train_scaler
from ..settings import DATASETS, HORIZONS, MODEL, PCA_RANK, SPLIT_OFFSET
from .train import train_model
from .evaluate import score_model


def run_dataset(name, data_dir, output_dir):
    dataset = DATASETS[name]
    raw = load_data(data_dir, name, dataset)
    train_end, val_end = int(len(raw) * 0.6), int(len(raw) * 0.8)
    mean, scale = train_scaler(raw[:train_end])
    train = ((raw[:train_end].astype(np.float64) - mean) / scale).astype(np.float32)
    print(f"{name}: training scaler, original TinyCycle and PCA weights", flush=True)
    fitted = train_model(train, dataset)
    del train
    data = ((raw.astype(np.float64) - mean) / scale).astype(np.float32)
    first = val_end + SPLIT_OFFSET
    print(f"{name}: testing {len(data) - first} time steps", flush=True)
    metrics = score_model(data, first, **fitted)

    folder = output_dir / name
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / "weights.npz", **fitted, mean=mean, scale=scale)
    settings = dict(
        model=asdict(MODEL), pca_rank=PCA_RANK, pca_source="levels",
        base_regularization=dataset.base_regularization, pca_ridge=dataset.pca_ridge,
        bounds=[train_end, val_end, len(data)], horizons=HORIZONS,
    )
    (folder / "settings.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    rows = [
        dict(dataset=name, horizon=h, test_mse=mse, test_mae=mae,
             test_first_origin=first, test_origins=len(data) - h - first + 1)
        for h, (mse, mae) in zip(HORIZONS, metrics, strict=True)
    ]
    write_csv(folder / "results.csv", rows)
    print(f"{name}: MSE={metrics[:, 0].mean():.6f}, MAE={metrics[:, 1].mean():.6f}", flush=True)
    return rows


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_summary(output_dir, rows, names):
    write_csv(output_dir / "per_task.csv", rows)
    summary = []
    for name in (*names, "Average"):
        selected = rows if name == "Average" else [row for row in rows if row["dataset"] == name]
        summary.append(dict(dataset=name, **{
            metric: float(np.mean([row[metric] for row in selected]))
            for metric in ("test_mse", "test_mae")
        }))
    write_csv(output_dir / "summary.csv", summary)
    print("\n| Dataset | MSE | MAE |\n|---|---:|---:|")
    for row in summary:
        print(f"| {row['dataset']} | {row['test_mse']:.3f} | {row['test_mae']:.3f} |")

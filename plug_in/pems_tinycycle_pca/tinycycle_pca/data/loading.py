"""PEMS flow loading, normalization statistics and bounded window batches."""
import numpy as np


def load_data(data_dir, name, dataset):
    path = data_dir / f"{name}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Pass the directory containing the PEMS NPZ files.")
    with np.load(path, allow_pickle=False) as archive:
        raw = np.ascontiguousarray(archive["data"][:, :, 0])
    if raw.shape != dataset.shape or not np.isfinite(raw).all():
        raise ValueError(f"Unexpected shape or nonfinite observations for {name}")
    return raw


def train_scaler(raw_train):
    train = raw_train.astype(np.float64)
    mean = train.mean(axis=0)
    scale = train.std(axis=0)
    scale[scale == 0] = 1.0
    return mean, scale


def batches(origins, width, lookback):
    size = max(1, min(64, 1_200_000 // (width * lookback)))
    return np.array_split(origins, (len(origins) + size - 1) // size)

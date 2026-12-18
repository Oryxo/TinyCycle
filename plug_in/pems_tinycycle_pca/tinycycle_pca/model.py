"""TinyCycle-PCA configuration and recursive prediction."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Config:
    period: int
    order: int
    center: bool
    tau: float

    @property
    def lookback(self):
        return self.period * self.order


def forecast_kernel(config, weights, horizon):
    """Unroll the same-phase recurrence into weights on the observed window."""
    weights = weights[::-1]
    cycles = (horizon + config.period - 1) // config.period
    kernel = np.zeros((cycles, config.order + 1))
    kernel[0, :-1] = weights
    for i in range(1, cycles):
        previous = kernel[i - 1, :-1]
        kernel[i, :-1] = previous[-1] * weights
        kernel[i, 1:-1] += previous[:-1]
    if config.center:
        kernel[:, -1] = 1 - kernel[:, :-1].sum(axis=1)
    return kernel


def predict_components(history, config, kernel, horizon):
    """Return the base forecast and the boundary feature before scaling by g."""
    batch, _, width = history.shape
    past = history.reshape(batch, config.order, config.period, width)
    x = np.ascontiguousarray(past.transpose(0, 2, 3, 1))
    prediction = (x @ np.ascontiguousarray(kernel[:, :-1].T)).transpose(0, 3, 1, 2)
    prediction = prediction.reshape(batch, -1, width)[:, :horizon]
    if config.center:
        response = np.repeat(kernel[:, -1], config.period)[:horizon]
        prediction += history.mean(axis=1, dtype=np.float64)[:, None, :] * response[None, :, None]
    residual = history[:, -1] - past[:, :, -1].mean(axis=1, dtype=np.float64)
    decay = np.exp(-np.arange(1, horizon + 1) / (config.period * config.tau))
    return prediction, residual[:, None, :] * decay[None, :, None]


def predict(history, config, base, loadings, subspace, gain, horizon):
    """Forecast a batch of standardized histories shaped (batch, H, channels)."""
    base_kernel = forecast_kernel(config, base, horizon)
    subspace_kernel = forecast_kernel(config, subspace, horizon)
    baseline, boundary = predict_components(history, config, base_kernel, horizon)
    update, _ = predict_components(history @ loadings, config, subspace_kernel - base_kernel, horizon)
    return baseline + update @ loadings.T + gain * boundary

"""Rolling evaluation on the standardized PEMS flow scale."""
import numpy as np

from ..data.loading import batches
from ..model import forecast_kernel, predict_components
from ..settings import HORIZONS, MODEL

MAX_HORIZON = max(HORIZONS)


def score_model(data, first, base, gains, loadings, subspace):
    """Evaluate TinyCycle-PCA at every valid test origin on all channels."""
    origins = np.arange(first, len(data) - min(HORIZONS) + 1)
    factors = data.astype(np.float64) @ loadings
    base_kernel = forecast_kernel(MODEL, base, MAX_HORIZON)
    update_kernel = forecast_kernel(MODEL, subspace, MAX_HORIZON) - base_kernel
    offsets = np.arange(-MODEL.lookback, 0)
    leads = np.arange(MAX_HORIZON)
    errors = np.zeros((len(HORIZONS), 2))
    counts = np.zeros(len(HORIZONS), dtype=np.int64)
    for at in batches(origins, data.shape[1], MODEL.lookback):
        history = at[:, None] + offsets
        prediction, boundary = predict_components(data[history], MODEL, base_kernel, MAX_HORIZON)
        update, _ = predict_components(factors[history], MODEL, update_kernel, MAX_HORIZON)
        target = data[np.minimum(at[:, None] + leads, len(data) - 1)]
        error = prediction - target + update @ loadings.T
        for i, h in enumerate(HORIZONS):
            n = np.searchsorted(at, len(data) - h, side="right")
            residual = error[:n, :h] + gains[i] * boundary[:n, :h]
            errors[i] += np.einsum("thc,thc->", residual, residual), np.abs(residual).sum()
            counts[i] += residual.size
    metrics = errors / counts[:, None]
    if not np.isfinite(metrics).all():
        raise ValueError("Nonfinite test metrics")
    return metrics

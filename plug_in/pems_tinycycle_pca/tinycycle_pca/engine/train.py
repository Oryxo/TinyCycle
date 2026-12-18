"""Fit cycle weights, PCA channel loadings and boundary corrections."""
import numpy as np
from scipy.fft import irfft, next_fast_len, rfft
from scipy.linalg import eigh, solve

from ..data.loading import batches
from ..model import forecast_kernel, predict_components
from ..settings import BOUNDARY_FIT_ORIGINS, HORIZONS, MODEL, PCA_RANK

MAX_HORIZON = max(HORIZONS)


def channel_basis(train, rank):
    values = train.copy()
    values -= values.mean(axis=0)
    covariance = values.T @ values
    width = covariance.shape[0]
    _, axes = eigh(covariance, subset_by_index=(width - rank, width - 1))
    return np.ascontiguousarray(axes[:, ::-1])


def lag_gram(factors, length):
    """Cross-products over all one-step training targets starting at length."""
    data = np.ascontiguousarray(factors.T)
    nfft = next_fast_len(2 * data.shape[1] - 1)
    corr = np.zeros(length + 1)
    blocks = np.array_split(data, (len(data) + 31) // 32)
    for block in blocks:
        power = np.abs(rfft(block, n=nfft, axis=1)) ** 2
        corr += irfft(power.sum(axis=0), n=nfft)[:length + 1]

    # Adjust the FFT autocorrelations for the fixed set of training targets.
    tail = data[:, -length:]
    for lag in range(length):
        corr[lag] -= np.einsum("ct,ct->", tail[:, :length-lag], tail[:, lag:])
    gram = np.empty((length + 1, length + 1))
    gram[0, :] = gram[:, 0] = corr
    delta = tail.T @ tail - data[:, :length].T @ data[:, :length]
    for i in range(length):
        gram[i+1, i+1:] = gram[i, i:length] + delta[i, i:]
        gram[i+1:, i+1] = gram[i+1, i+1:]

    return gram


def fit_base(train, config, regularization):
    """Fit TinyCycle's original shared weights with the age-weighted penalty."""
    scale = train.std(axis=0, ddof=1).clip(1e-4)
    gram = lag_gram(train / scale, config.lookback)
    lags = config.lookback - config.period * np.arange(1, config.order + 1)
    matrix = gram[np.ix_(lags, lags)]
    target = gram[lags, -1]
    if regularization and config.order > 1:
        age = (np.arange(1, config.order + 1, dtype=np.float64) / config.order) ** 2
        edges = np.outer(age, age)
        np.fill_diagonal(edges, 0.0)
        penalty = np.diag(edges.sum(axis=1)) - edges
        penalty *= np.diag(matrix).mean() / np.diag(penalty).mean()
        matrix += regularization * penalty
    scale = np.diag(matrix).max()
    weights = solve(matrix / scale, target / scale, assume_a="pos")
    return weights


def fit_subspace(factors, config, base, ridge):
    """Fit the subspace weights v with ridge shrinkage toward the frozen w."""
    gram = lag_gram(factors, config.lookback)
    lag = config.lookback - config.period * np.arange(1, config.order + 1)
    matrix = gram[np.ix_(lag, lag)]
    residual = gram[lag, -1] - matrix @ base
    eigenvalues, eigenvectors = eigh(matrix, driver="evd")
    scale = np.trace(matrix) / config.order
    if scale <= 0:
        raise ValueError("The training factors have no variation")
    projected = eigenvectors.T @ residual
    return base + eigenvectors @ (
        projected / np.maximum(eigenvalues + ridge * scale, scale * 1e-12)
    )


def fit_boundary(train, base):
    """Fit one output-side gain per horizon using training windows only."""
    origins = np.unique(np.linspace(
        MODEL.lookback, len(train) - MAX_HORIZON, BOUNDARY_FIT_ORIGINS
    ).round().astype(int))
    offsets = np.arange(-MODEL.lookback, 0)
    leads = np.arange(MAX_HORIZON)
    kernel = forecast_kernel(MODEL, base, MAX_HORIZON)
    numerator, denominator = np.zeros((2, len(HORIZONS)))
    for at in batches(origins, train.shape[1], MODEL.lookback):
        history = train[at[:, None] + offsets]
        prediction, feature = predict_components(history, MODEL, kernel, MAX_HORIZON)
        error = prediction - train[at[:, None] + leads]
        for i, h in enumerate(HORIZONS):
            e, f = error[:, :h], feature[:, :h]
            numerator[i] -= np.einsum("thc,thc->", e, f)
            denominator[i] += np.einsum("thc,thc->", f, f)
    return np.clip(numerator / np.maximum(denominator, 1e-30), 0.0, 1.0)


def train_model(train, dataset):
    train64 = train.astype(np.float64)
    base = fit_base(train64, MODEL, dataset.base_regularization)
    gains = fit_boundary(train, base)
    loadings = channel_basis(train64, PCA_RANK)
    subspace = fit_subspace(train64 @ loadings, MODEL, base, dataset.pca_ridge)
    return dict(base=base, gains=gains, loadings=loadings, subspace=subspace)

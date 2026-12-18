"""Boundary calibration on validation data and rolling test metrics."""
import math

import torch

from ..data.loading import input_at
from ..settings import HORIZONS, TAUS


def amp():
    return torch.autocast('cuda', dtype=torch.bfloat16)


@torch.inference_mode()
def calibrate(model, data, first, stop, origins):
    model.eval()
    model.gain.zero_()
    n = data.shape[-1]
    lead = torch.arange(96, device=data.device)
    tau = torch.tensor(TAUS, device=data.device)
    decay = torch.exp(-(lead[None, :] + 1) / tau[:, None])
    base = torch.linspace(first, stop - 96, origins, device=data.device).long()
    error_sums = torch.zeros(96, 3, dtype=torch.float64, device=data.device)
    for ids in base.split(12):
        history = input_at(data, ids, model.lookback)
        edge = history[:, -1] - history[:, model.period - 1::model.period].mean(1)
        with amp():
            err = model(history).float() - data[ids[:, None] + lead]
        error_sums[:, 0] += err.square().sum((0, 2))
        error_sums[:, 1] += (err * edge[:, None]).sum((0, 2))
        error_sums[:, 2] += edge.square().sum()
    result = {}
    for h in HORIZONS:
        err, cross, norm = error_sums[:h].T
        weighted_cross = decay[:, :h].double() @ cross
        weighted_norm = decay[:, :h].double().square() @ norm
        gain = (-weighted_cross / weighted_norm.clamp_min(1e-12)).clamp(0, 1.5)
        score = (err.sum() + 2*gain*weighted_cross + gain.square()*weighted_norm) / (len(base)*h*n)
        candidates = list(zip(TAUS, gain.tolist(), score.tolist()))
        if not all(math.isfinite(mse) for _, _, mse in candidates):
            raise FloatingPointError(f'Nonfinite validation MSE for H={h}')
        selected = min(candidates, key=lambda item: item[2])
        result[h] = dict(zip(('tau', 'gain', 'mse'), selected))
    return result


@torch.inference_mode()
def test_model(model, data, first, horizons, calibration):
    model.eval()
    model.gain.zero_()
    starts = {h: torch.arange(first, len(data)-h+1, device=data.device) for h in horizons}
    lead = torch.arange(max(horizons), device=data.device)
    weights = {h: calibration[h]['gain'] * torch.exp(-(lead[:h] + 1) / calibration[h]['tau']) for h in horizons}
    totals = torch.zeros(len(horizons), 2, device=data.device, dtype=torch.float64)
    for offset in range(0, len(starts[min(horizons)]), 12):
        ids = starts[min(horizons)][offset:offset+12]
        active = [h for h in horizons if offset < len(starts[h])]
        history = input_at(data, ids, model.lookback)
        edge = history[:, -1] - history[:, model.period-1::model.period].mean(1)
        with amp():
            forecast = model(history, max(active)).float()
        for j, h in enumerate(horizons):
            count = min(len(ids), len(starts[h])-offset)
            if count <= 0:
                continue
            error = forecast[:count, :h] + edge[:count, None] * weights[h][None, :, None]
            error -= data[ids[:count, None] + lead[:h]]
            totals[j] += torch.stack((error.square().sum(), error.abs().sum()))
    scores = {}
    for h, (mse, mae) in zip(horizons, totals.tolist()):
        divisor = len(starts[h]) * h * data.shape[-1]
        scores[h] = dict(mse=mse/divisor, mae=mae/divisor, origins=len(starts[h]))
    return scores

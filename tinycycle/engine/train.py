"""Fit shared cycle weights, boundary gains and final selected checkpoints."""
import math
import time
from types import SimpleNamespace

import numpy as np
import torch

from ..config import FINAL_LOOKBACK_RULE, final_configuration
from ..data.loading import development_data
from ..io import read_json, require_files, save_json, write_csv
from ..models import Model
from ..search.selection import RULE, SHARED_FIELDS
from .evaluate import evaluate


def sample_times(start, stop, limit):
    if type(limit) is not int or limit < 1:
        raise ValueError("fit_samples must be a positive integer")
    if stop <= start:
        raise ValueError("training split has no eligible fitting origins")
    times = torch.arange(start, stop)
    if len(times) > limit:
        indices = torch.linspace(0, len(times) - 1, limit).round().long().unique()
        times = times[indices]
    return times


def solve_weights(gram, cross):
    """Numerically checked, unconstrained least squares on a small system."""
    system = (gram + gram.T) * 0.5
    scale = system.diagonal().abs().max().clamp_min(1e-12)
    system, target = system / scale, cross / scale
    rtol = torch.finfo(torch.float64).eps * len(system) * 10
    spectrum = torch.linalg.eigvalsh(system).abs()
    if spectrum.min() <= spectrum.max() * rtol:
        return torch.linalg.pinv(system, rtol=rtol, hermitian=True) @ target
    solution, info = torch.linalg.solve_ex(system, target)
    residual = torch.linalg.vector_norm(system @ solution - target)
    if info or not torch.isfinite(solution).all() or residual > 1e-8 * max(
        1.0, float(torch.linalg.vector_norm(target))
    ):
        solution = torch.linalg.pinv(system, rtol=rtol, hermitian=True) @ target
    return solution


def sharing_penalty(gram):
    """Older weights share more strongly; the shared mean is eliminated analytically."""
    q = len(gram)
    if q == 1:
        return torch.zeros_like(gram)
    age = torch.arange(1, q + 1, dtype=torch.float64, device=gram.device) / q
    a = age.square()
    edges = a[:, None] * a[None, :]
    edges.fill_diagonal_(0)
    matrix = torch.diag(edges.sum(1)) - edges
    return matrix / matrix.diagonal().mean().clamp_min(1e-12)


@torch.no_grad()
def fit_model(model, train, args):
    if train.ndim != 2 or train.shape[1] < 1:
        raise ValueError("train must have shape [time, channels]")
    if not math.isfinite(args.regularization) or args.regularization < 0:
        raise ValueError("regularization must be finite and nonnegative")
    if args.batch_size < 1:
        raise ValueError("batch_size must be positive")
    if train.device != model.theta.device:
        raise ValueError("training data and model must be on the same device")
    order, device = model.order, train.device
    # Preserve the original selection grid's origins; an extended final window
    # must also fit fully before the first target (especially for P=4 or P=8).
    start = max(model.seq_len, model.period * min(30, 720 // model.period))
    times = sample_times(start, len(train), args.fit_samples).to(device)
    scale = train.std(0, unbiased=True).clamp_min(1e-4).double()
    gram = torch.zeros(order, order, dtype=torch.float64, device=device)
    cross = torch.zeros(order, dtype=torch.float64, device=device)
    lags = model.period * torch.arange(1, order + 1, device=device)
    batch = max(1, min(256, 2_000_000 // (train.shape[1] * order)))
    for selected in times.split(batch):
        x = train[selected[:, None] - lags].permute(0, 2, 1).double()
        x.div_(scale[None, :, None])
        y = train[selected].double() / scale[None, :]
        x, y = x.reshape(-1, order), y.reshape(-1)
        gram.add_(x.T @ x)
        cross.add_(x.T @ y)
    penalty_scale = gram.diagonal().mean().clamp_min(1e-12)
    regularized = gram + args.regularization * penalty_scale * sharing_penalty(gram)
    model.theta.copy_(solve_weights(regularized, cross))

    model.boundary_gain.zero_()
    times = sample_times(start, len(train) - model.pred_len + 1, args.fit_samples).to(device)
    history_offsets = torch.arange(-model.seq_len, 0, device=device)
    future_offsets = torch.arange(model.pred_len, device=device)
    batch = max(1, min(args.batch_size, 2_000_000 // ((model.seq_len + 2 * model.pred_len) * train.shape[1])))
    numerator = denominator = 0.0
    for selected in times.split(batch):
        history = train[selected[:, None] + history_offsets]
        target = train[selected[:, None] + future_offsets]
        feature = model.boundary_features(history)
        numerator += ((target - model(history)) * feature).sum().item()
        denominator += feature.square().sum().item()
    gain = numerator / denominator if denominator > 1e-30 else 0.0
    model.boundary_gain.fill_(min(1.0, max(0.0, gain)))
    return model


def verify_search(folder):
    path = folder / 'search_finished.json'
    if not path.exists():
        raise RuntimeError(f'Run the search stage first: {folder}')
    require_files(folder, read_json(path)['artifacts'])


def freeze_selected(dataset, args):
    folder = args.output_dir / dataset
    verify_search(folder)
    if (folder / 'frozen.json').exists():
        require_files(folder, read_json(folder / 'frozen.json')['artifacts'])
        print(f'Train {dataset}: using existing frozen checkpoints', flush=True)
        return
    identity = read_json(folder / 'dataset.json')
    grid = read_json(folder / 'search_spec.json')
    if grid.get('final_lookback_rule') != FINAL_LOOKBACK_RULE:
        raise RuntimeError('Expected the paper lookback-extension protocol')
    selected = read_json(folder / 'selected.json')
    if selected['selection_rule'] != RULE:
        raise RuntimeError('Expected horizon-shared validation selection')
    for row in selected['winners'].values():
        if {k: row[k] for k in SHARED_FIELDS} != selected['shared_configuration']:
            raise RuntimeError('Selected hyperparameters must be identical across horizons')
    development, scaler, actual_identity = development_data(identity)
    if actual_identity != identity or scaler != read_json(folder / 'scaler.json'):
        raise RuntimeError('Train/validation data or training scaler changed after search')
    train = development[:identity['train_end']].clone()
    metrics, fitted_files = [], []
    shared_theta = None
    for horizon in grid['horizons']:
        row = selected['winners'][str(horizon)]
        config = {'seq_len': row['lookback'], 'pred_len': horizon, 'period': row['period'],
                  'regularization': row['regularization'], 'revin': row['revin'],
                  'tau_cycles': row['tau_cycles'], 'fit_samples': grid['fit_samples'],
                  'batch_size': grid['batch_size']}
        tick = time.perf_counter()
        model = fit_model(Model(SimpleNamespace(**config)), train, SimpleNamespace(**config))
        selection_fit_seconds = time.perf_counter() - tick
        li = grid['regularizations'].index(row['regularization'])
        with np.load(folder / f'p{row["period"]}_train_weights.npz') as cache:
            expected = cache[f'{row["cycles"]}_{li}']
        theta_delta = float(np.max(np.abs(model.theta.detach().numpy() - expected)))
        gain_delta = abs(float(model.boundary_gain.detach()) - row['boundary_gain'])
        if theta_delta > 1e-7 or gain_delta > 1e-7:
            raise ArithmeticError('Independent final training disagrees with train-only search fit')
        validation = evaluate(model, development, identity['train_end'], identity['val_end'], args.batch_size)
        delta = abs(validation['mse'] - row['validation_mse'])
        if delta > 1e-7:
            raise ArithmeticError('Direct validation MSE disagrees with exact search statistics')
        # The selected short-window candidate is verified above. Table 1 then
        # changes only Q, deterministically, and refits both coefficients on
        # train. The new validation score is diagnostic and never ranks models.
        extended = final_configuration(row, horizon, grid)
        if extended['seq_len'] == config['seq_len']:
            elapsed = selection_fit_seconds
        else:
            tick = time.perf_counter()
            model = fit_model(Model(SimpleNamespace(**extended)), train, SimpleNamespace(**extended))
            elapsed = time.perf_counter() - tick
            validation = evaluate(model, development, identity['train_end'], identity['val_end'], args.batch_size)
        config = extended
        if shared_theta is None:
            shared_theta = model.theta.detach().clone()
        elif not torch.equal(shared_theta, model.theta.detach()):
            raise RuntimeError('Final cycle weights differ across shared horizons')
        ckpt, settings = folder / f'h{horizon}.pt', folder / f'h{horizon}_config.json'
        temporary = ckpt.with_suffix('.pt.tmp')
        torch.save(model.state_dict(), temporary)
        temporary.replace(ckpt)
        save_json(settings, config)
        fitted_files.extend([ckpt.name, settings.name])
        metrics.append({'dataset': dataset, 'horizon': horizon, 'parameters': model.order + 1,
                        'lookback': model.seq_len, 'cycles': model.order,
                        'selection_cycles': row['cycles'], 'selection_lookback': row['lookback'],
                        'selection_validation_mse': row['validation_mse'],
                        'validation_mse': validation['mse'], 'validation_mae': validation['mae'],
                        'validation_origins': validation['origins'], 'validation_elements': validation['elements'],
                        'train_seconds': elapsed, 'selection_theta_delta': theta_delta,
                        'selection_gain_delta': gain_delta, 'selection_validation_mse_delta': delta,
                        'first_train_target': max(model.seq_len, model.period * min(30, 720 // model.period))})
    write_csv(folder / 'validation_metrics.csv', metrics)
    files = ['selected.json', 'search_spec.json', 'dataset.json', 'scaler.json',
             'search_finished.json', 'validation_metrics.csv'] + fitted_files
    final_shared = dict(selected['shared_configuration'])
    final_shared['cycles'] = 720 // final_shared['period']
    save_json(folder / 'frozen.json', {'dataset': dataset, 'fit_split': 'train',
              'selection_split': 'validation', 'frozen_before_test': True,
              'selection_rule': RULE, 'selection_configuration': selected['shared_configuration'],
              'shared_configuration': final_shared, 'final_lookback_rule': FINAL_LOOKBACK_RULE,
              'shared_selection_score': selected['shared_selection_score'],
              'validation_normalizers': selected['validation_normalizers'],
              'horizons': grid['horizons'], 'artifacts': files,
              'checks': metrics})
    print(f'Train {dataset}: all {len(metrics)} final models trained and frozen before test', flush=True)

"""Rolling forecast metrics and evaluation of selected checkpoints."""
import time
from types import SimpleNamespace

import torch

from ..data.loading import test_data
from ..io import read_json, require_files, save_json, write_csv
from ..models import Model


@torch.no_grad()
def evaluate(model, data, first_origin, target_end, batch_size=64):
    if first_origin < model.seq_len or target_end > len(data):
        raise ValueError('Evaluation interval lacks its complete history or exceeds the supplied prefix')
    if first_origin + model.pred_len > target_end:
        raise ValueError('Split has no complete forecast window')
    origins = torch.arange(first_origin, target_end - model.pred_len + 1)
    past, future = torch.arange(-model.seq_len, 0), torch.arange(model.pred_len)
    batch_size = max(1, min(batch_size, 2_000_000 // ((model.seq_len + 2 * model.pred_len) * data.shape[1])))
    sse = sae = 0.
    count = 0
    before = {k: v.clone() for k, v in model.state_dict().items()}
    model.eval()
    for at in origins.split(batch_size):
        error = model(data[at[:, None] + past]) - data[at[:, None] + future]
        if not torch.isfinite(error).all():
            raise ArithmeticError('Nonfinite forecast error')
        sse += error.square().sum().item()
        sae += error.abs().sum().item()
        count += error.numel()
    for k, value in model.state_dict().items():
        if not torch.equal(value, before[k]):
            raise RuntimeError('Model changed during evaluation')
    return {'mse': sse / count, 'mae': sae / count, 'origins': len(origins), 'elements': count,
            'first_origin': int(origins[0]), 'last_origin': int(origins[-1]),
            'target_end_exclusive': int(origins[-1]) + model.pred_len}


def test_selected(dataset, args):
    folder = args.output_dir / dataset
    frozen_path = folder / 'frozen.json'
    if not frozen_path.exists():
        raise RuntimeError(f'Run search then train before test: {folder}')
    frozen = read_json(frozen_path)
    require_files(folder, frozen['artifacts'])
    identity = read_json(folder / 'dataset.json')
    selected = read_json(folder / 'selected.json')
    scaler = read_json(folder / 'scaler.json')
    # This is the first stage that loads numeric test values.
    data = test_data(identity, scaler)
    result_path = folder / 'test_metrics.json'
    results = []
    for horizon in frozen['horizons']:
        config = read_json(folder / f'h{horizon}_config.json')
        model = Model(SimpleNamespace(**config))
        model.load_state_dict(torch.load(folder / f'h{horizon}.pt', map_location='cpu', weights_only=True))
        tick = time.perf_counter()
        measured = evaluate(model, data, identity['val_end'], identity['test_end'], args.batch_size)
        row = selected['winners'][str(horizon)]
        diagnostic = next(r for r in frozen['checks'] if r['horizon'] == horizon)
        result = {key: row[key] for key in ['horizon', 'period', 'regularization', 'revin', 'tau_cycles']}
        result.update(cycles=model.order, parameters=model.order + 1, lookback=model.seq_len,
                      validation_mse=diagnostic['validation_mse'],
                      selection_cycles=row['cycles'], selection_lookback=row['lookback'],
                      selection_validation_mse=row['validation_mse'])
        result = {'dataset': dataset, **result, 'test_mse': measured['mse'], 'test_mae': measured['mae'],
                  'test_origins': measured['origins'], 'test_elements': measured['elements'],
                  'shared_selection_score': selected['shared_selection_score'],
                  'validation_normalizer': selected['validation_normalizers'][str(horizon)],
                  'test_seconds': time.perf_counter() - tick}
        results.append(result)
        print(f'Test {dataset} L={horizon}: MSE={measured["mse"]:.9f}, MAE={measured["mae"]:.9f}', flush=True)
    write_csv(folder / 'test_metrics.csv', results)
    save_json(result_path, {'test_candidate_search': False, 'model_updated_on_test': False,
                           'selection_split': 'validation', 'fit_split': 'train', 'rows': results})
    return results

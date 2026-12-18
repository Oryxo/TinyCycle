"""Run TinyCycle-plug search, training and test evaluation on PEMS."""
import argparse
import math
from pathlib import Path

import torch

from .data.loading import DATASETS, load_data
from .engine.search import search_dataset
from .engine.evaluate import test_model
from .io import summarize
from .models import Model
from .settings import SEED


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root_path', type=Path, required=True, help='Directory containing the four original PEMS .npz files')
    parser.add_argument('--output', type=Path, required=True, help='New output directory for this run')
    args = parser.parse_args(argv)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error('A CUDA GPU supporting BF16 is required')
    for name in DATASETS:
        if not (args.root_path / f'{name}.npz').is_file():
            parser.error(f'Missing dataset: {args.root_path / (name + ".npz")}')
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    print(f'{torch.cuda.get_device_name(0)} | torch={torch.__version__} | seed={SEED}', flush=True)
    fitted = {}
    for name in DATASETS:
        data, a, b = load_data(name, args.root_path)
        fitted[name] = search_dataset(name, data, a, b, args.output / name)
        del data
    rows = []
    for name, selected in fitted.items():
        data, _, b = load_data(name, args.root_path, test=True)
        groups = {}
        for h, record in selected.items():
            checkpoint = args.output / name / record['trial'] / record['checkpoint']
            groups.setdefault(checkpoint, []).append(h)
        for checkpoint, horizons in groups.items():
            record = selected[horizons[0]]
            config = record['config']
            model = Model(config).to(data.device)
            model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
            calibration = {h: selected[h]['validation'][h] for h in horizons}
            metrics = test_model(model, data, b+96, horizons, calibration)
            parameters = sum(p.numel() for p in model.parameters())
            for h in horizons:
                score = metrics[h]
                if not all(math.isfinite(score[k]) for k in ('mse', 'mae')):
                    raise RuntimeError(f'Nonfinite test metrics for {name}, H={h}')
                row = dict(dataset=name, horizon=h, **config, steps=record['steps'], parameters=parameters,
                           tau=calibration[h]['tau'], gain=calibration[h]['gain'],
                           validation_mse=calibration[h]['mse'], **score)
                rows.append(row)
                print(f'TEST {name} H={h} {score}', flush=True)
        del data
    summarize(rows, args.output)


if __name__ == '__main__':
    main()

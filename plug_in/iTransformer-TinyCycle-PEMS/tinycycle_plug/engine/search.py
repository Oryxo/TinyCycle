"""Generate candidates, promote trials and select validation checkpoints."""
from statistics import mean

import torch

from ..models import Model
from ..settings import DECAYS, DEPTHS, HORIZONS, LOOKBACK, PERIODS, RATES, STAGES, WIDTHS
from ..io import write_json
from .evaluate import calibrate
from .train import fit


def trial_configs():
    for k, period in enumerate(PERIODS):
        for i, width in enumerate(WIDTHS):
            for j, depth in enumerate(DEPTHS):
                if period < 24:
                    if (k + i + j) % 2:
                        continue
                    rate = RATES[(k + i + 2*j) % len(RATES)]
                    decay = DECAYS[(k + i + j//2) % len(DECAYS)]
                else:
                    index = k - 4
                    rate = RATES[(i + j + index) % len(RATES)]
                    decay = DECAYS[(i + j + index//2) % len(DECAYS)]
                yield dict(lookback=LOOKBACK, period=period, width=width, depth=depth,
                           lr=rate, weight_decay=decay)


def rank(records, horizon=None):
    def score(record):
        validation = record['validation']
        if horizon is not None:
            return validation[horizon]['mse']
        return mean(value['mse'] for value in validation.values())

    return sorted(records, key=score)


def promote(records, keep_each_period=False):
    selected = {record['trial']: record for record in rank(records)[:2]}
    for h in HORIZONS:
        selected.update((record['trial'], record) for record in rank(records, h)[:2])
    if keep_each_period:
        for period in PERIODS:
            pool = [record for record in records if record['config']['period'] == period]
            selected.update((record['trial'], record) for record in rank(pool)[:1])
    return list(selected.values())


def search_dataset(name, data, train_end, val_end, folder):
    folder.mkdir()
    trials = [dict(config=config, trial=f'trial{index:03d}')
              for index, config in enumerate(trial_configs(), 1)]
    for stage, (steps, _, _) in enumerate(STAGES):
        records = []
        for trial in trials:
            trial_folder = folder / trial['trial']
            trial_folder.mkdir(exist_ok=True)
            try:
                record = fit(trial['config'], data, train_end, val_end, trial_folder, stage,
                             previous=trial if stage else None)
            except FloatingPointError as error:
                write_json(trial_folder / f'step{steps}.json',
                           dict(config=trial['config'], steps=steps, error=str(error)))
                print(f'SKIP {name} {trial["trial"]} step={steps}: {error}', flush=True)
                continue
            record['trial'] = trial['trial']
            write_json(trial_folder / f'step{steps}.json', record)
            records.append(record)
            print(f'VAL {name} {trial["trial"]} step={steps} {record["validation"]}', flush=True)
        if stage < len(STAGES) - 1:
            if not records:
                raise RuntimeError(f'{name}: no finite validation candidates at step {steps}')
            trials = promote(records, keep_each_period=(stage == 0))
            print(f'PROMOTE {name} step={steps}: {len(trials)}/{len(records)}', flush=True)

    # Compare the two final budgets on the same validation origins.
    finalists = records
    for trial in trials:
        model = Model(trial['config']).to(data.device)
        checkpoint = folder / trial['trial'] / trial['checkpoint']
        model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
        validation_origins = STAGES[-1][2]
        try:
            validation = calibrate(model, data, train_end+96, val_end, validation_origins)
        except FloatingPointError as error:
            print(f'SKIP {name} {trial["trial"]} final validation: {error}', flush=True)
            continue
        finalists.append(dict(trial, validation=validation, validation_origins=validation_origins))
    if not finalists:
        raise RuntimeError(f'{name}: no finite finalists on the final validation origins')

    write_json(folder / 'final_validation.json', finalists)
    selected = {h: rank(finalists, h)[0] for h in HORIZONS}
    write_json(folder / 'selected.json', selected)
    return selected

"""Result and checkpoint metadata output."""
import csv
import json
from statistics import mean

from .data.loading import DATASETS


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def summarize(rows, output):
    order = {name: index for index, name in enumerate(DATASETS)}
    rows.sort(key=lambda row: (order[row['dataset']], row['horizon']))
    with (output/'per_task.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = ['| Dataset | Test MSE | Test MAE |', '|---|---:|---:|']
    for name in (*DATASETS, 'Average'):
        subset = rows if name == 'Average' else [row for row in rows if row['dataset'] == name]
        values = [mean(row[key] for row in subset) for key in ('mse', 'mae')]
        lines.append('| ' + ' | '.join((name, *(f'{v:.4f}' for v in values))) + ' |')
    summary = '\n'.join(lines) + '\n'
    (output/'comparison.md').write_text(summary)
    print(summary, flush=True)

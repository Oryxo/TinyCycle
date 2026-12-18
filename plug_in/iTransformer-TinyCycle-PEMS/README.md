# TinyCycle-plug on PEMS

TinyCycle-plug uses an iTransformer backbone as a shared same-phase transition.
This directory retains the phase model, its iTransformer dependencies, PEMS
loading, validation search, training and rolling evaluation. The backbone is
adapted from the official iTransformer implementation; see `LICENSE` for the
upstream license.

## Run

Use Python 3.11 or later and a CUDA GPU with BF16 support. Install a CUDA-enabled
PyTorch build suitable for your machine, then install the dependencies:

```bash
python -m pip install -r requirements.txt
```

Place `PEMS03.npz`, `PEMS04.npz`, `PEMS07.npz` and `PEMS08.npz` in one directory.
From this plugin directory, run:

```bash
python -u run.py --root_path /path/to/pems --output tinycycle_results
```

`python -m tinycycle_plug ...` and the former
`python run.py tinycycle-phase ...` command are also supported.
The output directory must be new.

The loader uses the flow channel and chronological 60%/20%/20% splits, with
training-only scaling. Each dataset searches 96 candidates over periods, widths,
depths, learning rates and weight decays. Validation data calibrates the boundary
correction and selects checkpoints through 192, 640 and 1,600 training steps.
All four datasets are selected before test evaluation begins. Outputs include
selected configurations, validation scores, checkpoints, `per_task.csv` and
`comparison.md`.

## Core files

All implementation modules live in the `tinycycle_plug` package and use
relative imports.

| File | Purpose |
|---|---|
| [models/phase.py](tinycycle_plug/models/phase.py) | Phase recurrence and boundary correction |
| [models/backbone.py](tinycycle_plug/models/backbone.py) | iTransformer backbone |
| [models/layers](tinycycle_plug/models/layers) | Embedding, attention and encoder layers |
| [data/loading.py](tinycycle_plug/data/loading.py) | PEMS loading, splits, scaling and windows |
| [engine/train.py](tinycycle_plug/engine/train.py) | Optimization and checkpoint saving |
| [engine/evaluate.py](tinycycle_plug/engine/evaluate.py) | Boundary calibration and rolling metrics |
| [engine/search.py](tinycycle_plug/engine/search.py) | Candidates, promotion and selection |
| [settings.py](tinycycle_plug/settings.py) | Grid, horizons, budgets and seed |
| [__main__.py](tinycycle_plug/__main__.py) | Full search/train/test orchestration |

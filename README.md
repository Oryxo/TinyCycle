# TinyCycle: Time-Series Forecasting in 30 Parameters with Closed-Form Fitting

Official implementation of the paper by Xiang Ao, Fanda Fan, Qian Chen,
Yahui Wei, Boyan Yang, Chunjie Luo, Jianfeng Zhan.

![Comparison of TinyCycle and lightweight models](assets/Figure1.png)
*Comparison of TinyCycle and lightweight forecasting models.*

TinyCycle is a compact model for multivariate long-term time-series
forecasting. It models the recurring cross-cycle Structure of a series
directly instead of fitting a complex temporal mapping: shared same-phase
cycle weights and a boundary correction are obtained in closed form on
training data, hyperparameters are selected on validation data, and
forecasts are generated recursively. The main implementation runs on CPU
with no more than 31 fitted parameters.

## Method in brief

![Cycle-by-cycle forecasting with TinyCycle](assets/tinycycle_method.png)
*Cycle-by-cycle forecasting: the linear step combines matching positions in the
Q most recent blocks of length P to predict one cycle; the predicted block is
appended to the rolling window and the same coefficients predict the next cycle.*

- **Phase recurrence.** For each candidate period, samples that share a
  phase position within the cycle are pooled across training history. A
  shared weight per phase position is fitted in closed form, so one pass
  of regularized least squares recovers the cross-cycle Structure.
- **Boundary correction.** A separate closed-form correction models the
  residual Dynamics near the forecast origin, where the recurring
  assumption is weakest.
- **Hyperparameter selection.** Candidates (period, regularization,
  centering, decay, cycle count) are scored on validation MSE. Scores are
  normalized within each horizon and averaged, yielding one shared
  configuration per dataset.
- **Recursive forecasting.** The fitted model extends the historical
  blocks recursively over horizons 96, 192, 336 and 720 with MSE and MAE
  as metrics.

Across eight standard benchmarks, this procedure recovers most of the
forecasting performance of mainstream deep forecasting models while
fitting in fractions of a second per dataset on a CPU (the paper reports
0.046–0.202 s per dataset at horizon 720 on a four-core CPU, with the full
validation search taking 5.16–9.64 s per dataset on two threads).

![Comparison between direct sequence forecasting and cycle-based modeling](assets/tinycycle_plugin_comparison.png)
*Comparison between direct sequence forecasting (a) and cycle-based modeling
with TinyCycle (b): TinyCycle partitions the history into cycle blocks, learns
a shared cycle transition mapping, and recursively generates future cycles.*

![Average MSE and MAE of 15 models](assets/all_models_performance.png)
*Average MSE and MAE of 15 models; bars show the means across all 32 tasks
(four horizons × eight datasets), lower is better.*

## Layout

```text
TinyCycle/
├── run.py                       # CLI entry point
├── tinycycle/
│   ├── __main__.py              # python -m tinycycle
│   ├── cli.py                   # Search -> train -> test orchestration
│   ├── config.py                # Arguments, search grid, final configuration
│   ├── io.py                    # JSON/CSV output helpers
│   ├── data/
│   │   ├── __init__.py          # Dataset names and default paths
│   │   └── loading.py           # CSV loading, splits and training-only scaling
│   ├── models/
│   │   └── tinycycle.py         # Cycle recurrence and boundary prediction
│   ├── engine/
│   │   ├── train.py             # Weight fitting and final checkpoints
│   │   └── evaluate.py          # Rolling metrics and checkpoint evaluation
│   └── search/
│       ├── runner.py            # Candidate fitting and validation search
│       ├── selection.py         # Shared configuration selection
│       ├── statistics.py        # Kernel and all-order scoring statistics
│       └── boundary.py          # Boundary gain fitting and scoring
├── requirements.txt
├── assets/                      # Figures used in this README
└── plug_in/
    ├── iTransformer-TinyCycle-PEMS/tinycycle_plug/
    │   ├── data/                # PEMS loading, scaling and windows
    │   ├── models/              # Phase recurrence and iTransformer layers
    │   ├── engine/              # Training, evaluation and staged search
    │   ├── settings.py          # Search grid and training budgets
    │   ├── io.py                # Metadata and result tables
    │   └── __main__.py          # Plugin CLI
    └── pems_tinycycle_pca/tinycycle_pca/
        ├── data/                # PEMS loading, scalers and batching
        ├── model.py             # Forecasting configuration and prediction
        ├── engine/              # Fitting, evaluation and run orchestration
        ├── settings.py          # Fixed hyperparameters
        └── __main__.py          # Plugin CLI
```

## Installation and data

Use Python 3.11 or later:

```bash
python -m pip install -r requirements.txt
```

Supply your own CSV files, with a `date` column and numeric feature columns:

```text
dataset/
├── ETT-small/{ETTh1,ETTh2,ETTm1,ETTm2}.csv
├── weather/weather.csv
├── electricity/electricity.csv
├── traffic/traffic.csv
└── exchange_rate/exchange_rate.csv
```

All numeric channels are modeled. ETT uses 12/4/4 months for train/validation/test;
other datasets use chronological 70%/10%/20% splits. Scaling is fitted on training
data only. Rows are kept in their original order, including repeated timestamps.

The two plugins use the PEMS03/PEMS04/PEMS07/PEMS08 traffic-flow datasets; see
their READMEs for the expected layout.

## Run

Run from this directory. `python -m tinycycle` accepts the same options as
`python run.py`:

```bash
# Inspect the search grid without loading data.
python run.py --dry-run

# Search, fit the selected models, then evaluate.
python -u run.py --data-root dataset --output-dir results/tinycycle

# Resume an interrupted search with the same data, code and settings.
python -u run.py --data-root dataset --output-dir results/tinycycle --resume
```

Use `--datasets ETTh1` to run one dataset. The default grid contains 15,040
candidates per dataset and horizon, with horizons 96, 192, 336 and 720. Selection
normalizes validation MSE within each horizon, then averages equally to choose
one shared configuration per dataset. Final fitting keeps the selected period,
regularization, centering and decay, and sets the cycle count to `floor(720 / period)`.
`--cycles` controls search candidates only; it does not override this final rule.

Stages can also run separately, using the same dataset list and output directory:

```bash
python run.py --stage search --data-root dataset --output-dir results/tinycycle
python run.py --stage train --output-dir results/tinycycle
python run.py --stage test --output-dir results/tinycycle
```

The training and evaluation stages use the data location and settings saved by
search. Every requested model is fitted before any test evaluation. Results
include `summary.csv`, `summary.json`, per-dataset selected configurations,
scalers, checkpoints and metrics. Each test invocation evaluates the saved
checkpoints and rewrites the metrics.

Resume checks saved settings, scaler statistics and required file presence.
Keep data and code unchanged within an output directory; use a new output
directory when either changes. Outputs from the former checksum-based pipeline
should also use a new output directory.

For a custom CSV, pass one dataset name, `--data-path` relative to `--data-root`,
and explicit `--train-end`, `--val-end`, `--test-end` row boundaries. See
`python run.py --help` for all options.

## Plugins

The paper additionally shows that the same phase-recurrence idea transfers to
other architectures. Each plugin has its own dependencies and entry point:

- [TinyCycle-plug](plug_in/iTransformer-TinyCycle-PEMS/README.md): phase recurrence
  with an iTransformer backbone, evaluated on the PEMS traffic-flow datasets;
  training requires a CUDA GPU with BF16 support.
- [TinyCycle-PCA](plug_in/pems_tinycycle_pca/README.md): shared TinyCycle forecasting
  with a learned PCA channel subspace; runs on CPU.

## Python API

Use explicit package imports from the repository root:

```python
from tinycycle.models import Model
from tinycycle.data.loading import describe_dataset, development_data, test_data
from tinycycle.engine.train import fit_model, freeze_selected
from tinycycle.engine.evaluate import evaluate, test_selected
from tinycycle.search.runner import search_dataset
```

`engine.train` combines the fitting routines and final checkpoint stage;
`engine.evaluate` combines rolling metrics and checkpoint evaluation. Kernel
scoring and statistics shared across cycle counts live together in
`search.statistics`. The model package contains prediction code only.

## Citation

If you use TinyCycle or this codebase, please cite:

```bibtex
@article{ao2026tinycycle,
  title  = {TinyCycle: Time-Series Forecasting in 30 Parameters with Closed-Form Fitting},
  author = {Ao, Xiang and Fan, Fanda and Chen, Qian and Wei, Yahui and Yang, Boyan and Luo, Chunjie and Zhan, Jianfeng},
  journal= {Preprint},
  year   = {2026}
}
```

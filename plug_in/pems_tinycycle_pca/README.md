# TinyCycle-PCA on PEMS

TinyCycle-PCA combines shared TinyCycle weights with a learned PCA channel
subspace. Normalization, base weights, boundary gains, PCA loadings and subspace
weights are fitted on training data.

## Run

Use Python 3.11 or later. From this plugin directory:

```bash
python -m pip install -r requirements.txt
python -m tinycycle_pca --data-dir /path/to/pems --output-dir runs/fixed
```

The data directory must contain `PEMS03.npz`, `PEMS04.npz`, `PEMS07.npz` and
`PEMS08.npz`. Add `--datasets PEMS08` to run one dataset. Outputs include
`summary.csv`, `per_task.csv`, and per-dataset weights and settings.

## Model and data

The loader uses the flow channel with chronological 60%/20%/20% splits and
training-only scaling. The fixed configuration uses lookback 720, period 1,
PCA rank 4, and horizons 12, 24, 48 and 96. Boundary gains use 512 training
forecast origins. Rolling evaluation starts 96 steps into the test split;
MSE and MAE are reported on the standardized flow scale.

Base-weight regularization is 0.003 for PEMS07 and zero otherwise. Subspace
shrinkage toward the base weights is 0.001 for PEMS04 and zero otherwise.
The lag-i channel mapping is `A_i = w_i I + (v_i - w_i) U Uᵀ`.

| File | Purpose |
|---|---|
| [settings.py](tinycycle_pca/settings.py) | Hyperparameters and dataset shapes |
| [data/loading.py](tinycycle_pca/data/loading.py) | PEMS loading, scalers and batching |
| [model.py](tinycycle_pca/model.py) | Forecasting configuration and prediction |
| [engine/train.py](tinycycle_pca/engine/train.py) | Cycle weights, PCA and boundary fitting |
| [engine/evaluate.py](tinycycle_pca/engine/evaluate.py) | Rolling forecast metrics |
| [engine/runner.py](tinycycle_pca/engine/runner.py) | Dataset runs and output tables |
| [__main__.py](tinycycle_pca/__main__.py) | Command-line entry point |

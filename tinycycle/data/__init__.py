"""Dataset catalog; loaders live in :mod:`tinycycle.data.loading`."""

DATASETS = ['ETTh1', 'ETTh2', 'ETTm1', 'ETTm2', 'Weather', 'Electricity', 'Traffic', 'Exchange']
PATHS = {**{d: f'ETT-small/{d}.csv' for d in DATASETS[:4]},
         'Weather': 'weather/weather.csv', 'Electricity': 'electricity/electricity.csv',
         'Traffic': 'traffic/traffic.csv', 'Exchange': 'exchange_rate/exchange_rate.csv'}

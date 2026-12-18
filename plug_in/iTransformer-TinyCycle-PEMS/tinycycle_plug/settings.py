"""PEMS horizons, candidate grid, training budgets and seed."""

HORIZONS = (12, 24, 48, 96)
TAUS = (3, 6, 12, 24, 48, 96, 144, 288)
STAGES = ((192, 1., 64), (640, .65, 160), (1600, .30, 320))
LOOKBACK = 720
PERIODS = (4, 8, 12, 18, 24, 48, 72, 144)
WIDTHS = (32, 64, 128, 256)
DEPTHS = (1, 2, 3, 4)
RATES = (.0001, .0003, .001, .003)
DECAYS = (.0001, .001)
SEED = 2023

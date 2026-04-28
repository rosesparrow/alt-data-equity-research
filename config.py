"""
config.py — Project configuration
Universe, parameters, and paths for the alt data equity research project.
"""

from pathlib import Path

# -----------------------------------------------------------
# PATHS
# -----------------------------------------------------------

PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
DB_PATH = DATA_DIR / "alt_data.db"

# Create directories
for d in [DATA_DIR, RAW_DIR, PROCESSED_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# -----------------------------------------------------------
# UNIVERSE
# -----------------------------------------------------------

UNIVERSE = {
    "AMZN":   {"name": "Amazon",           "segment": "E-commerce"},
    "WMT":    {"name": "Walmart",           "segment": "Defensive Retail"},
    "TGT":    {"name": "Target",            "segment": "Mid-market Retail"},
    "NKE":    {"name": "Nike",              "segment": "Brand / Apparel"},
    "LVMUY":  {"name": "LVMH",             "segment": "Luxury"},
    "ITX.MC": {"name": "Inditex",           "segment": "Fast Fashion"},
    "MELI":   {"name": "MercadoLibre",      "segment": "EM E-commerce"},
    "COST":   {"name": "Costco",            "segment": "Value Retail"},
    "ULTA":   {"name": "Ulta Beauty",       "segment": "Specialty Retail"},
    "BKNG":   {"name": "Booking Holdings",  "segment": "Travel / Discretionary"},
}

TICKERS = list(UNIVERSE.keys())

# Google Trends search terms per ticker
BRAND_SEARCH_TERMS = {
    "AMZN":   "Amazon",
    "WMT":    "Walmart",
    "TGT":    "Target store",
    "NKE":    "Nike",
    "LVMUY":  "Louis Vuitton",
    "ITX.MC": "Zara",
    "MELI":   "MercadoLibre",
    "COST":   "Costco",
    "ULTA":   "Ulta Beauty",
    "BKNG":   "Booking.com",
}

JOB_SEARCH_TERMS = {
    "AMZN":   ["Amazon hiring", "Amazon jobs"],
    "WMT":    ["Walmart hiring", "Walmart jobs"],
    "TGT":    ["Target hiring", "Target jobs"],
    "NKE":    ["Nike hiring", "Nike jobs"],
    "LVMUY":  ["LVMH hiring", "LVMH careers"],
    "ITX.MC": ["Zara hiring", "Inditex jobs"],
    "MELI":   ["MercadoLibre hiring", "MercadoLibre jobs"],
    "COST":   ["Costco hiring", "Costco jobs"],
    "ULTA":   ["Ulta hiring", "Ulta jobs"],
    "BKNG":   ["Booking.com hiring", "Booking.com jobs"],
}

# -----------------------------------------------------------
# DATE RANGE
# -----------------------------------------------------------

START_DATE = "2022-01-01"
END_DATE = "2026-03-16"

# -----------------------------------------------------------
# SIGNAL PARAMETERS
# -----------------------------------------------------------

# Forward return horizons (trading days)
RETURN_HORIZONS = [1, 5, 10, 20, 40]

# Quintile backtest
N_QUINTILES = 5

# Moving average windows
MA_SHORT = 20
MA_LONG = 50

# RSI period
RSI_PERIOD = 14

# Volatility window
VOL_WINDOW = 20

# Rolling z-score lookback
ZSCORE_WINDOW = 60

# -----------------------------------------------------------
# CONTRARIAN SIGNAL WEIGHTS
# -----------------------------------------------------------

CONTRARIAN_WEIGHTS = {
    "volatility":         0.25,
    "rsi":                0.25,
    "price_vs_ma_short":  0.20,
    "price_vs_ma_long":   0.20,
    "relative_strength":  0.10,
}

# -----------------------------------------------------------
# ML PARAMETERS
# -----------------------------------------------------------

TRAIN_FRAC = 0.60
VAL_FRAC = 0.20
TEST_FRAC = 0.20

RF_PARAMS = {
    "n_estimators": 100,
    "max_depth": 10,
    "min_samples_split": 50,
    "min_samples_leaf": 20,
    "random_state": 42,
    "n_jobs": -1,
}

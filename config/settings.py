"""
Central configuration: ticker universe, paths, and run parameters.
Edit UNIVERSE to match what you actually want to trade/research.
"""
from pathlib import Path

# --- paths ---
ROOT_DIR = Path(__file__).resolve().parent.parent
STORAGE_DIR = ROOT_DIR / "storage"
PRICE_DATA_DIR = STORAGE_DIR / "prices"
NEWS_DATA_DIR = STORAGE_DIR / "news"

for _dir in (PRICE_DATA_DIR, NEWS_DATA_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

# --- universe ---
# Start narrow and known. Expand once the pipeline is proven.
UNIVERSE = [
    "NVDA",
    "AMD",
    "AAPL",
    "CRWD",
    "MU",
]

# --- INDstocks order routing ---
# The broker API needs a numeric security_id, not the ticker symbol.
# Look these up once via GET /market/instruments (see
# https://api-docs.indstocks.com/instruments/) and fill in the map
# for whatever you actually plan to trade through the API.
# Format: "TICKER": {"security_id": "...", "exchange": "NSE", "scrip_code": "NSE_xxxx"}
SECURITY_ID_MAP: dict[str, dict[str, str]] = {
    # "RELIANCE": {"security_id": "2885", "exchange": "NSE", "scrip_code": "NSE_2885"},
}

# --- safety switch ---
# When True, api/main_live.py's /order endpoint logs what it WOULD do and
# returns without calling the broker. Flip to False only once you've
# tested the pipeline thoroughly and understand what you're doing.
DRY_RUN = True

# --- backtest defaults ---
INITIAL_CAPITAL = 100_000.0
COMMISSION_PCT = 0.0005     # 5 bps, adjust to your broker's real costs
SLIPPAGE_PCT = 0.0005

# --- walk-forward validation ---
TRAIN_WINDOW_DAYS = 252 * 2   # ~2 years
TEST_WINDOW_DAYS = 63         # ~1 quarter
STEP_DAYS = 63                 # roll forward one quarter at a time

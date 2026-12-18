"""
Pulls OHLCV data for the configured universe and stores it as parquet,
partitioned by ticker. Point-in-time correctness note: yfinance daily
bars are fine for EOD research; if you later go intraday or add
fundamentals, make sure you only ever use data that would have been
KNOWN as of each bar's timestamp (no lookahead).

Run directly:
    python -m data.fetch_prices
"""
import sys
from pathlib import Path

import pandas as pd
import yfinance as yf

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config.settings import UNIVERSE, PRICE_DATA_DIR
from data.validation import validate_price_data
from utils.logging_config import get_logger
from utils.retry import retry

logger = get_logger(__name__)


@retry(max_attempts=3, base_delay=2.0, exceptions=(Exception,))
def fetch_ticker(ticker: str, period: str = "5y", interval: str = "1d") -> pd.DataFrame:
    """Fetch OHLCV history for a single ticker. Retries transient failures."""
    df = yf.download(ticker, period=period, interval=interval, progress=False)
    if df.empty:
        raise ValueError(f"No data returned for {ticker} (empty response)")

    # yfinance can return MultiIndex columns for multi-ticker calls; flatten defensively
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.rename(columns=str.lower)
    df.index.name = "date"
    return df


def save_ticker(ticker: str, df: pd.DataFrame) -> Path:
    out_path = PRICE_DATA_DIR / f"{ticker}.parquet"
    tmp_path = out_path.with_suffix(".parquet.tmp")
    df.to_parquet(tmp_path)          # write to temp file first...
    tmp_path.replace(out_path)       # ...then atomic rename, so a crash
    return out_path                  # mid-write never leaves a corrupt file


def fetch_and_store_universe(universe: list[str] | None = None, strict: bool = False) -> dict[str, bool]:
    """
    Fetches and validates each ticker. Returns {ticker: success_bool}.
    strict=True raises on the first validation failure instead of just
    logging and skipping — use strict=True in an automated/scheduled
    pipeline where you'd rather halt than silently trade on bad data.
    """
    universe = universe or UNIVERSE
    results: dict[str, bool] = {}

    for ticker in universe:
        logger.info(f"Fetching {ticker}...")
        try:
            df = fetch_ticker(ticker)
        except Exception as e:
            logger.error(f"Fetch FAILED for {ticker} after retries: {e}")
            results[ticker] = False
            if strict:
                raise
            continue

        validation = validate_price_data(ticker, df)
        if not validation.is_valid:
            logger.error(f"Validation FAILED for {ticker}, NOT saving: {validation.errors}")
            results[ticker] = False
            if strict:
                raise ValueError(f"Validation failed for {ticker}: {validation.errors}")
            continue

        path = save_ticker(ticker, df)
        logger.info(f"Saved {len(df)} rows -> {path}")
        results[ticker] = True

    n_ok = sum(results.values())
    logger.info(f"Universe fetch complete: {n_ok}/{len(universe)} succeeded")
    return results


def load_ticker(ticker: str) -> pd.DataFrame:
    """Load previously stored data for a ticker."""
    path = PRICE_DATA_DIR / f"{ticker}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"No stored data for {ticker}, run fetch_and_store_universe first")
    return pd.read_parquet(path)


if __name__ == "__main__":
    fetch_and_store_universe()

"""
Data quality checks. Run these right after fetching, BEFORE the data
touches features or a backtest. Bad data (gaps, stale prices, zero
volume, duplicate timestamps) causes silently wrong results far more
often than bugs in the modeling code — this is the highest-leverage
place to catch problems.
"""
from dataclasses import dataclass, field

import pandas as pd

from utils.logging_config import get_logger

logger = get_logger(__name__)

REQUIRED_PRICE_COLUMNS = {"open", "high", "low", "close", "volume"}


@dataclass
class ValidationResult:
    ticker: str
    is_valid: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def validate_price_data(ticker: str, df: pd.DataFrame, max_gap_days: int = 5) -> ValidationResult:
    """
    Checks a price DataFrame for the failure modes that most commonly
    wreck a backtest silently:
      - missing required columns
      - duplicate index entries
      - non-monotonic dates
      - large unexplained gaps (could mean a delisting, split, or
        fetch error, not just a normal weekend/holiday)
      - non-positive or NaN prices
      - zero-volume days (illiquid / bad print)
      - suspicious single-day jumps (>50%) that may indicate an
        unadjusted stock split rather than a real move
    """
    result = ValidationResult(ticker=ticker, is_valid=True)

    if df.empty:
        result.is_valid = False
        result.errors.append("DataFrame is empty")
        return result

    missing_cols = REQUIRED_PRICE_COLUMNS - set(df.columns)
    if missing_cols:
        result.is_valid = False
        result.errors.append(f"Missing required columns: {missing_cols}")
        return result  # can't check further without the columns

    if df.index.duplicated().any():
        n_dupes = df.index.duplicated().sum()
        result.is_valid = False
        result.errors.append(f"{n_dupes} duplicate timestamps in index")

    if not df.index.is_monotonic_increasing:
        result.is_valid = False
        result.errors.append("Index is not sorted ascending by date")

    gaps = df.index.to_series().diff().dt.days
    large_gaps = gaps[gaps > max_gap_days]
    if not large_gaps.empty:
        result.warnings.append(
            f"{len(large_gaps)} gap(s) > {max_gap_days} days "
            f"(largest: {int(large_gaps.max())} days) — verify no missing data"
        )

    for col in ["open", "high", "low", "close"]:
        if (df[col] <= 0).any() or df[col].isna().any():
            result.is_valid = False
            result.errors.append(f"Non-positive or NaN values in '{col}'")

    zero_volume_days = (df["volume"] == 0).sum()
    if zero_volume_days > 0:
        result.warnings.append(f"{zero_volume_days} day(s) with zero volume")

    daily_change = df["close"].pct_change().abs()
    suspicious_jumps = daily_change[daily_change > 0.5]
    if not suspicious_jumps.empty:
        result.warnings.append(
            f"{len(suspicious_jumps)} single-day move(s) > 50% — "
            f"check for unadjusted splits (largest date: "
            f"{suspicious_jumps.idxmax().date()})"
        )

    if result.errors:
        logger.error(f"[{ticker}] validation FAILED: {result.errors}")
    elif result.warnings:
        logger.warning(f"[{ticker}] validation passed with warnings: {result.warnings}")
    else:
        logger.info(f"[{ticker}] validation passed cleanly ({len(df)} rows)")

    return result


def validate_universe(price_data: dict[str, pd.DataFrame]) -> dict[str, ValidationResult]:
    """Runs validate_price_data across a {ticker: df} dict, e.g. after a bulk fetch."""
    return {ticker: validate_price_data(ticker, df) for ticker, df in price_data.items()}

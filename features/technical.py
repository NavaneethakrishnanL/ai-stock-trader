"""
Momentum / technical indicator features, computed strictly from
past data (no lookahead) so they're safe to use directly in a
walk-forward backtest.
"""
import pandas as pd
import numpy as np


def add_momentum_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Expects a DataFrame with a 'close' column, indexed by date, ascending.
    Returns a copy with added feature columns.
    """
    out = df.copy()

    # simple returns
    out["ret_1d"] = out["close"].pct_change(1)
    out["ret_5d"] = out["close"].pct_change(5)
    out["ret_21d"] = out["close"].pct_change(21)   # ~1 month
    out["ret_63d"] = out["close"].pct_change(63)   # ~1 quarter

    # moving averages
    out["sma_20"] = out["close"].rolling(20).mean()
    out["sma_50"] = out["close"].rolling(50).mean()
    out["sma_200"] = out["close"].rolling(200).mean()
    out["sma_20_50_cross"] = (out["sma_20"] > out["sma_50"]).astype(int)

    # RSI (14-day)
    delta = out["close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    out["rsi_14"] = 100 - (100 / (1 + rs))

    # volatility
    out["vol_21d"] = out["ret_1d"].rolling(21).std()

    # relative strength placeholder vs a benchmark — fill in once you
    # add sector/index data (e.g. divide ret_21d by benchmark ret_21d)
    # out["rel_strength_21d"] = out["ret_21d"] / benchmark_ret_21d

    return out


def add_target_labels(df: pd.DataFrame, horizon: int = 5) -> pd.DataFrame:
    """
    Adds a forward-looking label for supervised learning: the return
    over the next `horizon` bars. This is the ONLY place future data
    is allowed to appear — never feed target-derived columns back into
    a feature used at prediction time.
    """
    out = df.copy()
    out["fwd_ret"] = out["close"].shift(-horizon) / out["close"] - 1
    out["target_up"] = (out["fwd_ret"] > 0).astype(int)
    return out

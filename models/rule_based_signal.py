"""
Deliberately simple, non-ML baseline signal. Build and backtest THIS
first — it's your sanity-check baseline before any XGBoost/ML model.
If the ML model can't beat this after costs, the ML model isn't
adding value yet.
"""
import pandas as pd


def momentum_signal(df: pd.DataFrame) -> pd.Series:
    """
    Long when: price above its 50-day SMA, 21-day return positive,
    and RSI isn't overbought (>75) or oversold (<25) in a way that
    suggests imminent mean reversion.

    Requires df to already have momentum features (see
    features/technical.py::add_momentum_features).

    Returns a Series of {1: long, 0: flat} positions, indexed like df.
    """
    long_condition = (
        (df["close"] > df["sma_50"])
        & (df["ret_21d"] > 0)
        & (df["rsi_14"] < 75)
        & (df["rsi_14"] > 25)
    )
    return long_condition.astype(int)

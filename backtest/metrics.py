"""
Extra performance/diagnostic metrics beyond what vectorbt's
pf.stats() gives by default — useful for sanity-checking that a
backtest result isn't too good to be true.
"""
import numpy as np
import pandas as pd


def sharpe_ratio(returns: pd.Series, risk_free_rate: float = 0.0, periods_per_year: int = 252) -> float:
    excess = returns - risk_free_rate / periods_per_year
    if excess.std() == 0:
        return 0.0
    return np.sqrt(periods_per_year) * excess.mean() / excess.std()


def max_drawdown(equity_curve: pd.Series) -> float:
    running_max = equity_curve.cummax()
    drawdown = (equity_curve - running_max) / running_max
    return drawdown.min()


def turnover(entries: pd.Series, exits: pd.Series) -> int:
    """Rough trade count — sanity check against unrealistic overtrading."""
    return int(entries.sum() + exits.sum())


def sanity_check_flags(stats: dict) -> list[str]:
    """
    Returns a list of warning strings if backtest stats look
    suspiciously good — a common sign of lookahead bias or leakage.
    """
    flags = []
    if stats.get("sharpe", 0) and stats["sharpe"] > 3:
        flags.append("Sharpe > 3 is very rare for a real strategy — check for leakage.")
    if stats.get("win_rate", 0) and stats["win_rate"] > 80:
        flags.append("Win rate > 80% is unusual — verify entries/exits use only past data.")
    if stats.get("num_trades", 0) and stats["num_trades"] < 20:
        flags.append("Very few trades — results may not be statistically meaningful.")
    return flags

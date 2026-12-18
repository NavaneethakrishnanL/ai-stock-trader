"""
Statistical robustness checks for backtest results. A single
backtest.stats() output is a point estimate with no sense of how
much of it is noise — these functions attach uncertainty and
overfitting checks to that number so you know how much to trust it.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from utils.logging_config import get_logger

logger = get_logger(__name__)


def bootstrap_sharpe_ci(
    returns: pd.Series,
    n_bootstrap: int = 1000,
    confidence: float = 0.90,
    periods_per_year: int = 252,
) -> tuple[float, float, float]:
    """
    Resamples daily returns with replacement to build a confidence
    interval around the Sharpe ratio, instead of trusting the single
    point estimate. Returns (point_estimate, lower_bound, upper_bound).

    A wide interval (e.g. [-0.5, 2.5]) means the Sharpe you measured
    is mostly noise — don't trust it, get more data or simplify.
    """
    returns = returns.dropna()
    if len(returns) < 30:
        logger.warning("Fewer than 30 return observations — bootstrap CI will be unreliable")

    def _sharpe(r: np.ndarray) -> float:
        std = r.std()
        return np.sqrt(periods_per_year) * r.mean() / std if std > 0 else 0.0

    point_estimate = _sharpe(returns.values)

    rng = np.random.default_rng(42)
    n = len(returns)
    samples = np.array([
        _sharpe(rng.choice(returns.values, size=n, replace=True))
        for _ in range(n_bootstrap)
    ])

    alpha = (1 - confidence) / 2
    lower, upper = np.quantile(samples, [alpha, 1 - alpha])
    return point_estimate, lower, upper


def probabilistic_sharpe_ratio(
    observed_sharpe: float,
    n_observations: int,
    benchmark_sharpe: float = 0.0,
    skew: float = 0.0,
    kurtosis: float = 3.0,
) -> float:
    """
    Probability that the TRUE Sharpe ratio exceeds benchmark_sharpe,
    given the observed Sharpe and sample size (Bailey & Lopez de
    Prado's PSR). Accounts for the fact that a Sharpe measured on
    fewer observations is less trustworthy than the same number
    measured on more data.

    Returns a probability in [0, 1]. Above ~0.95 is generally treated
    as meaningfully better than the benchmark; below ~0.6 means you
    can't statistically distinguish the strategy from the benchmark.
    """
    if n_observations < 2:
        return 0.5

    from scipy.stats import norm

    numerator = (observed_sharpe - benchmark_sharpe) * np.sqrt(n_observations - 1)
    denominator = np.sqrt(
        1 - skew * observed_sharpe + ((kurtosis - 1) / 4) * observed_sharpe ** 2
    )
    if denominator <= 0:
        return 0.5
    return float(norm.cdf(numerator / denominator))


@dataclass
class OverfitCheck:
    train_sharpe: float
    test_sharpe: float
    degradation_pct: float
    likely_overfit: bool


def check_train_test_gap(train_sharpe: float, test_sharpe: float, max_degradation_pct: float = 50.0) -> OverfitCheck:
    """
    Compares in-sample (train) vs out-of-sample (test) Sharpe. A large
    drop from train to test is the single most common sign of
    overfitting — the model memorized training-period noise instead
    of learning a real, persistent pattern.

    max_degradation_pct: how much drop is tolerable before flagging.
    50% means "test Sharpe less than half of train Sharpe" triggers
    a warning — a reasonable, not strict, default.
    """
    if train_sharpe <= 0:
        degradation = 100.0 if test_sharpe <= 0 else 0.0
    else:
        degradation = max(0.0, (train_sharpe - test_sharpe) / abs(train_sharpe) * 100)

    likely_overfit = degradation > max_degradation_pct or (train_sharpe > 0 and test_sharpe <= 0)

    result = OverfitCheck(
        train_sharpe=train_sharpe,
        test_sharpe=test_sharpe,
        degradation_pct=degradation,
        likely_overfit=likely_overfit,
    )
    if likely_overfit:
        logger.warning(
            f"Possible overfit: train Sharpe {train_sharpe:.2f} -> "
            f"test Sharpe {test_sharpe:.2f} ({degradation:.0f}% degradation)"
        )
    return result


def summarize_walk_forward_results(fold_results: list[dict]) -> pd.DataFrame:
    """
    Takes a list of per-fold dicts (each with at least 'train_sharpe'
    and 'test_sharpe', as produced by iterating backtest.engine's
    walk_forward_splits) and returns a summary table plus an overall
    overfit flag based on the AVERAGE gap across folds — more robust
    than judging overfitting from a single train/test split.
    """
    df = pd.DataFrame(fold_results)
    if df.empty:
        return df

    checks = df.apply(
        lambda row: check_train_test_gap(row["train_sharpe"], row["test_sharpe"]),
        axis=1,
    )
    df["degradation_pct"] = checks.apply(lambda c: c.degradation_pct)
    df["likely_overfit"] = checks.apply(lambda c: c.likely_overfit)

    avg_degradation = df["degradation_pct"].mean()
    logger.info(
        f"Walk-forward summary: {len(df)} folds, "
        f"avg train Sharpe {df['train_sharpe'].mean():.2f}, "
        f"avg test Sharpe {df['test_sharpe'].mean():.2f}, "
        f"avg degradation {avg_degradation:.0f}%"
    )
    return df

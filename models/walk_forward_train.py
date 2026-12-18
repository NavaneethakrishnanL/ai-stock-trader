"""
Runs the XGBoost baseline through proper walk-forward validation
instead of a single train/test split, and flags overfitting per fold
using backtest/robustness.py. This is the piece that was previously
missing — walk_forward_splits existed in backtest/engine.py but
nothing actually called it.

Run directly:
    python -m models.walk_forward_train
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config.settings import UNIVERSE
from data.fetch_prices import load_ticker
from features.technical import add_momentum_features, add_target_labels
from models.baseline_xgboost import FEATURE_COLUMNS, train_baseline
from backtest.engine import walk_forward_splits
from backtest.robustness import summarize_walk_forward_results
from utils.logging_config import get_logger

logger = get_logger(__name__)


def _sharpe(returns: pd.Series, periods_per_year: int = 252) -> float:
    returns = returns.dropna()
    if len(returns) == 0 or returns.std() == 0:
        return 0.0
    return float(np.sqrt(periods_per_year) * returns.mean() / returns.std())


def _strategy_returns(df: pd.DataFrame, predictions: np.ndarray) -> pd.Series:
    """Approximates strategy returns: long when predicted up, flat otherwise."""
    aligned = df.loc[df[FEATURE_COLUMNS].dropna().index]
    fwd_ret = aligned["fwd_ret"]
    return fwd_ret * predictions


def run_walk_forward_for_ticker(ticker: str) -> pd.DataFrame:
    """
    Trains and evaluates the XGBoost baseline across rolling
    train/test windows for one ticker, returning per-fold Sharpe
    ratios (train vs test) so overfitting can be assessed fold by
    fold rather than trusting one lucky split.
    """
    df = load_ticker(ticker)
    df = add_momentum_features(df)
    df = add_target_labels(df)

    fold_results = []
    for i, (train_df, test_df) in enumerate(walk_forward_splits(df)):
        train_clean = train_df.dropna(subset=FEATURE_COLUMNS + ["target_up"])
        test_clean = test_df.dropna(subset=FEATURE_COLUMNS + ["target_up"])

        if len(train_clean) < 50 or len(test_clean) < 10:
            logger.warning(f"[{ticker}] fold {i}: not enough clean rows, skipping")
            continue

        model = train_baseline(train_clean)

        train_preds = model.predict(train_clean[FEATURE_COLUMNS])
        test_preds = model.predict(test_clean[FEATURE_COLUMNS])

        train_sharpe = _sharpe(_strategy_returns(train_clean, train_preds))
        test_sharpe = _sharpe(_strategy_returns(test_clean, test_preds))

        fold_results.append({
            "ticker": ticker,
            "fold": i,
            "train_start": train_df.index.min(),
            "train_end": train_df.index.max(),
            "test_start": test_df.index.min(),
            "test_end": test_df.index.max(),
            "train_sharpe": train_sharpe,
            "test_sharpe": test_sharpe,
        })

    return pd.DataFrame(fold_results)


def run_walk_forward_universe(universe: list[str] | None = None) -> pd.DataFrame:
    universe = universe or UNIVERSE
    all_folds = []
    for ticker in universe:
        logger.info(f"Running walk-forward validation for {ticker}...")
        try:
            folds = run_walk_forward_for_ticker(ticker)
            all_folds.append(folds)
        except Exception as e:
            logger.error(f"Walk-forward FAILED for {ticker}: {e}")

    if not all_folds:
        return pd.DataFrame()

    combined = pd.concat(all_folds, ignore_index=True)
    summary = summarize_walk_forward_results(combined.to_dict("records"))
    return summary


if __name__ == "__main__":
    results = run_walk_forward_universe()
    if results.empty:
        print("No folds produced — check that price data is fetched and long enough "
              "(need TRAIN_WINDOW_DAYS + TEST_WINDOW_DAYS of history per ticker).")
    else:
        print(results.to_string(index=False))
        if "likely_overfit" in results:
            n_flagged = int(results["likely_overfit"].sum())
            print(f"\nOverall: {n_flagged}/{len(results)} folds flagged as likely overfit.")

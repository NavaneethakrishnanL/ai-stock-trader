"""
Walk-forward backtest engine using vectorbt. Runs a signal function
against stored price data, applying realistic commission/slippage,
and reports performance metrics.

Walk-forward means: train/tune on a window, test on the NEXT unseen
window, then roll forward. This is what actually approximates how
the strategy would have performed live — a single train/test split
overstates performance because you implicitly "peek" while tuning.

Run directly:
    python -m backtest.engine
"""
import sys
from pathlib import Path

import pandas as pd
import vectorbt as vbt

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config.settings import (
    UNIVERSE, INITIAL_CAPITAL, COMMISSION_PCT, SLIPPAGE_PCT,
    TRAIN_WINDOW_DAYS, TEST_WINDOW_DAYS, STEP_DAYS,
)
from data.fetch_prices import load_ticker
from features.technical import add_momentum_features, add_target_labels
from models.rule_based_signal import momentum_signal


def backtest_single_ticker(ticker: str) -> dict:
    """Runs the rule-based signal through vectorbt and returns stats."""
    df = load_ticker(ticker)
    df = add_momentum_features(df)
    df = add_target_labels(df)
    df = df.dropna(subset=["sma_50", "rsi_14"])

    positions = momentum_signal(df)
    entries = (positions.diff() == 1)
    exits = (positions.diff() == -1)

    pf = vbt.Portfolio.from_signals(
        close=df["close"],
        entries=entries,
        exits=exits,
        init_cash=INITIAL_CAPITAL,
        fees=COMMISSION_PCT,
        slippage=SLIPPAGE_PCT,
        freq="1D",
    )

    stats = pf.stats()
    return {
        "ticker": ticker,
        "total_return": stats.get("Total Return [%]"),
        "sharpe": stats.get("Sharpe Ratio"),
        "max_drawdown": stats.get("Max Drawdown [%]"),
        "win_rate": stats.get("Win Rate [%]"),
        "num_trades": stats.get("Total Trades"),
    }


def walk_forward_splits(df: pd.DataFrame):
    """
    Yields (train_df, test_df) pairs by rolling a fixed train window
    forward by STEP_DAYS each iteration, testing on the next
    TEST_WINDOW_DAYS. Use this once you move from the rule-based
    baseline to the ML model, so tuning never sees test data.
    """
    n = len(df)
    start = 0
    while start + TRAIN_WINDOW_DAYS + TEST_WINDOW_DAYS <= n:
        train = df.iloc[start: start + TRAIN_WINDOW_DAYS]
        test = df.iloc[start + TRAIN_WINDOW_DAYS: start + TRAIN_WINDOW_DAYS + TEST_WINDOW_DAYS]
        yield train, test
        start += STEP_DAYS


def run_universe_backtest(universe: list[str] | None = None) -> pd.DataFrame:
    universe = universe or UNIVERSE
    results = []
    for ticker in universe:
        try:
            results.append(backtest_single_ticker(ticker))
        except Exception as e:
            print(f"Backtest FAILED for {ticker}: {e}")
    return pd.DataFrame(results)


if __name__ == "__main__":
    results = run_universe_backtest()
    print(results.to_string(index=False))

"""Reconcile saved orders against adjusted prices using cash and shares."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from features.technical import add_momentum_features
from models.rule_based_signal import momentum_signal


def verify(folder):
    run = json.loads((folder / "run.json").read_text())
    fee = run["cost_bps"] / 10000
    holdings, weights = [], []
    for symbols in run["markets"].values():
        for ticker in symbols:
            raw = pd.read_csv(folder / "prices" / f"{ticker}.csv", index_col="date",
                              float_precision="round_trip")
            orders = pd.read_csv(folder / f"{ticker}.csv", index_col="date")
            target = momentum_signal(add_momentum_features(raw)).shift().loc[run["start"]:]
            pd.testing.assert_index_equal(target.index, orders.index)
            cash, shares, marks = 1., 0., []
            for date, desired in target.items():
                bar = raw.loc[date]
                order = int(desired) - int(shares > 0)
                if order != orders.at[date, "order"]:
                    raise ValueError(f"{ticker} order mismatch on {date}")
                if order == 1:
                    shares, cash = cash / (bar.open * (1 + fee)), 0.
                elif order == -1:
                    cash, shares = shares * bar.open * (1 - fee), 0.
                marks.append(cash + shares * bar.close)
            np.testing.assert_allclose(marks, orders.wealth, rtol=1e-10)
            holdings.append(pd.Series(marks, index=orders.index))
            weights.append(1 / len(symbols))
    combined = pd.concat(holdings, axis=1).sort_index().ffill().fillna(1.) * weights
    actual = pd.read_csv(folder / "Combined_daily.csv", index_col="date")
    expected = combined.sum(axis=1) / len(run["markets"])
    pd.testing.assert_index_equal(actual.index, expected.index)
    np.testing.assert_allclose(expected, actual.wealth, rtol=1e-10)
    np.testing.assert_allclose(np.cumprod(1 + actual.return_pct / 100), expected, rtol=1e-10)
    print(f"Reconciled {len(holdings)} tickers and {len(actual)} combined sessions.")


if __name__ == "__main__":
    verify(Path(sys.argv[1]))

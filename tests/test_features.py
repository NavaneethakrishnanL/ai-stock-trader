"""
Basic sanity tests for feature engineering. Extend as you add
features — the key invariant to always test is NO LOOKAHEAD: a
feature value at row i must be computable using only rows <= i.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent))
from features.technical import add_momentum_features, add_target_labels


def make_dummy_price_df(n=300):
    dates = pd.date_range("2023-01-01", periods=n, freq="D")
    prices = 100 + np.cumsum(np.random.randn(n))
    return pd.DataFrame({"close": prices}, index=dates)


def test_momentum_features_no_lookahead():
    df = make_dummy_price_df()
    out = add_momentum_features(df)

    # ret_1d at row i should only depend on close[i] and close[i-1]
    manual = df["close"].pct_change(1)
    pd.testing.assert_series_equal(out["ret_1d"], manual, check_names=False)


def test_target_labels_shift_direction():
    df = make_dummy_price_df()
    df = add_momentum_features(df)
    out = add_target_labels(df, horizon=5)

    # fwd_ret should use FUTURE close, so last 5 rows must be NaN
    assert out["fwd_ret"].iloc[-5:].isna().all()


if __name__ == "__main__":
    test_momentum_features_no_lookahead()
    test_target_labels_shift_direction()
    print("All tests passed.")

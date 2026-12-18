"""
Tests for the reliability additions: data validation catches known
bad-data patterns, and robustness checks correctly flag overfitting.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent))
from data.validation import validate_price_data
from backtest.robustness import check_train_test_gap, bootstrap_sharpe_ci


def _clean_price_df(n=100):
    dates = pd.date_range("2023-01-01", periods=n, freq="B")
    close = 100 + np.cumsum(np.random.default_rng(0).normal(0, 1, n))
    return pd.DataFrame({
        "open": close, "high": close * 1.01, "low": close * 0.99,
        "close": close, "volume": np.random.default_rng(0).integers(1000, 5000, n),
    }, index=dates)


def test_validation_passes_clean_data():
    df = _clean_price_df()
    result = validate_price_data("TEST", df)
    assert result.is_valid
    assert result.errors == []


def test_validation_catches_missing_columns():
    df = _clean_price_df().drop(columns=["volume"])
    result = validate_price_data("TEST", df)
    assert not result.is_valid
    assert any("Missing required columns" in e for e in result.errors)


def test_validation_catches_negative_prices():
    df = _clean_price_df()
    df.loc[df.index[5], "close"] = -10
    result = validate_price_data("TEST", df)
    assert not result.is_valid


def test_validation_catches_duplicate_index():
    df = _clean_price_df()
    df = pd.concat([df, df.iloc[[0]]])  # duplicate first row
    result = validate_price_data("TEST", df)
    assert not result.is_valid
    assert any("duplicate" in e.lower() for e in result.errors)


def test_validation_flags_zero_volume_as_warning_not_error():
    df = _clean_price_df()
    df.loc[df.index[0], "volume"] = 0
    result = validate_price_data("TEST", df)
    assert result.is_valid  # warning, not a hard failure
    assert any("zero volume" in w for w in result.warnings)


def test_overfit_check_flags_large_degradation():
    check = check_train_test_gap(train_sharpe=2.5, test_sharpe=0.1)
    assert check.likely_overfit
    assert check.degradation_pct > 50


def test_overfit_check_passes_consistent_performance():
    check = check_train_test_gap(train_sharpe=1.2, test_sharpe=1.0)
    assert not check.likely_overfit


def test_bootstrap_sharpe_ci_bounds_contain_point_estimate():
    returns = pd.Series(np.random.default_rng(1).normal(0.001, 0.01, 300))
    point, lower, upper = bootstrap_sharpe_ci(returns, n_bootstrap=200)
    assert lower <= point <= upper


if __name__ == "__main__":
    import inspect
    tests = [f for name, f in list(globals().items()) if name.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS: {t.__name__}")
    print(f"\n{len(tests)} tests passed.")

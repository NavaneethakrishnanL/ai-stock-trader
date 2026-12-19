import numpy as np
import pandas as pd
import pytest

from backtest.daily import portfolio, prices, report, simulate


def test_previous_signal_entry_exit_and_cost():
    idx = pd.date_range("2024-01-01", periods=4)
    bars = pd.DataFrame({"open": [10, 20, 25, 40], "close": [10, 22, 26, 60]}, index=idx)
    p = simulate(bars, pd.Series([1, 1, 0, 1], index=idx), idx[1], .01)
    assert list(p.order) == [1, 0, -1]
    np.testing.assert_allclose(p.wealth, np.array([22, 26, 40*.99]) / 20.2)
    assert p.buy_hold.iloc[-1] == pytest.approx(60 / 20.2)


def test_cash_and_first_session_drawdown():
    idx = pd.date_range("2024-01-01", periods=4)
    df = pd.DataFrame({"open": [10, 10, 9, 20], "close": [10, 9, 20, 21]}, index=idx)
    curve = simulate(df, pd.Series([1, 0, 0, 1], index=idx), idx[1], 0)
    ledger, rows = report(curve[["wealth", "buy_hold"]])
    np.testing.assert_allclose(ledger.return_pct, [-10, 0, 0])
    assert rows[0]["worst_drawdown_pct"] == pytest.approx(-10)
    assert rows[0]["mean_daily_pct"] == pytest.approx(-10/3)


def test_holidays_and_capital_drift():
    def part(dates, values):
        return pd.DataFrame(dict(wealth=values, buy_hold=values), index=pd.to_datetime(dates))
    a = part(["2023-12-29", "2024-01-03"], [2, 4])
    b = part(["2024-01-02", "2024-01-03"], [1, 1])
    with pytest.raises(ValueError):
        portfolio([a, b])
    ledger, rows = report(portfolio([a, b], cross_market=True))
    np.testing.assert_allclose(ledger.wealth, [1.5, 1.5, 2.5])
    assert rows[-1]["total_pct"] == pytest.approx(100 * (2.5/1.5 - 1))
    assert rows[0]["days_ge_4pct"] == 2


@pytest.mark.parametrize("bad", [0, -1, np.nan, np.inf])
def test_reject_bad_prices(tmp_path, bad):
    idx = pd.bdate_range("2024-01-01", periods=60)
    df = pd.DataFrame(dict(open=1., close=1.), index=idx)
    df.iloc[30, 0] = bad
    df.to_csv(tmp_path / "X.csv", index_label="date")
    with pytest.raises(ValueError, match="invalid price"):
        prices("X", idx[51], idx[-1] + pd.Timedelta(days=1), tmp_path, tmp_path)

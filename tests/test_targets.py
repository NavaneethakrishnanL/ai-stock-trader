import numpy as np
import pandas as pd
import pytest

from backtest.targets import combine, select, trade


def test_net_target_touch_close_and_cash():
    picks = pd.DataFrame(dict(ticker=["A", "A", None], open=[100, 100, np.nan],
                              high=[103, 102, np.nan], close=[95, 99, np.nan]))
    d = trade(picks, 2, .001)
    assert list(d.reason) == ["target", "close", "cash"]
    assert d.limit.iloc[0] == pytest.approx(102.2042042)
    assert d.return_pct.iloc[0] == pytest.approx(2)
    assert d.wealth.iloc[-1] == pytest.approx(1.02 * 99 * .999 / 100.1)
    assert trade(picks, 0, 0).wealth.iloc[0] == pytest.approx(.95)


def test_today_cannot_change_selection():
    dates = pd.bdate_range("2024-01-01", periods=80)
    i = np.arange(len(dates))
    bars = pd.DataFrame({"close": 100 + i * .2 + i % 2, "open": 100, "high": 200},
                        index=dates)
    weaker = bars.assign(close=bars.close + 20)
    frames = {"A": weaker, "B": bars}
    first = select(frames, dates[-1])
    assert first.ticker.iloc[0] == "B"
    bars.loc[dates[-1], "close"] = 1.
    assert select(frames, dates[-1]).ticker.iloc[0] == "B"
    with pytest.raises(ValueError):
        select({"A": weaker.iloc[:-1], "B": bars})


def test_combined_does_not_double_capital():
    a = pd.DataFrame({"wealth": [1.02, 1.02]}, index=[1, 2])
    b = pd.DataFrame({"wealth": [.98]}, index=[2])
    both = combine({"India": a, "US": b})
    np.testing.assert_allclose(both.wealth, [1.01, 1.])
    assert both.return_pct.iloc[0] == pytest.approx(1.)

import numpy as np
import pandas as pd
import pytest

from backtest.adaptive import choose, execute, summarize


def test_completed_bars_and_next_open():
    d = np.full((37, 2, 5), 100.)
    d[4, 0] = [100, 101, 100, 101, 200]
    assert choose(d) is None
    d[4, 1, 1:4] = [101, 100, 100.2]
    assert choose(d) == (5, 0, "breakout")
    d[5:] = 999
    assert choose(d) == (5, 0, "breakout")


def test_rebound_and_bearish_filter():
    d = np.full((37, 2, 5), 100.)
    d[2, 0] = [99, 99, 99, 99, 100]
    d[3, 0] = [99, 99.5, 99, 99.5, 150]
    assert choose(d) is None
    d[3, 1] = [100, 101, 100, 101, 100]
    assert choose(d) == (4, 0, "rebound")


def test_ambiguous_bar_and_gap():
    d = np.full((37, 5), 100.)
    d[5, 1:3] = [104, 98]
    assert execute(d, 4, 2, .001) == (5, 99., "stop_both")
    d[5, 0] = 97
    assert execute(d, 4, 2, .001) == (5, 97., "gap_stop")


def test_cost_adjustment_and_timeout():
    d = np.full((37, 5), 100.)
    d[4, 1] = 102
    assert execute(d, 4, 2, .001) == (36, 100., "time")
    d[4, 1] = 103
    assert execute(d, 4, 2, .001)[1] == pytest.approx(102*1.001/.999)


def test_holdout_resets_cash():
    rows = [dict(date=pd.Timestamp(date), market=m, mode="adaptive", bps=10,
                 target=2, reason="time", net=r if m=="India" else 0.)
            for date,r in [("2026-11-30", -.2), ("2026-12-01", .02)] for m in ("India","US")]
    stats, _ = summarize(pd.DataFrame(rows), pd.Timestamp("2026-12-01"))
    pct = stats[stats.market == "Combined"].set_index("sample").total_pct
    assert pct.holdout == pytest.approx(1)
    assert pct["all"] == pytest.approx(-9.2)

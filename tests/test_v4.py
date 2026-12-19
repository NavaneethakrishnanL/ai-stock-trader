import numpy as np
import pytest

from backtest.adaptive import execute
from backtest.v4 import confirmed, exit_trade


def test_wait_for_confirmation_and_avoid_future_data():
    d = np.full((37, 2, 5), 100.)
    d[3, 0] = [100., 101., 100., 100.8, 150.]
    d[4, 0] = [100.8, 101., 100.4, 100.5, 110.]
    assert confirmed(d) is None
    d[4, 1, 1:4] = [101., 100., 100.2]
    assert confirmed(d) == (5, 0, "confirmed")
    d[5:] = 999.
    assert confirmed(d) == (5, 0, "confirmed")


def test_trail_only_after_completed_bar_and_never_loosen():
    bars = np.full((37, 5), 100.)
    bars[5, 1] = 100.8
    bars[6, :4] = [100.7, 100.7, 100.6, 100.6]
    bars[7, :4] = [100.6, 100.7, 100.4, 100.5]
    i, fill, reason = exit_trade(bars, 5, 1., .001, .005, True)
    assert (i, reason) == (7, "trail")
    assert fill == pytest.approx(100.8 * .997)


def test_gap_below_new_trail():
    bars = np.full((37, 5), 100.)
    bars[5, 1] = 100.6
    assert exit_trade(bars, 5, 1., .001, .004, True) == (6, 100., "trail_gap")


@pytest.mark.parametrize("stop", [.004, .005, .01])
def test_fixed_matches_original_and_stop_precedes_ambiguous_target(stop):
    bars = np.full((37, 5), 100.)
    bars[6, 1:3] = [102., 98.]
    result = exit_trade(bars, 5, 1., .001, stop, False)
    assert result == execute(bars, 5, 1., .001, stop)
    assert result[2] == "stop_both"

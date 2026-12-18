"""
Tests for paper/portfolio.py — uses a temp storage path so it never
touches your real paper portfolio file.
"""
import sys
from pathlib import Path

import pytest

sys.path.append(str(Path(__file__).resolve().parent.parent))
import paper.portfolio as pp


@pytest.fixture(autouse=True)
def temp_portfolio_path(tmp_path, monkeypatch):
    """Redirect PORTFOLIO_PATH to a temp file so tests don't clobber real data."""
    test_path = tmp_path / "test_portfolio.json"
    monkeypatch.setattr(pp, "PORTFOLIO_PATH", test_path)
    yield test_path


def test_fresh_portfolio_has_default_cash():
    portfolio = pp.load_portfolio()
    assert portfolio.cash == pp.DEFAULT_INITIAL_CASH
    assert portfolio.positions == {}


def test_buy_reduces_cash_and_opens_position():
    pp.execute_paper_order("NVDA", "BUY", qty=10, price=100.0)
    portfolio = pp.load_portfolio()
    assert portfolio.cash == pp.DEFAULT_INITIAL_CASH - 1000.0
    assert portfolio.positions["NVDA"].qty == 10
    assert portfolio.positions["NVDA"].avg_price == 100.0


def test_buy_more_averages_price():
    pp.execute_paper_order("NVDA", "BUY", qty=10, price=100.0)
    pp.execute_paper_order("NVDA", "BUY", qty=10, price=200.0)
    portfolio = pp.load_portfolio()
    assert portfolio.positions["NVDA"].qty == 20
    assert portfolio.positions["NVDA"].avg_price == 150.0


def test_sell_more_than_held_raises():
    pp.execute_paper_order("NVDA", "BUY", qty=5, price=100.0)
    with pytest.raises(ValueError):
        pp.execute_paper_order("NVDA", "SELL", qty=10, price=100.0)


def test_buy_beyond_cash_raises():
    with pytest.raises(ValueError):
        pp.execute_paper_order("NVDA", "BUY", qty=100_000, price=1000.0)


def test_full_sell_closes_position():
    pp.execute_paper_order("NVDA", "BUY", qty=5, price=100.0)
    pp.execute_paper_order("NVDA", "SELL", qty=5, price=110.0)
    portfolio = pp.load_portfolio()
    assert "NVDA" not in portfolio.positions
    assert portfolio.cash == pp.DEFAULT_INITIAL_CASH - 500.0 + 550.0


def test_mark_to_market_computes_unrealized_pnl():
    pp.execute_paper_order("NVDA", "BUY", qty=10, price=100.0)
    portfolio = pp.load_portfolio()
    snapshot = pp.mark_to_market(portfolio, {"NVDA": 120.0})
    assert snapshot["positions"]["NVDA"]["unrealized_pnl"] == 200.0
    assert snapshot["total_equity"] == portfolio.cash + 1200.0


def test_peak_equity_persists_across_calls():
    pp.execute_paper_order("NVDA", "BUY", qty=10, price=100.0)
    portfolio = pp.load_portfolio()
    pp.mark_to_market(portfolio, {"NVDA": 200.0})  # equity rises, peak updates + saves

    reloaded = pp.load_portfolio()
    assert reloaded.peak_equity >= reloaded.cash + 10 * 200.0 - 1  # allow float slop


def test_reset_wipes_portfolio():
    pp.execute_paper_order("NVDA", "BUY", qty=5, price=100.0)
    pp.reset_portfolio(initial_cash=50_000.0)
    portfolio = pp.load_portfolio()
    assert portfolio.cash == 50_000.0
    assert portfolio.positions == {}


if __name__ == "__main__":
    print("Run with: pytest tests/test_paper_portfolio.py -v")

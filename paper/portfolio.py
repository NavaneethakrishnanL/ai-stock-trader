"""
Local paper-trading portfolio. Simulates order execution and tracks
cash/positions/trade history entirely on disk (JSON) — no broker
connection, no API keys, no real money. This is what the "without
connecting to a trading platform" version uses for its /order
endpoint: it fills orders at the price you give it (normally the
latest close from stored price data) and updates a local ledger.

Not a substitute for a real backtest (backtest/engine.py already
does that against historical data) — this is for simulating what
WOULD happen if you ran the live signal day by day, keeping a running
paper P&L, before ever connecting a real broker.
"""
import json
import sys
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config.settings import STORAGE_DIR
from utils.logging_config import get_logger

logger = get_logger(__name__)

PORTFOLIO_PATH = STORAGE_DIR / "paper_portfolio.json"
DEFAULT_INITIAL_CASH = 100_000.0


@dataclass
class Position:
    ticker: str
    qty: int
    avg_price: float


@dataclass
class Trade:
    ticker: str
    txn_type: str       # "BUY" or "SELL"
    qty: int
    price: float
    timestamp: str
    order_type: str = "MARKET"


@dataclass
class PaperPortfolio:
    cash: float = DEFAULT_INITIAL_CASH
    positions: dict[str, Position] = field(default_factory=dict)
    trade_log: list[Trade] = field(default_factory=list)
    peak_equity: float = DEFAULT_INITIAL_CASH

    def to_dict(self) -> dict:
        return {
            "cash": self.cash,
            "positions": {k: asdict(v) for k, v in self.positions.items()},
            "trade_log": [asdict(t) for t in self.trade_log],
            "peak_equity": self.peak_equity,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "PaperPortfolio":
        return cls(
            cash=d.get("cash", DEFAULT_INITIAL_CASH),
            positions={k: Position(**v) for k, v in d.get("positions", {}).items()},
            trade_log=[Trade(**t) for t in d.get("trade_log", [])],
            peak_equity=d.get("peak_equity", d.get("cash", DEFAULT_INITIAL_CASH)),
        )


def load_portfolio() -> PaperPortfolio:
    if not PORTFOLIO_PATH.exists():
        logger.info(f"No paper portfolio found, starting fresh with {DEFAULT_INITIAL_CASH}")
        return PaperPortfolio()
    with open(PORTFOLIO_PATH) as f:
        return PaperPortfolio.from_dict(json.load(f))


def save_portfolio(portfolio: PaperPortfolio) -> None:
    PORTFOLIO_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = PORTFOLIO_PATH.with_suffix(".json.tmp")
    with open(tmp_path, "w") as f:
        json.dump(portfolio.to_dict(), f, indent=2)
    tmp_path.replace(PORTFOLIO_PATH)  # atomic write, same pattern as data/fetch_prices.py


def execute_paper_order(
    ticker: str, txn_type: str, qty: int, price: float, order_type: str = "MARKET"
) -> dict:
    """
    Simulates filling an order immediately at `price` (normally the
    latest close). Updates cash and position, appends to trade log,
    persists to disk. Raises ValueError on insufficient cash/shares —
    this is deliberate: a paper account should still enforce the same
    basic constraints as a real one, so the simulation is meaningful.
    """
    if qty <= 0:
        raise ValueError("qty must be positive")
    if txn_type not in ("BUY", "SELL"):
        raise ValueError("txn_type must be BUY or SELL")

    portfolio = load_portfolio()
    ticker = ticker.upper()
    cost = qty * price

    if txn_type == "BUY":
        if cost > portfolio.cash:
            raise ValueError(
                f"Insufficient paper cash: need {cost:.2f}, have {portfolio.cash:.2f}"
            )
        portfolio.cash -= cost
        existing = portfolio.positions.get(ticker)
        if existing:
            new_qty = existing.qty + qty
            new_avg = (existing.avg_price * existing.qty + cost) / new_qty
            portfolio.positions[ticker] = Position(ticker, new_qty, new_avg)
        else:
            portfolio.positions[ticker] = Position(ticker, qty, price)

    else:  # SELL
        existing = portfolio.positions.get(ticker)
        held = existing.qty if existing else 0
        if qty > held:
            raise ValueError(f"Cannot sell {qty} of {ticker}, only hold {held}")
        portfolio.cash += cost
        remaining = held - qty
        if remaining == 0:
            del portfolio.positions[ticker]
        else:
            portfolio.positions[ticker] = Position(ticker, remaining, existing.avg_price)

    trade = Trade(
        ticker=ticker, txn_type=txn_type, qty=qty, price=price,
        timestamp=datetime.now(timezone.utc).isoformat(), order_type=order_type,
    )
    portfolio.trade_log.append(trade)
    save_portfolio(portfolio)

    logger.info(f"[PAPER] {txn_type} {qty} {ticker} @ {price:.2f} — cash now {portfolio.cash:.2f}")
    return {
        "ticker": ticker, "txn_type": txn_type, "qty": qty, "fill_price": price,
        "cash_after": portfolio.cash,
    }


def mark_to_market(portfolio: PaperPortfolio, current_prices: dict[str, float], persist_peak: bool = True) -> dict:
    """
    Computes total portfolio value given a {ticker: current_price}
    dict. Positions with no price supplied are valued at their
    average cost (stale, but avoids crashing on missing data).

    If persist_peak=True and the new total exceeds the portfolio's
    stored peak_equity, updates and saves it — this is what makes the
    circuit breaker's drawdown check meaningful across calls, since
    the peak has to persist between requests, not be recomputed from
    a single snapshot.
    """
    positions_value = 0.0
    breakdown = {}
    for ticker, pos in portfolio.positions.items():
        price = current_prices.get(ticker, pos.avg_price)
        value = pos.qty * price
        positions_value += value
        breakdown[ticker] = {
            "qty": pos.qty, "avg_price": pos.avg_price,
            "current_price": price, "value": value,
            "unrealized_pnl": (price - pos.avg_price) * pos.qty,
        }

    total = portfolio.cash + positions_value

    if total > portfolio.peak_equity:
        portfolio.peak_equity = total
        if persist_peak:
            save_portfolio(portfolio)

    return {
        "cash": portfolio.cash,
        "positions_value": positions_value,
        "total_equity": total,
        "peak_equity": portfolio.peak_equity,
        "positions": breakdown,
    }


def reset_portfolio(initial_cash: float = DEFAULT_INITIAL_CASH) -> PaperPortfolio:
    """Wipes the paper portfolio back to a clean starting state."""
    portfolio = PaperPortfolio(cash=initial_cash)
    save_portfolio(portfolio)
    logger.info(f"Paper portfolio reset to {initial_cash}")
    return portfolio

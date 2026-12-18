"""
Paper-trading version of the API — NO broker connection, no API
keys, no demat account needed. Uses only yfinance-sourced price data
(data/fetch_prices.py) and a local simulated portfolio
(paper/portfolio.py). Good for running the full signal -> order loop
end to end before ever touching a real broker.

Run with:
    uvicorn api.main_paper:app --reload --port 8000

Visit http://127.0.0.1:8000/docs for interactive testing.
"""
import sys
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

sys.path.append(str(Path(__file__).resolve().parent.parent))
from data.fetch_prices import load_ticker
from features.technical import add_momentum_features
from models.rule_based_signal import momentum_signal
from risk.position_sizing import position_size_from_capital
from risk.stop_loss import portfolio_circuit_breaker
from paper.portfolio import (
    load_portfolio, execute_paper_order, mark_to_market, reset_portfolio,
)
from utils.logging_config import get_logger

logger = get_logger(__name__)
app = FastAPI(title="AI Stock Trader API — Paper Mode")


class SignalResponse(BaseModel):
    ticker: str
    signal: int
    latest_close: float
    suggested_shares: int


class PaperOrderRequest(BaseModel):
    ticker: str
    qty: int
    txn_type: str = "BUY"     # "BUY" or "SELL"


class PaperOrderResponse(BaseModel):
    executed: bool
    detail: str
    fill_price: float | None = None
    cash_after: float | None = None


def _latest_close(ticker: str) -> float:
    df = load_ticker(ticker.upper())
    return float(df["close"].iloc[-1])


@app.get("/health")
def health():
    return {"status": "ok", "mode": "paper"}


@app.get("/signal/{ticker}", response_model=SignalResponse)
def get_signal(ticker: str, capital: float = 100_000.0):
    """Same rule-based signal as the live version — identical logic, no broker involved."""
    try:
        df = load_ticker(ticker.upper())
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))

    df = add_momentum_features(df)
    df = df.dropna(subset=["sma_50", "rsi_14"])
    if df.empty:
        raise HTTPException(status_code=422, detail="Not enough history to compute signal")

    positions = momentum_signal(df)
    latest_signal = int(positions.iloc[-1])
    latest_close = float(df["close"].iloc[-1])
    shares = position_size_from_capital(capital, latest_close) if latest_signal else 0

    return SignalResponse(
        ticker=ticker.upper(), signal=latest_signal,
        latest_close=latest_close, suggested_shares=shares,
    )


@app.get("/portfolio")
def get_portfolio():
    """
    Current paper portfolio, marked to market using the latest stored
    close price for each held ticker (run data/fetch_prices.py first
    to refresh prices).
    """
    portfolio = load_portfolio()
    prices = {}
    for ticker in portfolio.positions:
        try:
            prices[ticker] = _latest_close(ticker)
        except FileNotFoundError:
            logger.warning(f"No stored price for {ticker}, using average cost instead")
    return mark_to_market(portfolio, prices)


@app.post("/order", response_model=PaperOrderResponse)
def place_paper_order(req: PaperOrderRequest):
    """
    Fills a simulated order immediately at the latest stored close
    price. Still enforces the portfolio circuit breaker, so the paper
    account behaves like the live one would.
    """
    ticker = req.ticker.upper()

    try:
        price = _latest_close(ticker)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))

    portfolio = load_portfolio()
    prices = {t: _latest_close(t) for t in portfolio.positions if t != ticker}
    prices[ticker] = price
    snapshot = mark_to_market(portfolio, prices)

    if portfolio_circuit_breaker(snapshot["total_equity"], snapshot["peak_equity"]):
        logger.warning(f"Circuit breaker tripped — refusing paper order for {ticker}")
        return PaperOrderResponse(executed=False, detail="Refused: drawdown limit breached.")

    try:
        result = execute_paper_order(ticker, req.txn_type, req.qty, price)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    return PaperOrderResponse(
        executed=True,
        detail=f"Filled {req.txn_type} {req.qty} {ticker} @ {price:.2f}",
        fill_price=result["fill_price"], cash_after=result["cash_after"],
    )


@app.post("/portfolio/reset")
def reset(initial_cash: float = 100_000.0):
    """Wipes the paper portfolio back to a clean starting balance."""
    portfolio = reset_portfolio(initial_cash)
    return {"status": "reset", "cash": portfolio.cash}

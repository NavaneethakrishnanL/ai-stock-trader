"""
FastAPI service orchestrating: fetch latest data -> compute signal ->
apply risk checks -> place order via INDstocks (IndMoney) API.

Run with:
    uvicorn api.main:app --reload

Visit http://127.0.0.1:8000/docs for interactive testing.
"""
import sys
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config.settings import DRY_RUN, SECURITY_ID_MAP
from data.fetch_prices import load_ticker
from features.technical import add_momentum_features
from models.rule_based_signal import momentum_signal
from risk.position_sizing import position_size_from_capital
from risk.stop_loss import portfolio_circuit_breaker
from brokers.indstocks_client import IndStocksClient, IndStocksError
from utils.logging_config import get_logger

logger = get_logger(__name__)
app = FastAPI(title="AI Stock Trader API")


class SignalResponse(BaseModel):
    ticker: str
    signal: int
    latest_close: float
    suggested_shares: int


class OrderRequest(BaseModel):
    ticker: str
    qty: int
    txn_type: str = "BUY"          # "BUY" or "SELL"
    order_type: str = "MARKET"     # "MARKET" or "LIMIT"
    limit_price: Optional[float] = None
    current_equity: float
    peak_equity: float
    confirm: bool = False          # must be explicitly True to actually place a live order


class OrderResponse(BaseModel):
    dry_run: bool
    executed: bool
    detail: str
    order_id: Optional[str] = None


def _get_client() -> IndStocksClient:
    try:
        return IndStocksClient()
    except EnvironmentError as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
def health():
    return {"status": "ok", "dry_run": DRY_RUN}


@app.get("/signal/{ticker}", response_model=SignalResponse)
def get_signal(ticker: str, capital: float = 100_000.0):
    """Computes the current rule-based signal for a ticker from stored data."""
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


@app.get("/account/profile")
def get_account_profile():
    """Fetches the connected INDstocks account profile — useful to verify auth is working."""
    client = _get_client()
    try:
        return client.get_profile()
    except IndStocksError as e:
        raise HTTPException(status_code=502, detail=str(e))


@app.get("/account/funds")
def get_account_funds():
    client = _get_client()
    try:
        return client.get_funds()
    except IndStocksError as e:
        raise HTTPException(status_code=502, detail=str(e))


@app.post("/order", response_model=OrderResponse)
def place_order(req: OrderRequest):
    """
    Places an order through INDstocks — gated by three independent
    safety checks, all of which must pass:

      1. DRY_RUN (config/settings.py) — global kill switch. While
         True, this endpoint only logs and returns what it WOULD do.
      2. req.confirm — the caller must explicitly set confirm=true;
         a bare request never executes anything by accident.
      3. portfolio_circuit_breaker — refuses to open new positions if
         the portfolio is already in a significant drawdown.

    Only when DRY_RUN=False AND confirm=True AND the circuit breaker
    is clear does a real order reach the broker.
    """
    ticker = req.ticker.upper()

    if portfolio_circuit_breaker(req.current_equity, req.peak_equity):
        logger.warning(f"Circuit breaker tripped — refusing new order for {ticker}")
        return OrderResponse(
            dry_run=DRY_RUN, executed=False,
            detail="Refused: portfolio drawdown limit breached (circuit breaker).",
        )

    if ticker not in SECURITY_ID_MAP:
        raise HTTPException(
            status_code=400,
            detail=f"No security_id mapping for {ticker}. Add it to "
                    "SECURITY_ID_MAP in config/settings.py (look it up via "
                    "GET /market/instruments)."
        )
    sec = SECURITY_ID_MAP[ticker]

    if DRY_RUN or not req.confirm:
        reason = "DRY_RUN is True" if DRY_RUN else "confirm was not set to true"
        logger.info(
            f"[DRY RUN] Would place order: {req.txn_type} {req.qty} {ticker} "
            f"({req.order_type}) — not executed because {reason}"
        )
        return OrderResponse(
            dry_run=DRY_RUN, executed=False,
            detail=f"Not executed ({reason}). This is what would have been sent: "
                    f"{req.txn_type} {req.qty} {ticker} @ {req.order_type}.",
        )

    client = _get_client()
    try:
        result = client.place_order(
            security_id=sec["security_id"],
            txn_type=req.txn_type,
            qty=req.qty,
            order_type=req.order_type,
            limit_price=req.limit_price,
            exchange=sec.get("exchange", "NSE"),
        )
        return OrderResponse(
            dry_run=False, executed=True,
            detail=f"Order placed, status: {result.get('order_status')}",
            order_id=result.get("order_id"),
        )
    except IndStocksError as e:
        raise HTTPException(status_code=502, detail=str(e))


@app.get("/orders")
def get_orders():
    """Returns today's order book from INDstocks."""
    client = _get_client()
    try:
        return client.get_order_book()
    except IndStocksError as e:
        raise HTTPException(status_code=502, detail=str(e))

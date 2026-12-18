"""
Thin client for the INDstocks (IndMoney) Trading API.
Docs: https://api-docs.indstocks.com/

IMPORTANT — read before using with real money:
  - Access tokens expire every 24 hours. There is no refresh-token
    flow documented; you regenerate it manually from
    indstocks.com/app/api-trading. For a scheduled/unattended bot
    you'll need to handle re-auth or accept manual daily refresh.
  - Rate limits: 10 orders/sec, 100 API calls/sec — this client does
    not enforce that itself; add throttling if you're calling in a
    tight loop.
  - security_id is NOT the same as the ticker symbol. You must look
    it up via the instruments master (GET /market/instruments) once
    and cache the mapping — see resolve_security_id() below.
"""
import os
import sys
from pathlib import Path
from typing import Optional

import requests
from dotenv import load_dotenv

sys.path.append(str(Path(__file__).resolve().parent.parent))
from utils.logging_config import get_logger
from utils.retry import retry

logger = get_logger(__name__)
load_dotenv()

BASE_URL = "https://api.indstocks.com"


class IndStocksError(Exception):
    """Raised for any non-success response from the INDstocks API."""


class IndStocksClient:
    def __init__(self, access_token: Optional[str] = None):
        self.access_token = access_token or os.getenv("INDSTOCKS_TOKEN")
        if not self.access_token:
            raise EnvironmentError(
                "Set INDSTOCKS_TOKEN in your .env, or pass access_token explicitly. "
                "Generate one at https://indstocks.com/app/api-trading (expires every 24h)."
            )
        self.headers = {
            "Authorization": self.access_token,
            "Content-Type": "application/json",
        }

    @retry(max_attempts=3, base_delay=1.0, exceptions=(requests.RequestException,))
    def _request(self, method: str, path: str, **kwargs) -> dict:
        resp = requests.request(method, f"{BASE_URL}{path}", headers=self.headers, timeout=10, **kwargs)
        if resp.status_code == 401:
            raise IndStocksError(
                "Auth failed (401) — your INDSTOCKS_TOKEN is likely expired (tokens last 24h). "
                "Generate a fresh one at indstocks.com/app/api-trading."
            )
        if resp.status_code == 429:
            raise requests.RequestException("Rate limited (429)")  # triggers retry/backoff
        if not resp.ok:
            try:
                detail = resp.json()
            except ValueError:
                detail = resp.text
            raise IndStocksError(f"{method} {path} failed ({resp.status_code}): {detail}")
        return resp.json()

    # --- account ---
    def get_profile(self) -> dict:
        return self._request("GET", "/user/profile")["data"]

    def get_funds(self) -> dict:
        return self._request("GET", "/funds")["data"]

    # --- market data ---
    def get_quote(self, scrip_codes: list[str]) -> dict:
        """scrip_codes like ['NSE_2885', 'NSE_11536'] — exchange-prefixed security IDs."""
        return self._request(
            "GET", "/market/quotes/full", params={"scrip-codes": ",".join(scrip_codes)}
        )["data"]

    def get_ltp(self, scrip_code: str) -> float:
        data = self._request("GET", "/market/quotes/ltp", params={"scrip-codes": scrip_code})
        return data["data"][scrip_code]["live_price"]

    # --- orders ---
    def place_order(
        self,
        security_id: str,
        txn_type: str,          # "BUY" or "SELL"
        qty: int,
        order_type: str = "MARKET",   # "MARKET", "LIMIT", "STOP_LOSS"
        limit_price: Optional[float] = None,
        exchange: str = "NSE",
        segment: str = "EQUITY",
        product: str = "CNC",   # CNC (delivery), INTRADAY, MARGIN
        validity: str = "DAY",
        is_amo: bool = False,
    ) -> dict:
        """
        Places a real order. Defaults to MARKET/CNC — deliberately the
        most conservative combination (no leverage, executes at
        current price rather than sitting as a limit order).
        """
        payload = {
            "txn_type": txn_type,
            "exchange": exchange,
            "segment": segment,
            "security_id": security_id,
            "qty": qty,
            "order_type": order_type,
            "validity": validity,
            "product": product,
            "is_amo": is_amo,
            "algo_id": "99999",  # required by the API for regular (non-Tradetron) orders
        }
        if order_type == "LIMIT":
            if limit_price is None:
                raise ValueError("limit_price is required for LIMIT orders")
            payload["limit_price"] = limit_price

        logger.info(f"Placing order: {txn_type} {qty} of {security_id} ({order_type})")
        result = self._request("POST", "/order", json=payload)
        logger.info(f"Order response: {result['data']}")
        return result["data"]

    def get_order_book(self) -> list[dict]:
        return self._request("GET", "/order-book")["data"]

    def get_order_status(self, order_id: str) -> Optional[dict]:
        for order in self.get_order_book():
            if order.get("id") == order_id:
                return order
        return None

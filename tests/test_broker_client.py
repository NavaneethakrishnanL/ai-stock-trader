"""
Tests for the INDstocks client that don't require a real access
token or network call — just verifying the safety/validation logic.
"""
import sys
from pathlib import Path

import pytest

sys.path.append(str(Path(__file__).resolve().parent.parent))
from brokers.indstocks_client import IndStocksClient


def test_client_requires_token():
    with pytest.raises(EnvironmentError):
        IndStocksClient(access_token=None) if False else None
        # simulate no token in env or arg
        import os
        old = os.environ.pop("INDSTOCKS_TOKEN", None)
        try:
            IndStocksClient()
        finally:
            if old:
                os.environ["INDSTOCKS_TOKEN"] = old


def test_client_accepts_explicit_token():
    client = IndStocksClient(access_token="fake-token-for-testing")
    assert client.access_token == "fake-token-for-testing"
    assert client.headers["Authorization"] == "fake-token-for-testing"


def test_limit_order_requires_price():
    client = IndStocksClient(access_token="fake-token")
    with pytest.raises(ValueError):
        client.place_order(
            security_id="123", txn_type="BUY", qty=1,
            order_type="LIMIT", limit_price=None,
        )


if __name__ == "__main__":
    test_client_requires_token()
    print("PASS: test_client_requires_token")
    test_client_accepts_explicit_token()
    print("PASS: test_client_accepts_explicit_token")
    test_limit_order_requires_price()
    print("PASS: test_limit_order_requires_price")
    print("\n3 tests passed.")

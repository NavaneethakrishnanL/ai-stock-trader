"""
Fetches news headlines/articles per ticker for sentiment scoring.
Stub implementation using NewsAPI — swap for your preferred source.

IMPORTANT for point-in-time correctness: store the article's
published_at timestamp, and when building features later, only ever
use articles published BEFORE the bar you're predicting. It's easy to
leak future information here if you're not careful.

Run directly:
    python -m data.fetch_news
"""
import os
import sys
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config.settings import UNIVERSE, NEWS_DATA_DIR
from utils.logging_config import get_logger
from utils.retry import retry

logger = get_logger(__name__)
load_dotenv()

NEWSAPI_KEY = os.getenv("NEWSAPI_KEY")
NEWSAPI_URL = "https://newsapi.org/v2/everything"
REQUIRED_NEWS_COLUMNS = {"publishedAt", "title", "description", "url", "source"}


@retry(max_attempts=3, base_delay=2.0, exceptions=(requests.RequestException,))
def _get(params: dict) -> dict:
    resp = requests.get(NEWSAPI_URL, params=params, timeout=10)
    resp.raise_for_status()
    return resp.json()


def fetch_news_for_ticker(ticker: str, page_size: int = 50) -> pd.DataFrame:
    """Fetch recent headlines for a ticker. Requires NEWSAPI_KEY in .env."""
    if not NEWSAPI_KEY:
        raise EnvironmentError("Set NEWSAPI_KEY in your .env file first")

    params = {
        "q": ticker,
        "language": "en",
        "sortBy": "publishedAt",
        "pageSize": page_size,
        "apiKey": NEWSAPI_KEY,
    }
    payload = _get(params)

    if payload.get("status") != "ok":
        raise RuntimeError(f"NewsAPI returned non-ok status: {payload.get('code')} {payload.get('message')}")

    articles = payload.get("articles", [])
    df = pd.DataFrame(articles)
    if df.empty:
        return df

    missing = REQUIRED_NEWS_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"NewsAPI response missing expected columns: {missing}")

    df = df[list(REQUIRED_NEWS_COLUMNS)]
    df["publishedAt"] = pd.to_datetime(df["publishedAt"], errors="coerce")
    n_bad_dates = df["publishedAt"].isna().sum()
    if n_bad_dates:
        logger.warning(f"[{ticker}] dropping {n_bad_dates} articles with unparseable timestamps")
        df = df.dropna(subset=["publishedAt"])

    return df


def save_news(ticker: str, df: pd.DataFrame) -> Path:
    out_path = NEWS_DATA_DIR / f"{ticker}_news.parquet"
    tmp_path = out_path.with_suffix(".parquet.tmp")
    df.to_parquet(tmp_path)
    tmp_path.replace(out_path)
    return out_path


def fetch_and_store_news(universe: list[str] | None = None) -> dict[str, bool]:
    universe = universe or UNIVERSE
    results: dict[str, bool] = {}

    for ticker in universe:
        logger.info(f"Fetching news for {ticker}...")
        try:
            df = fetch_news_for_ticker(ticker)
            if df.empty:
                logger.warning(f"[{ticker}] no articles found")
                results[ticker] = False
                continue
            path = save_news(ticker, df)
            logger.info(f"[{ticker}] saved {len(df)} articles -> {path}")
            results[ticker] = True
        except Exception as e:
            logger.error(f"[{ticker}] news fetch FAILED: {e}")
            results[ticker] = False

    return results


if __name__ == "__main__":
    fetch_and_store_news()

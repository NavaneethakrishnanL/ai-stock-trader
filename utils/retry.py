"""
Retry decorator with exponential backoff for flaky network calls
(yfinance, NewsAPI, broker APIs all fail intermittently — treat that
as normal, not exceptional).
"""
import functools
import time
from typing import Callable, Type

from utils.logging_config import get_logger

logger = get_logger(__name__)


def retry(
    max_attempts: int = 3,
    base_delay: float = 1.0,
    backoff: float = 2.0,
    exceptions: tuple[Type[Exception], ...] = (Exception,),
) -> Callable:
    """
    Usage:
        @retry(max_attempts=3)
        def fetch_something():
            ...

    Retries with delays base_delay, base_delay*backoff, base_delay*backoff^2...
    Re-raises the last exception if all attempts fail — callers should
    still handle failure, this just absorbs transient blips.
    """
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            delay = base_delay
            last_exc = None
            for attempt in range(1, max_attempts + 1):
                try:
                    return func(*args, **kwargs)
                except exceptions as e:
                    last_exc = e
                    if attempt == max_attempts:
                        logger.error(
                            f"{func.__name__} failed after {max_attempts} attempts: {e}"
                        )
                        raise
                    logger.warning(
                        f"{func.__name__} attempt {attempt}/{max_attempts} failed "
                        f"({e}), retrying in {delay:.1f}s..."
                    )
                    time.sleep(delay)
                    delay *= backoff
            raise last_exc  # unreachable, satisfies type checkers
        return wrapper
    return decorator

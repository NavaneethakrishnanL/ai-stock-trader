"""
Stop-loss and portfolio-level circuit breakers. These exist to keep
a mediocre or temporarily-broken signal from doing serious damage —
independent of whether the signal itself is any good.
"""


def hit_stop_loss(entry_price: float, current_price: float, stop_pct: float = 0.05) -> bool:
    """True if current price has fallen stop_pct below entry (long-only)."""
    return current_price <= entry_price * (1 - stop_pct)


def hit_trailing_stop(peak_price: float, current_price: float, trail_pct: float = 0.08) -> bool:
    """True if price has pulled back trail_pct from its peak since entry."""
    return current_price <= peak_price * (1 - trail_pct)


def portfolio_circuit_breaker(
    current_equity: float,
    peak_equity: float,
    max_drawdown_pct: float = 0.15,
) -> bool:
    """
    True if the portfolio has drawn down more than max_drawdown_pct
    from its peak — signal to stop opening new positions and reassess,
    independent of any individual trade's stop-loss.
    """
    drawdown = (peak_equity - current_equity) / peak_equity
    return drawdown >= max_drawdown_pct

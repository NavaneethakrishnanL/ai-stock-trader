"""
Position sizing rules — deliberately conservative starting points.
This module matters more to long-term survival than the signal does.
"""


def fixed_fractional(capital: float, fraction: float = 0.02) -> float:
    """
    Risk a fixed fraction of capital per position (e.g. 2%). Simple,
    robust, widely used starting point before anything fancier.
    """
    return capital * fraction


def kelly_fraction(win_rate: float, win_loss_ratio: float, kelly_scale: float = 0.5) -> float:
    """
    Kelly criterion, scaled down (half-Kelly or less) because the
    full Kelly fraction is extremely sensitive to estimation error
    in win_rate/win_loss_ratio — real edges are noisy, and full Kelly
    sizing on a noisy edge estimate can blow up an account.

    win_rate: probability of a winning trade (0-1)
    win_loss_ratio: avg win size / avg loss size
    """
    if win_loss_ratio <= 0:
        return 0.0
    kelly = win_rate - (1 - win_rate) / win_loss_ratio
    return max(0.0, kelly * kelly_scale)


def position_size_from_capital(
    capital: float,
    price: float,
    fraction: float = 0.02,
) -> int:
    """Converts a risk fraction into an actual share/lot count."""
    dollar_amount = fixed_fractional(capital, fraction)
    return int(dollar_amount // price)

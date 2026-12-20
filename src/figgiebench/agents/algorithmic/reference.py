"""Shared helpers for reading a reference price out of the public market."""

from __future__ import annotations

from figgiebench.engine.cards import Suit
from figgiebench.engine.state import Observation

__all__ = ["DEFAULT_FALLBACK_PRICE", "reference_price"]

DEFAULT_FALLBACK_PRICE = 5.0
"""Price to assume when the market is silent.

With a 200-chip pot spread across 40 cards, the average card is worth five chips
before any inference. It is a deliberately uninformative anchor: agents that should
know better are expected to move away from it.
"""


def reference_price(
    observation: Observation,
    suit: Suit,
    *,
    fallback: float = DEFAULT_FALLBACK_PRICE,
) -> float:
    """Best available public estimate of what one card of ``suit`` trades at.

    Preference order: two-sided midpoint, then the last print, then a one-sided quote
    nudged by a chip, then ``fallback``.
    """
    view = observation.quote_view(suit)
    if view.bid is not None and view.ask is not None:
        return (view.bid + view.ask) / 2.0
    if view.last_trade_price is not None:
        return float(view.last_trade_price)
    if view.bid is not None:
        return float(view.bid) + 1.0
    if view.ask is not None:
        return max(1.0, float(view.ask) - 1.0)
    return fallback

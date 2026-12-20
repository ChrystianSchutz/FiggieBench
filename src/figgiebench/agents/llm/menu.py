"""A disclosed finite action space for typed decision models, with no private oracle."""

from __future__ import annotations

from typing import Any

from figgiebench.agents.llm.lexicon import Lexicon
from figgiebench.engine.cards import Suit
from figgiebench.engine.state import Observation

MENU_VERSION = "market_grid_v2"
_GRID = (1, 3, 5, 7, 9, 12, 16, 20, 30)


def build_action_menu(observation: Observation, lexicon: Lexicon) -> dict[str, dict[str, Any]]:
    """Offer executable actions from visible quotes, cash and the agent's own inventory.

    Quotes stay strictly inside the spread. Explicit buy/sell choices cover crossing
    an opponent quote without self-trade or rules-dependent quote normalization.
    The menu supplies no posterior, valuation, hidden cards or recommended action.
    """
    asset = lexicon.asset_word
    menu: dict[str, dict[str, Any]] = {"pass": {"type": "pass", asset: None, "price": None}}
    quotes: list[list[tuple[str, Suit, int]]] = []

    def add(kind: str, suit: Suit, price: int | None = None) -> None:
        label = lexicon.label(suit)
        key = f"{kind}_{label}" + (f"_{price}" if price is not None else "")
        menu[key] = {"type": kind, asset: label, "price": price}

    for suit in Suit:
        view = observation.quote_view(suit)
        inventory = observation.hand[suit]
        if (
            view.ask is not None
            and view.ask_owner != observation.player_id
            and view.ask <= observation.cash
        ):
            add("buy", suit)
        if view.bid is not None and view.bid_owner != observation.player_id and inventory:
            add("sell", suit)
        if observation.own_quotes.get(suit.value):
            add("cancel", suit)
        quotes.extend(_quote_groups(observation, suit))
    for index in range(max((len(group) for group in quotes), default=0)):
        for group in quotes:
            if index < len(group):
                if len(menu) == 26:
                    return menu
                add(*group[index])
    return menu


def _quote_groups(observation: Observation, suit: Suit) -> list[list[tuple[str, Suit, int]]]:
    view = observation.quote_view(suit)
    prices = set(_GRID)
    if view.bid is not None:
        prices.add(view.bid + 1)
    if view.ask is not None:
        prices.add(view.ask - 1)
    bids: list[tuple[str, Suit, int]] = []
    offers: list[tuple[str, Suit, int]] = []
    for price in sorted(prices):
        if not 1 <= price <= observation.rules.max_quote_price:
            continue
        inside = (view.bid is None or price > view.bid) and (view.ask is None or price < view.ask)
        if not inside:
            continue
        if price <= observation.cash:
            bids.append(("bid", suit, price))
        if observation.hand[suit]:
            offers.append(("offer", suit, price))
    groups = []
    # Fixed representative prices, then remaining grid points. No valuation.
    for group in (bids, offers):
        if group:
            ordered = []
            for target in (9, 3, 20):
                candidate = min(group, key=lambda item: (abs(item[2] - target), item[2]))
                if candidate not in ordered:
                    ordered.append(candidate)
            groups.append([*ordered, *(item for item in group if item not in ordered)])
    return groups

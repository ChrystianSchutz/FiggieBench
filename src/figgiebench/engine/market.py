"""The Figgie market: one best bid and one best offer per suit.

Official Figgie shows a single live bid and a single live offer per suit, and voids
every quote in every suit as soon as any trade prints. The book is therefore
degenerate by design -- there is no depth to model -- and this module keeps that
structure explicit rather than shoehorning Figgie into a general limit-order book.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from figgiebench.engine.actions import Side
from figgiebench.engine.cards import Suit

__all__ = ["Market", "Quote", "SuitBook", "SuitQuoteView"]

type PlayerId = str


@dataclass(frozen=True, slots=True)
class Quote:
    """A live one-card quote.

    Attributes:
        owner: Player who posted the quote.
        price: Quoted price in chips.
        sim_time_ms: Simulated time at which the quote became live.
        event_index: Event counter at which the quote became live; used for
            deterministic age comparisons.
    """

    owner: PlayerId
    price: int
    sim_time_ms: int
    event_index: int


@dataclass(slots=True)
class SuitBook:
    """Best bid and best offer for one suit."""

    suit: Suit
    bid: Quote | None = None
    ask: Quote | None = None
    last_trade_price: int | None = None
    trade_count: int = 0
    volume: int = 0

    @property
    def spread(self) -> int | None:
        """Ask minus bid, or ``None`` if either side is empty."""
        if self.bid is None or self.ask is None:
            return None
        return self.ask.price - self.bid.price

    @property
    def mid(self) -> float | None:
        """Midpoint of the two-sided market, or ``None`` if one side is empty."""
        if self.bid is None or self.ask is None:
            return None
        return (self.bid.price + self.ask.price) / 2

    def quote(self, side: Side) -> Quote | None:
        """Return the live quote on ``side``."""
        return self.bid if side is Side.BID else self.ask

    def set_quote(self, side: Side, quote: Quote | None) -> None:
        """Replace the live quote on ``side``."""
        if side is Side.BID:
            self.bid = quote
        else:
            self.ask = quote


@dataclass(frozen=True, slots=True)
class SuitQuoteView:
    """Public, agent-facing snapshot of one suit's market."""

    suit: Suit
    bid: int | None
    bid_owner: PlayerId | None
    ask: int | None
    ask_owner: PlayerId | None
    last_trade_price: int | None
    trade_count: int

    def as_dict(self) -> dict[str, object]:
        """JSON-friendly rendering used in LLM observations."""
        return {
            "bid": self.bid,
            "bid_owner": self.bid_owner,
            "ask": self.ask,
            "ask_owner": self.ask_owner,
            "last_trade_price": self.last_trade_price,
            "trades": self.trade_count,
        }


@dataclass(slots=True)
class Market:
    """Container for the four per-suit books."""

    books: dict[Suit, SuitBook] = field(
        default_factory=lambda: {suit: SuitBook(suit) for suit in Suit}
    )

    def book(self, suit: Suit) -> SuitBook:
        """Return the book for ``suit``."""
        return self.books[suit]

    def best_bid(self, suit: Suit) -> Quote | None:
        """Live bid in ``suit``, if any."""
        return self.books[suit].bid

    def best_ask(self, suit: Suit) -> Quote | None:
        """Live offer in ``suit``, if any."""
        return self.books[suit].ask

    def clear_all_quotes(self) -> None:
        """Void every quote in every suit (post-trade rule)."""
        for book in self.books.values():
            book.bid = None
            book.ask = None

    def cancel_owned(
        self,
        owner: PlayerId,
        *,
        suit: Suit | None = None,
        side: Side | None = None,
    ) -> list[tuple[Suit, Side, int]]:
        """Remove ``owner``'s quotes matching the filter.

        Returns:
            The ``(suit, side, price)`` triples that were removed, in canonical
            suit-then-side order.
        """
        removed: list[tuple[Suit, Side, int]] = []
        suits = [suit] if suit is not None else list(Suit)
        sides = [side] if side is not None else list(Side)
        for target_suit in suits:
            book = self.books[target_suit]
            for target_side in sides:
                quote = book.quote(target_side)
                if quote is not None and quote.owner == owner:
                    removed.append((target_suit, target_side, quote.price))
                    book.set_quote(target_side, None)
        return removed

    def live_quotes(self, owner: PlayerId) -> dict[str, dict[str, int]]:
        """Return ``owner``'s live quotes as ``{suit: {side: price}}``."""
        result: dict[str, dict[str, int]] = {}
        for suit, book in self.books.items():
            sides: dict[str, int] = {}
            for side in Side:
                quote = book.quote(side)
                if quote is not None and quote.owner == owner:
                    sides[side.value] = quote.price
            if sides:
                result[suit.value] = sides
        return result

    def snapshot(self) -> tuple[SuitQuoteView, ...]:
        """Immutable public view of the whole market, in canonical suit order."""
        return tuple(
            SuitQuoteView(
                suit=suit,
                bid=book.bid.price if book.bid else None,
                bid_owner=book.bid.owner if book.bid else None,
                ask=book.ask.price if book.ask else None,
                ask_owner=book.ask.owner if book.ask else None,
                last_trade_price=book.last_trade_price,
                trade_count=book.trade_count,
            )
            for suit, book in ((s, self.books[s]) for s in Suit)
        )

    def record_trade(self, suit: Suit, price: int) -> None:
        """Update per-suit tape statistics after a print."""
        book = self.books[suit]
        book.last_trade_price = price
        book.trade_count += 1
        book.volume += 1

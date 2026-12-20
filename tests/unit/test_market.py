"""Order validation, matching and the post-trade clearing rule."""

from __future__ import annotations

import pytest

from figgiebench.engine.actions import (
    Bid,
    Buy,
    Cancel,
    NoOp,
    Offer,
    RejectionReason,
    Sell,
    Side,
)
from figgiebench.engine.cards import DeckConfiguration, Suit, SuitCounts
from figgiebench.engine.events import QuoteCancelled, QuotePosted, QuotesCleared, Trade
from figgiebench.engine.state import GameRules, GameState
from tests.conftest import make_state

S = Suit.SPADES
C = Suit.CLUBS


def act(state: GameState, actor: str, action, *, at: int = 0):
    return state.apply_action(actor, action, sim_time_ms=at)


# --------------------------------------------------------------------- quotes


def test_bid_posts_and_is_visible(state: GameState):
    outcome = act(state, "alice", Bid(S, 5))
    assert outcome.accepted
    assert isinstance(outcome.events[0], QuotePosted)
    quote = state.market.best_bid(S)
    assert quote is not None
    assert (quote.owner, quote.price) == ("alice", 5)


def test_a_new_bid_must_improve_the_live_bid(state: GameState):
    act(state, "alice", Bid(S, 5))
    outcome = act(state, "bob", Bid(S, 5))
    assert not outcome.accepted
    assert outcome.rejection is RejectionReason.NOT_AN_IMPROVEMENT
    live = state.market.best_bid(S)
    assert live is not None
    assert live.price == 5


def test_a_better_bid_displaces_the_live_bid(state: GameState):
    act(state, "alice", Bid(S, 5))
    assert act(state, "bob", Bid(S, 6)).accepted
    live = state.market.best_bid(S)
    assert live is not None
    assert live.owner == "bob"


def test_offer_must_undercut_the_live_offer(state: GameState):
    act(state, "alice", Offer(S, 9))
    assert act(state, "bob", Offer(S, 9)).rejection is RejectionReason.NOT_AN_IMPROVEMENT
    assert act(state, "bob", Offer(S, 8)).accepted


def test_negative_and_zero_prices_are_rejected(state: GameState):
    for price in (0, -3):
        outcome = act(state, "alice", Bid(S, price))
        assert outcome.rejection is RejectionReason.NON_POSITIVE_PRICE


def test_price_ceiling_guards_feedback_loops(state: GameState):
    outcome = act(state, "alice", Bid(S, state.rules.max_quote_price + 1))
    assert outcome.rejection is RejectionReason.PRICE_ABOVE_MAX


def test_bid_above_cash_is_rejected(state: GameState):
    state.cash["alice"] = 4
    assert act(state, "alice", Bid(S, 5)).rejection is RejectionReason.PRICE_ABOVE_CASH


def test_offer_without_inventory_is_rejected(state: GameState):
    state.hands["alice"] = SuitCounts(clubs=10)
    assert act(state, "alice", Offer(S, 5)).rejection is RejectionReason.NO_INVENTORY


# ---------------------------------------------------------------------- takes


def test_buy_lifts_the_offer_and_moves_cash_and_cards(state: GameState):
    act(state, "bob", Offer(S, 7))
    before_cash = state.cash["alice"], state.cash["bob"]
    before_cards = state.hands["alice"][S], state.hands["bob"][S]

    outcome = act(state, "alice", Buy(S))

    assert outcome.accepted
    assert outcome.trade is not None
    assert outcome.trade.price == 7
    assert (state.cash["alice"], state.cash["bob"]) == (before_cash[0] - 7, before_cash[1] + 7)
    assert (state.hands["alice"][S], state.hands["bob"][S]) == (
        before_cards[0] + 1,
        before_cards[1] - 1,
    )


def test_sell_hits_the_bid(state: GameState):
    act(state, "bob", Bid(S, 6))
    outcome = act(state, "alice", Sell(S))
    assert outcome.trade is not None
    assert (outcome.trade.buyer, outcome.trade.seller, outcome.trade.price) == ("bob", "alice", 6)


def test_take_without_a_resting_quote_is_rejected(state: GameState):
    assert act(state, "alice", Buy(S)).rejection is RejectionReason.NO_RESTING_OFFER
    assert act(state, "alice", Sell(S)).rejection is RejectionReason.NO_RESTING_BID


def test_self_trade_is_refused_on_every_path(state: GameState):
    act(state, "alice", Offer(S, 7))
    assert act(state, "alice", Buy(S)).rejection is RejectionReason.SELF_TRADE
    assert act(state, "alice", Bid(S, 9)).rejection is RejectionReason.SELF_TRADE

    state.market.clear_all_quotes()
    act(state, "alice", Bid(S, 6))
    assert act(state, "alice", Sell(S)).rejection is RejectionReason.SELF_TRADE
    assert act(state, "alice", Offer(S, 3)).rejection is RejectionReason.SELF_TRADE


def test_buyer_without_cash_cannot_lift(state: GameState):
    act(state, "bob", Offer(S, 40))
    state.cash["alice"] = 10
    assert act(state, "alice", Buy(S)).rejection is RejectionReason.INSUFFICIENT_CASH


def test_one_agent_may_hold_both_sides_of_a_suit(state: GameState):
    assert act(state, "alice", Bid(S, 3)).accepted
    assert act(state, "alice", Offer(S, 8)).accepted
    quotes = state.market.live_quotes("alice")
    assert quotes[S.value] == {"bid": 3, "ask": 8}


# ------------------------------------------------------------------- crossing


def test_a_crossing_bid_trades_at_the_resting_offer_price(state: GameState):
    act(state, "bob", Offer(S, 7))
    outcome = act(state, "alice", Bid(S, 12))
    assert outcome.trade is not None
    assert outcome.trade.price == 7
    assert outcome.normalized_action == Buy(S)
    assert outcome.requested_action == Bid(S, 12)


def test_a_crossing_offer_trades_at_the_resting_bid_price(state: GameState):
    act(state, "bob", Bid(S, 9))
    outcome = act(state, "alice", Offer(S, 2))
    assert outcome.trade is not None
    assert outcome.trade.price == 9
    assert outcome.normalized_action == Sell(S)


def test_crossing_can_be_disabled(deck: DeckConfiguration):
    rules = GameRules(allow_crossing_quotes=False)
    hands = {p: SuitCounts(spades=3, clubs=2, hearts=3, diamonds=2) for p in ("a", "b", "c", "d")}
    state = make_state(deck=deck, hands=hands, rules=rules)
    act(state, "b", Offer(S, 7))
    assert act(state, "a", Bid(S, 12)).rejection is RejectionReason.NOT_AN_IMPROVEMENT


# ------------------------------------------------------------ clearing quotes


def test_every_quote_in_every_suit_clears_after_a_trade(state: GameState):
    act(state, "alice", Bid(S, 3))
    act(state, "bob", Offer(S, 8))
    act(state, "carol", Bid(C, 4))
    act(state, "dave", Offer(C, 9))

    outcome = act(state, "alice", Buy(S))

    assert outcome.trade is not None
    assert any(isinstance(e, QuotesCleared) for e in outcome.events)
    for suit in Suit:
        assert state.market.best_bid(suit) is None
        assert state.market.best_ask(suit) is None


def test_a_quote_is_stale_only_until_the_next_trade(state: GameState):
    act(state, "alice", Bid(S, 3))
    act(state, "bob", Offer(S, 8))
    act(state, "carol", Buy(S))
    # alice's bid is gone, so an identical bid is legal again rather than a no-improvement.
    assert act(state, "dave", Bid(S, 1)).accepted


# ------------------------------------------------------------------- cancels


def test_cancel_removes_only_the_actors_quotes(state: GameState):
    act(state, "alice", Bid(S, 3))
    act(state, "bob", Offer(S, 8))
    outcome = act(state, "alice", Cancel())
    assert outcome.accepted
    assert all(isinstance(e, QuoteCancelled) for e in outcome.events)
    assert state.market.best_bid(S) is None
    assert state.market.best_ask(S) is not None


def test_cancel_can_target_one_side(state: GameState):
    act(state, "alice", Bid(S, 3))
    act(state, "alice", Offer(S, 8))
    act(state, "alice", Cancel(suit=S, side=Side.BID))
    assert state.market.best_bid(S) is None
    assert state.market.best_ask(S) is not None


def test_cancel_with_nothing_live_is_rejected(state: GameState):
    assert act(state, "alice", Cancel()).rejection is RejectionReason.NOTHING_TO_CANCEL


def test_noop_is_always_accepted(state: GameState):
    outcome = act(state, "alice", NoOp())
    assert outcome.accepted
    assert outcome.events == ()


# --------------------------------------------------------------- bookkeeping


def test_rejections_are_private_to_the_actor(state: GameState):
    act(state, "alice", Buy(S))
    alice = state.observe("alice")
    bob = state.observe("bob")
    assert alice.last_rejection is not None
    assert bob.last_rejection is None
    assert any(e.type == "action_rejected" for e in alice.recent_events)
    assert not any(e.type == "action_rejected" for e in bob.recent_events)


def test_illegal_action_rate_is_tracked(state: GameState):
    act(state, "alice", NoOp())
    act(state, "alice", Buy(S))
    stats = state.stats["alice"]
    assert stats.actions_total == 2
    assert stats.rejections_total == 1
    assert stats.illegal_action_rate == pytest.approx(0.5)


def test_trade_updates_the_tape(state: GameState):
    act(state, "bob", Offer(S, 7))
    act(state, "alice", Buy(S))
    book = state.market.book(S)
    assert (book.last_trade_price, book.trade_count, book.volume) == (7, 1, 1)


def test_events_are_indexed_monotonically(state: GameState):
    act(state, "alice", Bid(S, 3))
    act(state, "bob", Offer(S, 8))
    act(state, "carol", Buy(S))
    indices = [event.event_index for event in state.events]
    assert indices == sorted(indices)
    assert len(set(indices)) == len(indices)


def test_trade_records_aggressor_and_side(state: GameState):
    act(state, "bob", Offer(S, 7))
    trade = act(state, "alice", Buy(S)).trade
    assert isinstance(trade, Trade)
    assert trade.aggressor == "alice"
    assert trade.aggressor_side is Side.BID

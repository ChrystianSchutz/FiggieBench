from __future__ import annotations

from collections import defaultdict
from itertools import product
from math import comb, factorial, prod

import numpy as np
import pytest

from figgiebench.agents.algorithmic.solver import InventorySolver, _marginals, _worlds
from figgiebench.engine.actions import Bid, Buy, NoOp, Offer, Sell, Side
from figgiebench.engine.cards import ALL_DECK_CONFIGURATIONS, Suit, SuitCounts
from figgiebench.engine.config import GameContext, MarketConfig
from figgiebench.engine.events import QuotePosted
from figgiebench.engine.settlement import settle
from figgiebench.engine.state import GameRules, GameState
from figgiebench.inference.posterior import posterior_from_hand


async def _reset(solver: InventorySolver, state: GameState, seed: int = 1) -> None:
    player = solver.agent_id
    await solver.reset(
        GameContext(
            game_id=state.game_id,
            player_id=player,
            seat=state.player_ids.index(player),
            player_ids=state.player_ids,
            rules=state.rules,
            market=MarketConfig(),
            initial_hand=state.hands[player],
            initial_cash=state.cash[player],
            rng_seed=seed,
        )
    )


async def test_constraint_likelihood_matches_analytic_hypergeometric(state):
    solver = InventorySolver("alice")
    await _reset(solver, state)
    hand = state.hands["alice"]
    observer = state.observe("alice")
    prior = posterior_from_hand(hand)
    np.testing.assert_allclose(
        solver.prices(observer).belief.as_array(), prior.goal_probabilities().as_array()
    )
    ask = QuotePosted(1, 0, "bob", Suit.SPADES, Side.ASK, 5)
    await solver.observe(ask)
    conditional = np.zeros(4)
    for deck, p in zip(ALL_DECK_CONFIGURATIONS, prior.probabilities, strict=True):
        unseen = deck.counts.spades - hand.spades
        conditional[deck.goal_suit.order] += p * (1 - comb(30 - unseen, 10) / comb(30, 10))
    np.testing.assert_allclose(
        solver.prices(observer).belief.as_array(), conditional / conditional.sum()
    )
    # Posting the same card again, even at a different price, carries no new inventory evidence.
    await solver.observe(QuotePosted(2, 0, "bob", Suit.SPADES, Side.ASK, 4))
    np.testing.assert_allclose(
        solver.prices(observer).belief.as_array(), conditional / conditional.sum()
    )


async def test_transfer_round_trip_does_not_double_count_cards(state):
    solver = InventorySolver("alice")
    await _reset(solver, state)
    for actor, action in [
        ("bob", Offer(Suit.CLUBS, 4)),
        ("alice", Buy(Suit.CLUBS)),
        ("bob", Bid(Suit.CLUBS, 5)),
        ("alice", Sell(Suit.CLUBS)),
    ]:
        outcome = state.apply_action(actor, action, sim_time_ms=0)
        assert outcome.accepted
        for event in outcome.events:
            await solver.observe(event)
        if isinstance(action, Offer):
            before = solver.prices(state.observe("alice"))
    after = solver.prices(state.observe("alice"))
    np.testing.assert_allclose(before.buy, after.buy)
    np.testing.assert_allclose(before.sell, after.sell)
    assert before.belief == after.belief


def test_complete_evidence_recovers_known_deck(state):
    floors = tuple(tuple(state.hands[p][s] for p in state.player_ids[1:]) for s in Suit)
    worlds = _worlds(state.hands["alice"], floors)
    assert len(worlds) == 1
    scenario = worlds[0]
    assert scenario.suit == state.deck.goal_suit
    assert scenario.goal_size == state.deck.goal_size
    np.testing.assert_array_equal(scenario.mass, [1])


def test_joint_inventory_distribution_against_exhaustive_completion(state):
    # Nine cards per opponent are identified. Enumerate the remaining three
    # slots independently of the solver's packed generating functions.
    suits = list(Suit)
    mine = state.hands["alice"]
    strides = (Suit.SPADES, Suit.CLUBS, Suit.DIAMONDS)
    known = [
        state.hands[p].with_delta(s, -1) for p, s in zip(state.player_ids[1:], strides, strict=True)
    ]
    by_deck = {d.counts.as_tuple(): d for d in ALL_DECK_CONFIGURATIONS}
    expected: dict[tuple[Suit, int, tuple[int, ...]], int] = defaultdict(int)
    for slots in product(suits, repeat=3):
        hands = [h.with_delta(s, 1) for h, s in zip(known, slots, strict=True)]
        counts = tuple(mine[s] + sum(h[s] for h in hands) for s in suits)
        deck = by_deck.get(counts)
        if deck is None:
            continue
        # Each hand histogram is as likely as the number of ways to choose
        # cards for that hand from the distinct cards left in the deck.
        weight = prod(
            factorial(deck.counts[s]) // prod(factorial(h[s]) for h in [mine, *hands])
            for s in suits
        )
        key = deck.goal_suit, deck.goal_size, tuple(h[deck.goal_suit] for h in hands)
        expected[key] += weight
    floors = tuple(tuple(h[s] for h in known) for s in suits)
    actual = {
        (w.suit, w.goal_size, tuple(row)): mass
        for w in _worlds(mine, floors)
        for row, mass in zip(w.holdings, w.mass, strict=True)
        if mass > 0
    }
    assert actual.keys() == expected.keys()
    total = sum(expected.values())
    for key, weight in expected.items():
        assert actual[key] == pytest.approx(weight / total)


def test_majority_transfer_values_match_engine_settlement():
    players = ("a", "b", "c", "d")
    rules = GameRules()
    for seat in range(4):
        others = [p for i, p in enumerate(players) if i != seat]
        for counts in [(3, 3, 3, 1), (4, 4, 2, 0), (3, 4, 3, 0), (2, 2, 3, 3)]:
            cards = dict(zip(players, counts, strict=True))
            me = players[seat]

            def chips(inventory: dict[str, int], player: str = me) -> int:
                hands = {p: SuitCounts(clubs=n) for p, n in inventory.items()}
                return (
                    settle(
                        goal_suit=Suit.CLUBS,
                        goal_size=10,
                        hands=hands,
                        player_ids=players,
                        rules=rules,
                    )
                    .for_player(player)
                    .pot_total
                )

            base = chips(cards)
            buys, sells = _marginals(
                cards[me],
                np.array([[cards[p] for p in others]]),
                rules.majority_bonus(10),
                seat,
                rules.card_payout,
                majority_weight=1,
            )
            for j, other in enumerate(others):
                if cards[other]:
                    new = {**cards, me: cards[me] + 1, other: cards[other] - 1}
                    assert buys[0, j] == chips(new) - base
                if cards[me]:
                    new = {**cards, me: cards[me] - 1, other: cards[other] + 1}
                    assert sells[0, j] == base - chips(new)


async def test_taker_only_keeps_cash_with_no_liquidity_and_takes_large_bid(state):
    solver = InventorySolver("alice", quote_weight=0)
    await _reset(solver, state)
    assert isinstance((await solver.act(state.observe("alice"))).action, NoOp)
    state.apply_action("bob", Bid(Suit.SPADES, 250), sim_time_ms=0)
    decision = await solver.act(state.observe("alice"))
    assert decision.action == Sell(Suit.SPADES)
    assert state.apply_action("alice", decision.action, sim_time_ms=1).accepted


@pytest.mark.parametrize("value", [-1.0, float("nan"), float("inf")])
def test_invalid_policy_weights(value):
    with pytest.raises(ValueError, match="weights"):
        InventorySolver("alice", quote_weight=value)

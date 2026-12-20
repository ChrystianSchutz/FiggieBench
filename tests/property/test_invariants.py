"""Property-based invariants of the simulation.

Figgie is a closed economy: cards are conserved, chips are conserved, and the pot is
redistributed exactly. Any violation is a bug in the engine rather than an unusual
game, so these are stated as properties over arbitrary agent mixes and seeds instead of
hand-picked scenarios.
"""

from __future__ import annotations

import asyncio

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from figgiebench.agents import build_agent
from figgiebench.agents.replay import replay_game
from figgiebench.engine.cards import ALL_DECK_CONFIGURATIONS, DECK_SIZE, Suit, SuitCounts
from figgiebench.engine.config import GameConfig, MarketConfig, Scheduler
from figgiebench.engine.deal import deal_round
from figgiebench.engine.game import GameEngine
from figgiebench.engine.rng import SeedStreams
from figgiebench.engine.settlement import settle
from figgiebench.engine.state import GameRules
from figgiebench.inference.posterior import ImpossibleEvidenceError, posterior_from_counts

AGENT_KINDS = [
    "random",
    "noise",
    "seller",
    "spread",
    "pickoff",
    "tilt",
    "fundamentalist",
    "bottom_feeder",
    "hoarder",
    "chartist",
]

SLOW_SETTINGS = settings(
    max_examples=25,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
)


def run_game(seed: int, kinds: list[str], *, max_decisions: int = 120, scheduler=Scheduler.POISSON):
    """Play one round with the requested agent mix."""
    agents = [build_agent(f"{kind}_{i}", kind) for i, kind in enumerate(kinds)]
    config = GameConfig(market=MarketConfig(scheduler=scheduler, max_decisions=max_decisions))
    engine = GameEngine(game_id=f"g{seed}", seed=seed, agents=agents, config=config)
    return asyncio.run(engine.run())


# ------------------------------------------------------------------- dealing


@given(seed=st.integers(min_value=0, max_value=2**31 - 1))
@settings(max_examples=200, deadline=None)
def test_a_deal_always_uses_the_whole_deck(seed: int):
    deal = deal_round(SeedStreams(seed).generator("deal"))
    assert len(deal.hands) == 4
    assert all(hand.total == 10 for hand in deal.hands)
    total = SuitCounts()
    for hand in deal.hands:
        total = total + hand
    assert total == deal.configuration.counts
    assert total.total == DECK_SIZE


@given(seed=st.integers(min_value=0, max_value=2**31 - 1))
@settings(max_examples=100, deadline=None)
def test_dealing_is_a_function_of_the_seed(seed: int):
    first = deal_round(SeedStreams(seed).generator("deal"))
    second = deal_round(SeedStreams(seed).generator("deal"))
    assert first == second


# ------------------------------------------------------------------ posterior


@given(
    counts=st.lists(st.integers(min_value=0, max_value=8), min_size=4, max_size=4),
)
@settings(max_examples=300, deadline=None)
def test_posterior_is_a_distribution_whenever_the_evidence_is_possible(counts: list[int]):
    observed = SuitCounts.from_tuple(tuple(counts))  # type: ignore[arg-type]
    try:
        posterior = posterior_from_counts(observed)
    except ImpossibleEvidenceError:
        assert all(any(observed[s] > c.counts[s] for s in Suit) for c in ALL_DECK_CONFIGURATIONS)
        return
    assert sum(posterior.probabilities) == pytest.approx(1.0)
    assert all(p >= 0 for p in posterior.probabilities)
    assert sum(posterior.goal_probabilities().as_dict().values()) == pytest.approx(1.0)


# ---------------------------------------------------------------- settlement


@given(
    goal_size=st.sampled_from([8, 10]),
    split=st.lists(st.integers(min_value=0, max_value=10), min_size=4, max_size=4),
)
@settings(max_examples=300, deadline=None)
def test_settlement_always_distributes_exactly_the_pot(goal_size: int, split: list[int]):
    total = sum(split)
    if total == 0:
        return
    scaled = [value * goal_size // total for value in split]
    scaled[0] += goal_size - sum(scaled)
    if any(value < 0 or value > 10 for value in scaled):
        return
    players = ("p0", "p1", "p2", "p3")
    hands = {
        player: SuitCounts(clubs=goal, spades=10 - goal)
        for player, goal in zip(players, scaled, strict=True)
    }
    settlement = settle(
        goal_suit=Suit.CLUBS,
        goal_size=goal_size,
        hands=hands,
        player_ids=players,
        rules=GameRules(),
    )
    assert settlement.distributed == GameRules().pot
    assert all(row.majority_share >= 0 for row in settlement.per_player)


# --------------------------------------------------------------------- games


@given(
    seed=st.integers(min_value=0, max_value=10_000),
    kinds=st.lists(st.sampled_from(AGENT_KINDS), min_size=4, max_size=4),
)
@SLOW_SETTINGS
def test_a_game_conserves_cards_and_chips(seed: int, kinds: list[str]):
    result = run_game(seed, kinds)
    rules = GameRules()

    assert sum(outcome.final_hand.total for outcome in result.outcomes) == DECK_SIZE
    assert all(outcome.final_hand[suit] >= 0 for outcome in result.outcomes for suit in Suit)

    dealt = SuitCounts()
    for outcome in result.outcomes:
        dealt = dealt + outcome.final_hand
    assert dealt == result.deal.configuration.counts

    cash_after_trading = sum(outcome.final_cash for outcome in result.outcomes)
    assert cash_after_trading == (rules.starting_cash - rules.ante) * rules.num_players

    total_wealth = sum(outcome.final_wealth for outcome in result.outcomes)
    assert total_wealth == rules.starting_cash * rules.num_players
    assert sum(outcome.net_profit for outcome in result.outcomes) == 0


@given(
    seed=st.integers(min_value=0, max_value=10_000),
    kinds=st.lists(st.sampled_from(AGENT_KINDS), min_size=4, max_size=4),
)
@SLOW_SETTINGS
def test_the_same_seed_produces_the_same_game(seed: int, kinds: list[str]):
    first = run_game(seed, kinds)
    second = run_game(seed, kinds)
    assert first.deal == second.deal
    assert [d.requested_action for d in first.decisions] == [
        d.requested_action for d in second.decisions
    ]
    assert [o.final_wealth for o in first.outcomes] == [o.final_wealth for o in second.outcomes]


@given(
    seed=st.integers(min_value=0, max_value=10_000),
    kinds=st.lists(st.sampled_from(AGENT_KINDS), min_size=4, max_size=4),
)
@SLOW_SETTINGS
def test_a_recorded_game_replays_exactly(seed: int, kinds: list[str]):
    result = run_game(seed, kinds)
    replayed = asyncio.run(replay_game(result, verify=True))
    assert [o.final_wealth for o in replayed.outcomes] == [o.final_wealth for o in result.outcomes]


@given(
    seed=st.integers(min_value=0, max_value=10_000),
    kinds=st.lists(st.sampled_from(AGENT_KINDS), min_size=4, max_size=4),
)
@SLOW_SETTINGS
def test_no_agent_ever_spends_money_it_does_not_have(seed: int, kinds: list[str]):
    result = run_game(seed, kinds)
    assert all(outcome.final_cash >= 0 for outcome in result.outcomes)


@given(seed=st.integers(min_value=0, max_value=10_000))
@SLOW_SETTINGS
def test_round_robin_gives_every_seat_the_same_number_of_decisions(seed: int):
    result = run_game(
        seed,
        ["fundamentalist", "noise", "spread", "seller"],
        max_decisions=80,
        scheduler=Scheduler.ROUND_ROBIN,
    )
    counts = [
        sum(1 for d in result.decisions if d.player_id == outcome.player_id)
        for outcome in result.outcomes
    ]
    assert max(counts) - min(counts) <= 1

"""Paired seat rotation.

Figgie hands are wildly unequal: being dealt seven of one suit is worth far more than
the strategy differences the benchmark is trying to measure. Comparing models on
independently dealt games therefore needs an enormous sample to say anything.

Seat rotation removes that variance by construction. Every deal is played once per
rotation, so each agent holds each of the four hands exactly once against the same
opponents and the same underlying cards. Averaging over a rotation block cancels the
deal, leaving only the difference in play. The evaluation layer then resamples whole
blocks, never individual games, because games within a block are not independent.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from figgiebench.engine.deal import Deal, deal_round
from figgiebench.engine.rng import SeedStreams
from figgiebench.engine.state import GameRules

__all__ = ["GamePlan", "build_plan", "rotate"]


def rotate(items: Sequence[str], offset: int) -> tuple[str, ...]:
    """Rotate a seating order left by ``offset`` places."""
    if not items:
        return ()
    shift = offset % len(items)
    return tuple(items[shift:]) + tuple(items[:shift])


@dataclass(frozen=True, slots=True)
class GamePlan:
    """One scheduled game.

    Attributes:
        game_id: Unique identifier, encoding population, deal and rotation.
        population: Which opponent mix this game belongs to.
        deal_index: Index of the underlying deal within the run.
        deal_seed: Seed that produced the deal; identical across a rotation block.
        rotation: Which seating rotation this is.
        seating: Agent ids in seat order.
        deal: The pre-computed deal, shared by every game in the block.
        block_id: Identifier of the rotation block, the unit of bootstrap resampling.
    """

    game_id: str
    population: str
    deal_index: int
    deal_seed: int
    rotation: int
    seating: tuple[str, ...]
    deal: Deal
    block_id: str


def build_plan(
    *,
    populations: Sequence[tuple[str, Sequence[str]]],
    deals: int,
    seed_start: int,
    rules: GameRules,
    seat_rotation: bool = True,
    deal_indices: Mapping[str, Sequence[int]] | None = None,
) -> list[GamePlan]:
    """Enumerate every game in a run.

    The deal is computed once per ``(population, deal_index)`` and reused across the
    rotation block, so the cards are held fixed while the seating changes. The engine
    seed is also held fixed across the block, which keeps the decision schedule
    identical and isolates the effect of who sat where.
    """
    plans: list[GamePlan] = []
    for population_name, agents in populations:
        indices = (
            deal_indices[population_name]
            if deal_indices is not None and population_name in deal_indices
            else range(deals)
        )
        if (
            not indices
            or len(set(indices)) != len(indices)
            or any(not 0 <= index < deals for index in indices)
        ):
            msg = "deal indices must be unique and within the declared seed range"
            raise ValueError(msg)
        for deal_index in sorted(indices):
            deal_seed = seed_start + deal_index
            deal = _deal_for(deal_seed, rules)
            block_id = f"{population_name}:{deal_index}"
            rotations = len(agents) if seat_rotation else 1
            for rotation in range(rotations):
                plans.append(
                    GamePlan(
                        game_id=f"{population_name}-d{deal_index:05d}-r{rotation}",
                        population=population_name,
                        deal_index=deal_index,
                        deal_seed=deal_seed,
                        rotation=rotation,
                        seating=rotate(list(agents), rotation),
                        deal=deal,
                        block_id=block_id,
                    )
                )
    return plans


def _deal_for(deal_seed: int, rules: GameRules) -> Deal:
    """Deal the cards for one seed, independently of who will play them."""
    generator: np.random.Generator = SeedStreams(deal_seed).generator("deal")
    return deal_round(generator, num_players=rules.num_players, hand_size=rules.hand_size)


def iter_blocks(plans: Sequence[GamePlan]) -> Iterator[tuple[str, list[GamePlan]]]:
    """Group a plan into rotation blocks, in plan order."""
    current: list[GamePlan] = []
    current_id: str | None = None
    for plan in plans:
        if plan.block_id != current_id:
            if current_id is not None:
                yield current_id, current
            current_id, current = plan.block_id, []
        current.append(plan)
    if current_id is not None:
        yield current_id, current

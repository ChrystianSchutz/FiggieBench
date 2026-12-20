"""Run the pinned RasmusCodes Shark policy on a FiggieBench public observation.

Install the optional source with python -m figgiebench.shark_source. Importing
this adapter performs no network access. Each game starts a fresh upstream bot.
"""

from __future__ import annotations

import os
import sys
from functools import lru_cache
from pathlib import Path
from threading import Lock
from types import ModuleType
from typing import Any, ClassVar, Never

from figgiebench.agents.algorithmic.shark_presets import OVERRIDES, shark_parameters
from figgiebench.agents.base import BaseAgent, Decision
from figgiebench.agents.registry import register_agent
from figgiebench.engine.actions import Action, Bid, Buy, Cancel, NoOp, Offer, Sell, Side
from figgiebench.engine.cards import Suit
from figgiebench.engine.config import GameContext
from figgiebench.engine.events import PublicEvent, QuotePosted, Trade
from figgiebench.engine.state import Observation
from figgiebench.inference.belief import BeliefState
from figgiebench.shark_source import BLOBS, COMMIT, SOURCE_DIR, source_directory, verify_blob

__all__ = ["BLOBS", "COMMIT", "SOURCE_DIR", "ExternalShark", "load_upstream", "verify_blob"]

_SUITS = tuple(Suit)
_TICKS = 240
_IMPORT_LOCK = Lock()


def load_upstream() -> tuple[ModuleType, ModuleType]:
    """Verify the selected source once per process and directory before enabling it."""
    with _IMPORT_LOCK:
        return _load_verified(source_directory(), os.getpid())


@lru_cache(maxsize=4)
def _load_verified(directory: Path, process_id: int) -> tuple[ModuleType, ModuleType]:
    """Execute the exact verified bytes, independently of bytecode in the external cache."""
    sources = {}
    try:
        for path in BLOBS:
            data = (directory / path).read_bytes()
            verify_blob(path, data)
            sources[path] = data
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"Pinned Shark source missing in {directory}. Run python -m figgiebench.shark_source."
        ) from exc
    name = f"_figgiebench_shark_{COMMIT}"
    if name in sys.modules and getattr(sys.modules[name], "_verified_pid", None) == process_id:
        return sys.modules[f"{name}.engine"], sys.modules[f"{name}.shark"]
    package = ModuleType(name)
    package.__path__ = []
    sys.modules[name] = package
    # The pinned sources import each other in this dependency order.
    for short in ("engine", "model", "patterns", "bots", "shark"):
        path = f"figgie/{short}.py"
        module = ModuleType(f"{name}.{short}")
        module.__package__ = name
        module.__file__ = str(directory / path)
        sys.modules[module.__name__] = module
        setattr(package, short, module)
        code = compile(sources[path], module.__file__, "exec", dont_inherit=True)
        exec(code, module.__dict__)  # noqa: S102 - bytes checked against the pinned Git blob
    package.__dict__["_verified_pid"] = process_id
    return sys.modules[f"{name}.engine"], sys.modules[f"{name}.shark"]


class _Submit(Exception):  # noqa: N818 - first action is a control transfer
    """Return control to the engine at the first submitted exchange operation."""

    def __init__(self, action: Action) -> None:
        super().__init__()
        self.action = action


class _Market:
    """Public book and one-order execution surface consumed by upstream SharkBot."""

    def __init__(self, observation: Observation, tick: int, engine: ModuleType) -> None:
        self._obs = observation
        self._quote = engine.Quote
        self.tick = tick
        self.me = observation.seat
        self.hand = observation.hand.as_tuple()
        self.cash = observation.cash

    def best_bid(self, suit: int) -> Any:  # noqa: ANN401 - third-party NamedTuple or None
        """Expose the standing best bid using upstream seat numbers."""
        book = self._obs.quote_view(_SUITS[suit])
        if book.bid is None or book.bid_owner is None:
            return None
        return self._quote(book.bid, self._obs.player_ids.index(book.bid_owner))

    def best_offer(self, suit: int) -> Any:  # noqa: ANN401 - third-party NamedTuple or None
        """Expose the standing best offer using upstream seat numbers."""
        book = self._obs.quote_view(_SUITS[suit])
        if book.ask is None or book.ask_owner is None:
            return None
        return self._quote(book.ask, self._obs.player_ids.index(book.ask_owner))

    def bid(self, suit: int, price: int) -> Never:
        """Submit the first bid."""
        raise _Submit(Bid(_SUITS[suit], price))

    def offer(self, suit: int, price: int) -> Never:
        """Submit the first offer."""
        raise _Submit(Offer(_SUITS[suit], price))

    def buy(self, suit: int, max_price: int) -> Never:
        """Lift the observed offer if the upstream limit permits."""
        ask = self._obs.quote_view(_SUITS[suit]).ask
        raise _Submit(Buy(_SUITS[suit]) if ask is not None and ask <= max_price else NoOp())

    def sell(self, suit: int, min_price: int) -> Never:
        """Hit the observed bid if the upstream limit permits."""
        bid = self._obs.quote_view(_SUITS[suit]).bid
        raise _Submit(Sell(_SUITS[suit]) if bid is not None and bid >= min_price else NoOp())

    def cancel_bid(self, suit: int) -> Never:
        """Cancel only the selected suit's bid."""
        raise _Submit(Cancel(_SUITS[suit], Side.BID))

    def cancel_offer(self, suit: int) -> Never:
        """Cancel only the selected suit's offer."""
        raise _Submit(Cancel(_SUITS[suit], Side.ASK))


@register_agent("external_shark")
class ExternalShark(BaseAgent):
    """Upstream simulator or live preset under a fixed one-operation decision budget."""

    kind: ClassVar[str] = "external_shark"

    def __init__(self, agent_id: str, *, preset: str = "shark") -> None:
        super().__init__(agent_id)
        if preset not in {"shark", "sharklive", *OVERRIDES}:
            raise ValueError("Expected upstream preset shark or sharklive")
        self.preset = preset

    def params(self) -> dict[str, object]:
        """Record the upstream source and public interface treatment."""
        return {"preset": self.preset, "upstream_commit": COMMIT, "max_orders_per_turn": 1}

    async def reset(self, context: GameContext) -> None:
        """Set up the upstream agent with only this seat's private information."""
        await super().reset(context)
        if (context.rules.num_players, context.rules.ante, context.rules.card_payout) != (
            4,
            50,
            10,
        ):
            raise ValueError("External Shark challenge requires standard four-seat payouts")
        self._engine, policy = load_upstream()
        self._bot = policy.SharkBot(**shark_parameters(self.preset, policy.SHARK_LIVE))
        self._seats = {p: i for i, p in enumerate(context.player_ids)}
        rules = self._engine.Rules(
            n_players=4, ticks=_TICKS, starting_cash=context.rules.starting_cash, max_ops_per_turn=1
        )
        self._bot.on_start(
            self._engine.GameInfo(
                context.seat,
                context.initial_hand.as_tuple(),
                rules,
                context.player_ids,
                context.rng_seed,
            )
        )

    def _tick(self, ms: int) -> int:
        return min(_TICKS - 1, ms * _TICKS // max(1, self.context.rules.duration_ms))

    async def observe(self, event: PublicEvent) -> None:
        """Forward accepted quotes and trades with the observer's public seat mapping."""
        if isinstance(event, QuotePosted):
            self._bot.on_quote(
                self._engine.QuoteEvent(
                    self._tick(event.sim_time_ms),
                    event.suit.order,
                    event.side is Side.BID,
                    event.price,
                    self._seats[event.actor],
                )
            )
        elif isinstance(event, Trade):
            self._bot.on_trade(
                self._engine.Trade(
                    self._tick(event.sim_time_ms),
                    event.suit.order,
                    event.price,
                    self._seats[event.buyer],
                    self._seats[event.seller],
                    self._seats[event.aggressor],
                )
            )

    async def act(self, observation: Observation) -> Decision:
        """Take the upstream bot's first submitted order from this observation."""
        market = _Market(observation, self._tick(observation.sim_time_ms), self._engine)
        try:
            self._bot.act(market)
        except _Submit as sent:
            action: Action = sent.action
        else:
            action = NoOp()
        p = self._bot.beliefs.p_goal()
        belief, _ = BeliefState.coerce({s: p[s.order] for s in Suit})
        return Decision(action=action, belief=belief)

"""The model-backed agent.

The engine cannot tell this apart from a heuristic: it receives the same observation
and returns the same :class:`Decision`. Everything specific to language models --
serialising the state, enforcing a response schema, parsing what actually comes back,
recording tokens and cost, and converting failure into a recorded pass rather than a
crash -- is contained here.

Three properties matter for the benchmark's integrity and are enforced rather than
hoped for:

*No semantic retries.* A response that parsed is used, whatever it decided. Only
transport failures are retried, by the provider client, with the same prompt.

*No silent repair.* Every coercion the parser applied is stored with the decision, and
an unparseable response becomes a pass with a recorded failure -- never a guessed
action.

*No hidden state.* Apart from the optional notebook on the memory track, the agent
carries nothing between decisions. Two runs of the same seed send the same prompts.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, ClassVar

import orjson

from figgiebench.agents.base import BaseAgent
from figgiebench.agents.llm.lexicon import Lexicon
from figgiebench.agents.llm.menu import MENU_VERSION, build_action_menu
from figgiebench.agents.llm.prompts import Track, build_system_prompt, prompt_hash, track_spec
from figgiebench.agents.llm.schema import decision_schema, parse_decision
from figgiebench.agents.registry import register_agent
from figgiebench.engine.actions import NoOp, RejectionReason
from figgiebench.engine.agent import Decision
from figgiebench.engine.cards import Suit
from figgiebench.engine.config import GameContext
from figgiebench.engine.state import Observation
from figgiebench.engine.view import observation_payload
from figgiebench.inference.belief import BeliefState
from figgiebench.inference.posterior import posterior_from_counts
from figgiebench.inference.valuation import ReferenceValuation
from figgiebench.providers.base import LLMClient, LLMRequest, LLMResponse
from figgiebench.telemetry.journal import CallJournal
from figgiebench.telemetry.usage import CallOutcome, TokenUsage

if TYPE_CHECKING:  # the agent layer must not depend on the runner at runtime
    from figgiebench.runner.budget import BudgetGuard

__all__ = ["BeliefMode", "LLMAgent"]

_VALUATION = ReferenceValuation()
_NOTES_LIMIT = 600
_FATAL_OUTCOMES = {
    CallOutcome.ACCOUNT_LIMITED: "provider account limit",
    CallOutcome.UNAVAILABLE_MODEL: "model unavailable",
}


class BeliefMode:
    """When to ask the model for a goal-suit distribution.

    Attributes:
        ALWAYS: Every decision. Densest calibration data, highest token cost.
        CHECKPOINTS: Only when the round crosses a configured fraction of its length.
        NEVER: Not at all; the model is scored on P&L only.
    """

    ALWAYS = "always"
    CHECKPOINTS = "checkpoints"
    NEVER = "never"


@register_agent("llm")
class LLMAgent(BaseAgent):
    """A language model playing Figgie through a structured-output contract."""

    kind: ClassVar[str] = "llm"

    def __init__(
        self,
        agent_id: str,
        *,
        client: LLMClient,
        track: str = Track.RULES_ONLY.value,
        max_output_tokens: int = 700,
        temperature: float | None = 0.0,
        top_p: float | None = None,
        reasoning_effort: str | None = None,
        belief_mode: str = BeliefMode.ALWAYS,
        belief_checkpoints: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 0.95),
        event_window: int = 12,
        budget: BudgetGuard | None = None,
        call_journal: CallJournal | None = None,
        max_input_bytes: int = 50_000,
        action_menu: str | None = None,
    ) -> None:
        """Create a model-backed agent.

        Args:
            agent_id: Player id and result-table label.
            client: Provider client; shared across games in a run.
            track: Benchmark track name; see :class:`~figgiebench.agents.llm.prompts.Track`.
            max_output_tokens: Output cap per decision.
            temperature: Sampling temperature. Ignored by providers that reject it.
            top_p: Nucleus sampling parameter.
            reasoning_effort: Provider-native reasoning budget; the knob the
                reasoning-budget experiment sweeps.
            belief_mode: When to request a stated belief.
            belief_checkpoints: Round fractions at which to ask, under
                ``BeliefMode.CHECKPOINTS``.
            event_window: Recent events included in each observation. Bounded so token
                usage does not depend on how busy the market happened to be.
            budget: Shared spend guard; when exhausted the agent passes without calling.
            call_journal: Durable requests and responses, independent of game completion.
            max_input_bytes: Conservative input-size bound for admission and cost reservations.
            action_menu: Optional finite menu, required by typed decision providers.
        """
        super().__init__(agent_id)
        self.client = client
        self.spec = track_spec(track)
        self.max_output_tokens = max_output_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.reasoning_effort = reasoning_effort
        self.belief_mode = belief_mode
        self.belief_checkpoints = tuple(sorted(belief_checkpoints))
        self.event_window = event_window
        self.budget = budget
        self.call_journal = call_journal
        self.max_input_bytes = max_input_bytes
        if action_menu not in {None, MENU_VERSION}:
            msg = "unknown action-menu version"
            raise ValueError(msg)
        self.action_menu = action_menu
        self._notes: str | None = None
        self._belief: BeliefState | None = None
        self._checkpoints_done: set[float] = set()

    @property
    def lexicon(self) -> Lexicon:
        """Naming scheme this agent is addressed in."""
        return self.spec.lexicon

    @property
    def system_prompt(self) -> str:
        """The composed system prompt for this agent's track."""
        return build_system_prompt(self.spec.track)

    async def reset(self, context: GameContext) -> None:
        """Clear per-round state. Nothing carries between games."""
        await super().reset(context)
        self._notes = None
        self._belief = None
        self._checkpoints_done = set()

    async def belief(self) -> BeliefState | None:
        """The most recent belief the model stated."""
        return self._belief

    # ------------------------------------------------------------------- act

    async def act(self, observation: Observation) -> Decision:
        """Ask the model for one decision."""
        if self.budget is not None:
            refused = await self.budget.reserve()
            if refused is not None:
                # The seat did not play this decision. The runner aborts the game at the
                # next opportunity and the analysis excludes it, because the remaining
                # seats kept trading against a player that could only pass.
                return Decision(
                    action=NoOp(),
                    failure=f"budget exhausted: {refused}",
                    metadata={"skipped": True, "failure_kind": "budget_exhausted"},
                )

        want_belief = self._wants_belief(observation)
        schema = decision_schema(
            self.lexicon,
            include_belief=want_belief,
            include_notes=self.spec.include_notes,
        )
        user = orjson.dumps(self._payload(observation), option=orjson.OPT_INDENT_2).decode()
        request = LLMRequest(
            system=self.system_prompt,
            user=user,
            schema=schema,
            schema_name="figgie_decision",
            max_output_tokens=self.max_output_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
            reasoning_effort=self.reasoning_effort,
        )
        if (
            len(request.system.encode())
            + len(request.user.encode())
            + len(orjson.dumps(request.schema))
            > self.max_input_bytes
        ):
            if self.budget is not None:
                await self.budget.release()
                await self.budget.abort("model request exceeds the reserved input-size bound")
            return Decision(
                action=NoOp(),
                failure="input size exceeds reserved bound",
                metadata={"skipped": True, "failure_kind": "input_budget"},
            )

        response, call_id = await self._query(request)

        metadata: dict[str, Any] = {
            "track": self.spec.track.value,
            "lexicon": self.lexicon.name,
            "prompt_version_hash": prompt_hash(self.spec.track)[:16],
            "call_outcome": response.usage.outcome.value,
            "finish_reason": response.finish_reason,
            "belief_requested": want_belief,
            "call_id": call_id,
            "provider_response": response.metadata,
        }

        if response.usage.outcome.is_failure and not response.text:
            return Decision(
                action=NoOp(),
                usage=response.usage,
                raw_response=None,
                failure=f"{response.usage.outcome.value}: {response.finish_reason}",
                metadata={**metadata, "failure_kind": response.usage.outcome.value},
            )

        parsed = parse_decision(lexicon=self.lexicon, text=response.text, payload=response.payload)
        metadata["coercions"] = list(parsed.coercions)
        if parsed.belief is not None:
            self._belief = parsed.belief
        if self.spec.include_notes and parsed.notes is not None:
            self._notes = parsed.notes[:_NOTES_LIMIT]

        if not parsed.ok:
            return Decision(
                action=NoOp(),
                belief=parsed.belief,
                usage=_as_parse_failure(response.usage),
                raw_response=response.text,
                failure=f"malformed response: {parsed.error}",
                metadata={
                    **metadata,
                    "failure_kind": RejectionReason.MALFORMED_ACTION.value,
                },
            )

        return Decision(
            action=parsed.action,
            belief=parsed.belief,
            usage=response.usage,
            raw_response=response.text,
            metadata=metadata,
        )

    # -------------------------------------------------------------- payload

    async def _query(self, request: LLMRequest) -> tuple[LLMResponse, str | None]:
        """Persist the call lifecycle, including uncertain billing on cancellation."""
        call_id = (
            self.call_journal.call_started(
                self.context.game_id, self.agent_id, request, self.client.describe()
            )
            if self.call_journal is not None
            else None
        )
        try:
            response = await self.client.complete(request)
        except BaseException as exc:
            if self.call_journal is not None and call_id is not None:
                self.call_journal.call_finished(call_id, None, type(exc).__name__)
            if self.budget is not None:
                await self.budget.record_call(
                    TokenUsage(cost_usd=None, outcome=CallOutcome.PROVIDER_ERROR),
                    source=self.client.model,
                )
            raise
        if self.call_journal is not None and call_id is not None:
            self.call_journal.call_finished(call_id, response)
        if self.budget is not None:
            await self.budget.record_call(
                response.usage,
                source=self.client.model,
                known_cost_usd=float(response.metadata.get("known_final_attempt_cost_usd") or 0),
            )
            if response.usage.outcome in _FATAL_OUTCOMES:
                await self.budget.abort(
                    f"{_FATAL_OUTCOMES[response.usage.outcome]} ({self.client.model}): "
                    f"{response.finish_reason}"
                )
        return response, call_id

    def _wants_belief(self, observation: Observation) -> bool:
        """Decide whether this decision should carry a stated belief."""
        if self.belief_mode == BeliefMode.NEVER:
            return False
        if self.belief_mode == BeliefMode.ALWAYS:
            return True
        elapsed = observation.elapsed_fraction
        due = [
            c for c in self.belief_checkpoints if c <= elapsed and c not in self._checkpoints_done
        ]
        if not due:
            return False
        self._checkpoints_done.update(due)
        return True

    def _payload(self, observation: Observation) -> dict[str, Any]:
        """Build the model-facing observation."""
        payload = observation_payload(observation, event_limit=self.event_window)
        payload = _relabel(payload, self.lexicon)
        if self.action_menu:
            payload["candidate_actions"] = build_action_menu(observation, self.lexicon)
        if self.spec.include_computed:
            payload["analysis"] = self._analysis(observation)
        if self.spec.include_notes:
            payload["your_notes"] = self._notes
        return payload

    def _analysis(self, observation: Observation) -> dict[str, Any]:
        """Exact posterior and per-suit values, for the assisted track."""
        posterior = posterior_from_counts(self.context.initial_hand)
        beliefs = posterior.goal_probabilities()
        opponent_sizes = tuple(
            count
            for player_id, count in observation.card_counts.items()
            if player_id != observation.player_id
        )
        valuations = _VALUATION.evaluate(
            posterior,
            observation.hand,
            rules=observation.rules,
            opponent_hand_sizes=opponent_sizes,
        )
        label = self.lexicon.label
        return {
            "p_goal": {label(suit): round(float(beliefs[suit]), 4) for suit in Suit},
            "values": {
                label(suit): {
                    "ev_buy": round(float(valuations[suit].ev_buy), 2),
                    "ev_sell": round(float(valuations[suit].ev_sell), 2),
                    "p_majority": round(float(valuations[suit].p_majority), 4),
                }
                for suit in Suit
            },
        }

    def params(self) -> dict[str, Any]:
        """Configuration recorded in the run manifest."""
        return {
            "track": self.spec.track.value,
            "lexicon": self.lexicon.name,
            "max_output_tokens": self.max_output_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "reasoning_effort": self.reasoning_effort,
            "belief_mode": self.belief_mode,
            "belief_checkpoints": list(self.belief_checkpoints),
            "event_window": self.event_window,
            "action_menu": self.action_menu,
            "prompt_sha256": prompt_hash(self.spec.track),
            "provider": self.client.describe(),
        }


def _relabel(payload: dict[str, Any], lexicon: Lexicon) -> dict[str, Any]:
    """Rewrite suit names into the lexicon's labels, keys and event text alike."""
    if lexicon.name == "standard":
        return payload
    mapping = {suit.value: lexicon.label(suit) for suit in Suit}
    pattern = re.compile(r"\b(" + "|".join(mapping) + r")\b")

    def rewrite(value: Any) -> Any:  # noqa: ANN401 - walks arbitrary JSON
        if isinstance(value, dict):
            return {mapping.get(key, key): rewrite(item) for key, item in value.items()}
        if isinstance(value, list):
            return [rewrite(item) for item in value]
        if isinstance(value, str):
            return pattern.sub(lambda match: mapping[match.group()], value)
        return value

    rewritten: dict[str, Any] = rewrite(payload)
    return rewritten


def _as_parse_failure(usage: TokenUsage) -> TokenUsage:
    """Record parse failure without hiding an earlier provider failure.

    A length-truncated response can contain partial text.  Parsing that fragment will
    naturally fail, but the root cause is still truncation rather than malformed JSON.
    Only otherwise-successful calls are reclassified as malformed.
    """
    return TokenUsage(
        input_tokens=usage.input_tokens,
        cached_input_tokens=usage.cached_input_tokens,
        cache_write_tokens=usage.cache_write_tokens,
        output_tokens=usage.output_tokens,
        reasoning_tokens=usage.reasoning_tokens,
        latency_ms=usage.latency_ms,
        cost_usd=usage.cost_usd,
        outcome=(CallOutcome.MALFORMED_JSON if not usage.outcome.is_failure else usage.outcome),
        attempts=usage.attempts,
    )

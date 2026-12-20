"""Building agents from configuration.

Agents carry per-round state, so a fresh instance is built for every game. Provider
clients are the opposite: they hold connection pools and shared budget accounting, so
one is created per distinct model configuration and reused across the whole run.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from figgiebench.agents.registry import build_agent
from figgiebench.engine.agent import Agent
from figgiebench.runner.budget import BudgetGuard
from figgiebench.runner.config import AgentSpec
from figgiebench.telemetry.hashing import sha256_of
from figgiebench.telemetry.journal import CallJournal

if TYPE_CHECKING:
    from figgiebench.providers.base import LLMClient

__all__ = ["AgentBuilder"]

LLM_AGENT_TYPE = "llm"
"""Config ``type`` that routes an agent through the model harness."""


class AgentBuilder:
    """Turns :class:`AgentSpec` entries into fresh agents, sharing provider clients."""

    def __init__(
        self,
        specs: Mapping[str, AgentSpec],
        *,
        budget: BudgetGuard | None = None,
        call_journal: CallJournal | None = None,
    ) -> None:
        self._specs = dict(specs)
        self._budget = budget
        self.call_journal = call_journal
        self._clients: dict[str, LLMClient] = {}

    @property
    def clients(self) -> Mapping[str, LLMClient]:
        """Provider clients created so far, keyed by model-configuration hash."""
        return self._clients

    def build(self, agent_id: str) -> Agent:
        """Construct a fresh agent for one seat.

        Raises:
            KeyError: If ``agent_id`` is not declared in the config.
        """
        spec = self._specs[agent_id]
        if spec.type != LLM_AGENT_TYPE:
            return build_agent(agent_id, spec.type, spec.params)
        return self._build_llm(spec)

    def _build_llm(self, spec: AgentSpec) -> Agent:
        """Build a model-backed agent against a shared provider client."""
        from figgiebench.agents.llm.agent import LLMAgent  # noqa: PLC0415 - optional path
        from figgiebench.providers.factory import build_client  # noqa: PLC0415

        params: dict[str, Any] = dict(spec.params)
        provider_config = params.pop("provider", {})
        key = sha256_of(provider_config)
        if key not in self._clients:
            self._clients[key] = build_client(provider_config)
        return LLMAgent(
            agent_id=spec.id,
            client=self._clients[key],
            budget=self._budget,
            call_journal=self.call_journal,
            **params,
        )

    async def aclose(self) -> None:
        """Release provider connections at the end of a run."""
        for client in self._clients.values():
            close = getattr(client, "aclose", None)
            if close is not None:
                await close()
        self._clients.clear()

"""The durable call lifecycle contract; no dependency on the experiment runner."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    from figgiebench.providers.base import LLMRequest, LLMResponse


@runtime_checkable
class CallJournal(Protocol):
    """Records calls before sending and responses before applying game actions."""

    def call_started(
        self, game_id: str, player_id: str, request: LLMRequest, provider: Mapping[str, Any]
    ) -> str:
        """Durably record admission and return a unique call id."""
        ...

    def call_finished(
        self, call_id: str, response: LLMResponse | None, error: str | None = None
    ) -> None:
        """Durably record the response, or uncertainty after cancellation/failure."""
        ...

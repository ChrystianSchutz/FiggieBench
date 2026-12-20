"""Name-to-constructor registry so experiments can be declared in YAML.

Agents are looked up by the ``type`` field of an agent entry in a benchmark config.
Registration happens on import of :mod:`figgiebench.agents`, which imports every
built-in agent module for its side effects.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, TypeVar

from figgiebench.agents.base import Agent

__all__ = ["available_agents", "build_agent", "get_agent_class", "register_agent"]

_REGISTRY: dict[str, type[Agent]] = {}

AgentT = TypeVar("AgentT", bound=Agent)


def register_agent(name: str) -> Callable[[type[AgentT]], type[AgentT]]:
    """Class decorator registering an agent implementation under ``name``.

    Raises:
        ValueError: If ``name`` is already registered, which would make configs
            ambiguous.
    """

    def decorator(cls: type[AgentT]) -> type[AgentT]:
        if name in _REGISTRY:
            msg = f"agent type {name!r} is already registered by {_REGISTRY[name]!r}"
            raise ValueError(msg)
        _REGISTRY[name] = cls
        return cls

    return decorator


def get_agent_class(name: str) -> type[Agent]:
    """Look up a registered agent class.

    Raises:
        KeyError: If ``name`` is unknown, with the available names in the message.
    """
    try:
        return _REGISTRY[name]
    except KeyError:
        known = ", ".join(sorted(_REGISTRY))
        msg = f"unknown agent type {name!r}; available: {known}"
        raise KeyError(msg) from None


def build_agent(agent_id: str, agent_type: str, params: Mapping[str, Any] | None = None) -> Agent:
    """Instantiate a registered agent.

    Args:
        agent_id: Identifier used as the player id.
        agent_type: Registered type name.
        params: Constructor keyword arguments from the config.

    Raises:
        TypeError: If ``params`` does not match the agent's constructor.
    """
    cls = get_agent_class(agent_type)
    try:
        return cls(agent_id=agent_id, **(params or {}))  # type: ignore[call-arg]
    except TypeError as exc:
        msg = f"cannot build agent {agent_id!r} of type {agent_type!r}: {exc}"
        raise TypeError(msg) from exc


def available_agents() -> list[str]:
    """Registered agent type names, sorted."""
    return sorted(_REGISTRY)

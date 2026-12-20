"""Agents and the registry that lets configs name them.

Importing this package pulls in every built-in agent for its registration side effect.
"""

from __future__ import annotations

from figgiebench.agents import algorithmic as algorithmic
from figgiebench.agents import llm as llm
from figgiebench.agents.base import Agent, BaseAgent, Decision
from figgiebench.agents.registry import available_agents, build_agent, register_agent

__all__ = [
    "Agent",
    "BaseAgent",
    "Decision",
    "algorithmic",
    "available_agents",
    "build_agent",
    "llm",
    "register_agent",
]

"""Construct the evaluated Figgie players for use in a Python application."""

from typing import Final, Literal

from figgiebench.agents import Agent, build_agent

__all__ = ["SolverPreset", "create_solver"]

type SolverPreset = Literal[
    "adaptive_maker",
    "inventory_taker",
    "hybrid_maker",
    "counterparty_maker",
    "consensus_trader",
    "shark",
    "sharklive",
]

_PRESETS: Final[dict[SolverPreset, tuple[str, dict[str, object]]]] = {
    "adaptive_maker": ("adaptive", {"flow_weight": 0.0}),
    "inventory_taker": ("inventory_solver", {"quote_weight": 0.0}),
    "hybrid_maker": ("hybrid", {"gate": "online", "flow_weight": 0.0}),
    "counterparty_maker": ("counterparty_maker", {}),
    "consensus_trader": ("consensus_trader", {}),
    "shark": ("external_shark", {"preset": "shark"}),
    "sharklive": ("external_shark", {"preset": "sharklive"}),
}


def create_solver(agent_id: str, preset: SolverPreset = "adaptive_maker") -> Agent:
    """Create a fresh stateful agent for one seat.

    Pass the agent to `figgiebench.engine.run_game`, or implement the agent's
    asynchronous reset/observe/act lifecycle in your own market. Shark presets
    load the verified upstream source during reset. The other presets
    run entirely from the installed distribution.

    Raises:
        ValueError: If the preset name is unknown.
    """
    try:
        agent_type, params = _PRESETS[preset]
    except KeyError:
        choices = ", ".join(_PRESETS)
        raise ValueError(f"Unknown solver preset {preset!r}. Choose from {choices}.") from None
    return build_agent(agent_id, agent_type, params)

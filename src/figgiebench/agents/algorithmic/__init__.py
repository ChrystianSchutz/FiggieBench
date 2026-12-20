"""Algorithmic baselines.

Importing this package registers every baseline with the agent registry, which is what
makes ``type: fundamentalist`` work in a YAML config.

An LLM benchmark whose only opponents are random bots measures nothing, so these are
not decorative. Between them they cover the four ways to make money in Figgie -- latent
state inference, spread capture, order-flow imitation and majority cornering -- plus a
known-bad control.
"""

from __future__ import annotations

from figgiebench.agents.algorithmic.adaptive import AdaptiveMarketMaker
from figgiebench.agents.algorithmic.bottom_feeder import BottomFeeder
from figgiebench.agents.algorithmic.chartist import ChartistTrader
from figgiebench.agents.algorithmic.consensus import ConsensusTrader
from figgiebench.agents.algorithmic.contest import ContestTrader
from figgiebench.agents.algorithmic.counterparty import CounterpartyMaker
from figgiebench.agents.algorithmic.ev_trader import ExpectedValues, ExpectedValueTrader
from figgiebench.agents.algorithmic.external_shark import ExternalShark
from figgiebench.agents.algorithmic.flow_contest import FlowContest
from figgiebench.agents.algorithmic.fundamentalist import FundamentalistAgent
from figgiebench.agents.algorithmic.hoarder import HoarderAgent
from figgiebench.agents.algorithmic.hybrid import HybridTrader
from figgiebench.agents.algorithmic.noise import NoiseTrader, RandomAgent
from figgiebench.agents.algorithmic.pickoff import PickOffTrader
from figgiebench.agents.algorithmic.planner import InventoryPlanner
from figgiebench.agents.algorithmic.reservation import ReservationMaker
from figgiebench.agents.algorithmic.seller import PassiveSeller
from figgiebench.agents.algorithmic.solver import InventorySolver
from figgiebench.agents.algorithmic.spread import SpreadMarketMaker
from figgiebench.agents.algorithmic.tilt import TiltInventoryAgent

__all__ = [
    "AdaptiveMarketMaker",
    "BottomFeeder",
    "ChartistTrader",
    "ConsensusTrader",
    "ContestTrader",
    "CounterpartyMaker",
    "ExpectedValueTrader",
    "ExpectedValues",
    "ExternalShark",
    "FlowContest",
    "FundamentalistAgent",
    "HoarderAgent",
    "HybridTrader",
    "InventoryPlanner",
    "InventorySolver",
    "NoiseTrader",
    "PassiveSeller",
    "PickOffTrader",
    "RandomAgent",
    "ReservationMaker",
    "SpreadMarketMaker",
    "TiltInventoryAgent",
]

"""Differential test for the offline JavaScript table against the Python benchmark."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from figgiebench.engine import GameConfig, MarketConfig, Scheduler, run_game
from figgiebench.solver import SolverPreset, create_solver


async def test_browser_replays_reference_decisions_and_settlement() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Browser parity test needs Node.js")
    presets: list[SolverPreset] = [
        "consensus_trader",
        "counterparty_maker",
        "hybrid_maker",
        "adaptive_maker",
    ]
    roles = ["consensus", "counterparty", "hybrid", None]
    config = GameConfig(
        market=MarketConfig(
            scheduler=Scheduler.ROUND_ROBIN, round_robin_interval_ms=2500, max_decisions=96
        )
    )
    samples = []
    for offset in range(4):
        agents = [create_solver(p, p) for p in presets[offset:] + presets[:offset]]
        result = await run_game(
            game_id=f"browser-{offset}", seed=1780 + offset, agents=agents, config=config
        )
        samples.append(
            {
                "id": result.game_id,
                "hands": [list(h.as_tuple()) for h in result.deal.hands],
                "roles": roles[offset:] + roles[:offset],
                "moves": [(d.seat, d.requested_action) for d in result.decisions],
                "profits": [p.net_profit for p in result.outcomes],
            }
        )
    script = Path(__file__).parents[1] / "browser" / "replay.cjs"
    process = subprocess.run(  # noqa: S603, ASYNC221
        [node, str(script)],
        input=json.dumps(samples),
        text=True,
        capture_output=True,
        check=True,
        timeout=30,
    )
    assert json.loads(process.stdout)["checked"] == 288

"""Qualification cannot be promoted into a public Sol result."""

import pytest
from scripts import build_sol_bridge_report as report


@pytest.mark.parametrize(
    "passed,audit,summary",
    [(False, {"replayed_games": 40}, {}), (True, None, {}), (True, {}, None)],
)
def test_unadmitted_bridge_cannot_write_public_results(
    tmp_path, monkeypatch, passed, audit, summary
):
    monkeypatch.setattr(
        report,
        "collect",
        lambda *_: {"quality_passed": passed, "audit": audit, "summary": summary},
    )
    output = tmp_path / "public"
    with pytest.raises(ValueError, match="quality and full replay audit"):
        report.build(tmp_path, tmp_path / "main", output)
    assert not output.exists()


def test_bridge_template_keeps_direct_profit_and_actual_game_costs(tmp_path, monkeypatch):
    models = [
        {
            "agent_id": agent,
            "label": label,
            "usd_per_call": 0.001,
            "usd_per_game": 0.012,
            "known_cost_usd": 0.48,
            "mean_reasoning_tokens": 200,
            "calls": 480,
            "usable": 480,
        }
        for agent, label in [("sol", "GPT-6 Sol (Flex)"), ("luna", "Luna"), ("muse", "Muse")]
    ]
    data = {
        "quality_passed": True,
        "audit": {"replayed_games": 40},
        "names": ["sol", "luna", "muse"],
        "known_call_cost_usd": 1.74,
        "experiments": [{"is_final": True, "models": models}],
        "summary": {
            "agents": [
                {
                    "agent_id": agent,
                    "paired_profit": {"point": 2, "low": -3, "high": 7},
                    "games": 40,
                }
                for agent in ["sol", "luna", "muse", "fundamentalist"]
            ],
            "pairwise": [{"left": "sol", "right": "luna", "point": 5, "low": -4, "high": 14}],
        },
        "design": {"table_games": 40, "independent_deals": 10, "seat_games_per_model": 40},
        "ratings": {
            "ratings": [{}] * 8,
            "config_hashes": ["cheap", "bridge"],
            "independent_deals": 20,
        },
    }
    monkeypatch.setattr(report, "collect", lambda *_: data)
    monkeypatch.setattr(report, "figures", lambda *_: None)
    output = tmp_path / "public"
    report.build(tmp_path, tmp_path / "main", output)
    article = (output / "index.html").read_text(encoding="utf-8")
    assert "{{" not in article
    assert "$0.012000" in article and "$1.2000" in article
    assert "+5.00 chips/game" in article and "[-4.00, +14.00]" in article
    assert "$1.7400" in article and "$0.300000" in article
    assert "1440/1440" in article and "8 agents" in article
    assert "comparisons with the other four cheap models are indirect" in article
    assert "read the first" in article.lower()
    assert (output / "data.json").exists()

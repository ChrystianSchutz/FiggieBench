"""Freeze an affordable six-model league with 80 seat games/model and equal pair coverage."""

from itertools import combinations
from pathlib import Path

import yaml

from figgiebench.runner.config import BenchmarkConfig

MODELS = [
    ("luna", "openai/gpt-6-luna", "openai", 0.1, 0.5),
    ("mercury", "inception/mercury-2.5", "inception", 0.04, 0.15),
    ("muse", "meta/muse-spark-1.3-contributor", "meta", 0.1, 0.2),
    ("deepseek", "deepseek/deepseek-v4.1-flash", "decart/fp4", 0.09, 0.18),
    ("glm", "z-ai/glm-5.3-flash", "z-ai/fp8", 0.15, 0.5),
    ("mimo", "xiaomi/mimo-v2.6-flash", "xiaomi/fp8", 0.14, 0.28),
]


def league_payload():
    ids = [model[0] for model in MODELS]
    populations = []
    cursor = 0
    # All ten complementary splits, two independent deals each: every model
    # gets 80 seat games and every pair shares exactly eight independent deals.
    for split, others in enumerate(combinations(ids[1:], 2)):
        first = [ids[0], *others]
        second = [agent for agent in ids if agent not in first]
        count = 2
        indices = list(range(cursor, cursor + count))
        cursor += count
        for suffix, triple in [("a", first), ("b", second)]:
            populations.append(
                {
                    "name": f"split-{split:02d}-{suffix}",
                    "agents": ["fundamentalist", *triple],
                    "deal_indices": indices,
                }
            )
    agents = [{"id": "fundamentalist", "type": "fundamentalist"}]
    for agent, model, route, prompt, completion in MODELS:
        routing = {
            "only": [route],
            "allow_fallbacks": False,
            "require_parameters": True,
            "max_price": {"prompt": prompt, "completion": completion},
        }
        if agent == "muse":
            routing["data_collection"] = "allow"
        agents.append(
            {
                "id": agent,
                "type": "llm",
                "params": {
                    "track": "rules_only",
                    "belief_mode": "checkpoints",
                    "belief_checkpoints": [0.0, 0.5],
                    "event_window": 8,
                    "max_output_tokens": 32768,
                    "temperature": None,
                    "provider": {
                        "type": "openrouter",
                        "model": model,
                        "api_key_env": "OPENROUTER_API_KEY",
                        "base_url": "https://openrouter.ai/api/v1",
                        "structured_output": "json_object" if agent == "glm" else "json_schema",
                        "concurrency": 4 if agent == "mercury" else 8,
                        "timeout_s": 240,
                        "retry_attempts": 1,
                        "retry_timeouts": False,
                        "extra_body": {
                            "reasoning": {
                                "enabled": True,
                                "exclude": True,
                                **({"effort": "high"} if agent == "glm" else {}),
                            },
                            "provider": routing,
                        },
                    },
                },
            }
        )
    return {
        "name": "cheap-league-six-80",
        "seed_start": 20361040,
        "deals": 20,
        "seat_rotation": True,
        "concurrency": 24,
        "require_clean_git": True,
        "market": {
            "scheduler": "round_robin",
            "round_robin_interval_ms": 5000,
            "max_decisions": 48,
            "recent_events_window": 8,
        },
        "agents": agents,
        "populations": populations,
        "budget": {
            "max_cost_usd": 9.3,
            "max_call_cost_usd": 0.10,
            "max_calls": 16400,
            "max_consecutive_provider_failures": 3,
        },
        "preflight": {
            "enabled": True,
            "deals": 3,
            "seed_start": 20360040,
            "populations": ["split-00-a", "split-00-b"],
            "max_cost_usd": 3.0,
            "concurrency": 16,
            "max_projected_cost_usd": 9.0,
            "projection_safety_factor": 1.5,
            "quality": {
                "min_valid_call_rate": 0.95,
                "min_calls_per_model": 100,
                "max_p95_latency_ms": 180000,
            },
        },
        "notes": "Registered exploratory league: 20 independent deal seeds, 160 table games; "
        "80 seat games and 960 calls/model; all pairs share 8 deals (32 games). "
        "Preflight 24 table games, 144 calls/model, excluded from ratings but included "
        "in the $9.30 execution cap; $0.70 reserved for earlier route diagnostics "
        "and unresolved charges inside the first-league $10 allowance. "
        "Default enabled thinking, "
        "no reasoning-token budget, "
        "32768 total output allowance. GLM explicitly high, as in successful historical pilot; "
        "catalog default max is not used. Routes/quantization/promotions are treatments. "
        "Profit is primary; Elo-scaled Bradley-Terry secondary, seed-cluster bootstrap. "
        "Future Sol must play bridge games; unplayed Sol has no measured rating.",
    }


if __name__ == "__main__":
    payload = league_payload()
    config = BenchmarkConfig.model_validate(payload)
    path = Path("configs/production/cheap-league.yaml")
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    print(f"{path}: {config.total_games} table games; 20 independent seeds; $9.30 execution cap")

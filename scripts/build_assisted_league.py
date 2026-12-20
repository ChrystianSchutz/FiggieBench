"""Preregister assisted agents with balanced direct pair coverage."""

from itertools import combinations
from pathlib import Path

import yaml
from build_cheap_league import league_payload

from figgiebench.runner.config import BenchmarkConfig


def seven_payload():
    payload = league_payload()
    payload.update(
        name="cheap-league-seven-assisted-v3-56", seed_start=20365040, deals=14, concurrency=16
    )
    for agent in payload["agents"]:
        if agent["type"] != "llm":
            continue
        agent["params"]["track"] = "assisted"
        agent["params"]["max_input_bytes"] = 50000
        provider = agent["params"]["provider"]
        provider["timeout_s"] = 600
        if agent["id"] == "deepseek":
            agent["params"]["max_output_tokens"] = 262144
            provider["timeout_s"] = 2400
        if agent["id"] == "mimo":
            agent["params"]["max_output_tokens"] = 131072
            provider["timeout_s"] = 2400
        if agent["id"] == "muse":
            provider["retry_unavailable_models"] = True
    payload["agents"].append(
        {
            "id": "jev",
            "type": "llm",
            "params": {
                "track": "assisted",
                "belief_mode": "checkpoints",
                "belief_checkpoints": [0.0, 0.5],
                "event_window": 8,
                "action_menu": "market_grid_v2",
                "max_output_tokens": 32768,
                "temperature": None,
                "provider": {
                    "type": "openrouter_decisions",
                    "model": "typesafe/jev-1.13",
                    "api_key_env": "OPENROUTER_API_KEY",
                    "base_url": "https://openrouter.ai/api",
                    "structured_output": "decisions",
                    "concurrency": 8,
                    "timeout_s": 60,
                    "retry_attempts": 1,
                    "retry_timeouts": False,
                    "extra_body": {
                        "provider": {
                            "only": ["typesafe"],
                            "allow_fallbacks": False,
                            "max_price": {"prompt": 0.042, "completion": 0},
                        }
                    },
                },
            },
        }
    )
    mercury = next(agent for agent in payload["agents"] if agent["id"] == "mercury")
    mercury.update(
        id="mercury_decide",
        params={
            **payload["agents"][-1]["params"],
            "provider": {
                **payload["agents"][-1]["params"]["provider"],
                "model": "inception/mercury-decide:free",
                "min_interval_s": 3.1,
                "extra_body": {
                    "provider": {
                        "only": ["inception"],
                        "allow_fallbacks": False,
                        "max_price": {"prompt": 0, "completion": 0},
                    }
                },
            },
        },
    )
    ids = [agent["id"] for agent in payload["agents"] if agent["type"] == "llm"]
    populations = []
    # Seven translates of {0,1,3} form the Fano plane. Each pair occurs once
    # in a triple and twice in complementary quadruples: six direct deal seeds.
    for split in range(7):
        triple = [ids[(split + offset) % 7] for offset in (0, 1, 3)]
        quad = [agent for agent in ids if agent not in triple]
        for suffix, members in (("a", ["fundamentalist", *triple]), ("b", quad)):
            populations.append(
                {
                    "name": f"split-{split:02d}-{suffix}",
                    "agents": members,
                    "deal_indices": [2 * split, 2 * split + 1],
                }
            )
    payload["populations"] = populations
    payload["budget"].update(max_cost_usd=8.4, max_call_cost_usd=0.12, max_calls=10000)
    payload["preflight"].update(seed_start=20365940, concurrency=8, max_projected_cost_usd=8.1)
    payload["preflight"]["quality"]["max_p95_latency_ms"] = 900000
    payload["notes"] = (
        "Preregistered replacement for the unplayed six-model rules-only league. "
        "Mercury 2.5 removed with user approval after repeated upstream timeouts, "
        "including streaming and JSON-object probes. Mercury Decide is a different model. "
        "All seven use the same observation-only calculator; both decision agents choose "
        "from the disclosed market_grid_v2 legal menu. Model-plus-scaffold treatment, "
        "not pure model intelligence. Jev chosen before inspecting diagnostic profits, "
        "conditional on known costs and >=95% useful responses. 14 independent deals, "
        "112 table games, 56 seat games and 672 calls/model; every model pair shares "
        "six independent deals, each model meets the Bayesian bot on six deals. "
        "Separate three-deal preflight: 24 tables, 144 calls/model, excluded from ratings "
        "and included in the $8.40 cap. Previous known $0.1655065078 + $0.50 unknown "
        "reserve + up to $0.50 new diagnostics + failed assisted preflight $0.030602787 "
        "+ $0.30 unknown reserve + $8.40 stays below $10. "
        "Free Mercury pacing 3.1s: 144 preflight + 672 final + 96 qualification = "
        "912 baseline requests; respect provider daily limits and do not blindly repeat. "
        "DeepSeek's 32768-output preflight produced one truncated answer, so its final "
        "output allowance is now the pinned route's advertised maximum, 262144. "
        "MiMo also truncated at 32768; its pinned maximum is 131072. Both receive "
        "2400-second transport deadlines. Wall latency is measured separately from "
        "virtual game time; operational p95 ceiling 900 seconds, frozen before final games. "
        "Staged admission may reuse unchanged per-model qualifications and replace only "
        "DeepSeek and MiMo's samples against fixed bots; all qualification costs and calls carry "
        "into the execution cap. Source, prompts, market, routes and selected treatments "
        "must match exactly. Qualification profits are never used for selection. "
        "No numeric reasoning-token cap; GLM high, other chat models default enabled. "
        "Profit primary, Elo-scaled Bradley-Terry secondary; bootstrap whole deal seeds. "
        "Preflight price/quality rejection halts spending before final games. "
        "Up to two receipt-verified resumptions may replay interrupted tables within "
        "the same dollar cap and a 10000-call ceiling; all failed calls remain counted. "
        "This sample is exploratory; expensive models require a subsequent bridge."
    )
    return payload


def six_mimo_payload():
    payload = seven_payload()
    payload.update(name="cheap-league-six-assisted-v4-40", seed_start=20368040, deals=10)
    payload["agents"] = [a for a in payload["agents"] if a["id"] != "mercury_decide"]
    ids = [a["id"] for a in payload["agents"] if a["type"] == "llm"]
    populations = []
    for split, others in enumerate(combinations(ids[1:], 2)):
        first = [ids[0], *others]
        second = [a for a in ids if a not in first]
        for suffix, members in (("a", first), ("b", second)):
            populations.append(
                {
                    "name": f"split-{split:02d}-{suffix}",
                    "agents": ["fundamentalist", *members],
                    "deal_indices": [split],
                }
            )
    payload["populations"] = populations
    payload["preflight"]["seed_start"] = 20368940
    payload["notes"] = (
        "Registered before any final game: Mercury Decide removed under the user's "
        "permission because the shared key's free-model daily quota was exhausted. "
        "Mercury 2.5 chat had already been removed after upstream timeouts. Both "
        "qualifications/failures remain in the audit; no paid Mercury replacement. "
        "Six exact qualified treatments: Luna, Muse Contributor, DeepSeek V4.1 Flash, "
        "GLM 5.3 Flash, MiMo V2.6 Flash and Jev 1.13. Same observation-only calculator; "
        "Jev uses market_grid_v2 with at most 26 legal options. Model-plus-scaffold "
        "comparison including pinned routes and quantization. All ten complementary "
        "3/3 splits of six models: one independent deal each, both tables include the "
        "Bayesian bot, and all four seats are rotated. 10 independent deal seeds, "
        "80 tables, 40 seat games and 480 calls/model; every model pair shares four "
        "independent deals (16 games), and each model meets the bot on all ten deals. "
        "All qualifying phase charges and excluded failed-phase charges carry into "
        "the unchanged $8.40 execution cap; previous $0.2871667798 known and $0.95 "
        "unknown reserves plus $8.40 remain below the $10 first-stage allowance. "
        "Exact unchanged complete Luna sample reused; DeepSeek/MiMo and GLM/Muse/Jev "
        "have independent replacement qualifications. Never select by qualification "
        "profits. Source, prompts, dependencies, rules, market and model settings "
        "must match. >=95% useful responses, no truncation or selected unknown bills, "
        "p95 ceiling 900 seconds; final quality checked independently. Enabled "
        "reasoning without numeric thinking caps: DeepSeek/MiMo full advertised "
        "output allowances 262144/131072 and 2400s deadlines; GLM high, other chats "
        "default enabled. Wall latency separate from the virtual game clock. "
        "Profit primary, Elo-scaled Bradley-Terry secondary; whole-deal bootstrap "
        "across both tables. Up to two receipt-verified resumptions within the same "
        "dollar allowance and 10000-call cap, including archived failed calls. "
        "Exploratory initial batch; a balanced extension can use ten new seeds. "
        "Expensive models require a later funded bridge; no Sol or Claude calls."
    )
    return payload


def assisted_payload():
    payload = six_mimo_payload()
    payload.update(name="cheap-league-six-assisted-v5-solar-40", seed_start=20371040)
    solar = next(a for a in payload["agents"] if a["id"] == "mimo")
    params = next(a for a in payload["agents"] if a["id"] == "jev")["params"]
    solar.update(
        id="solar",
        params={
            **params,
            "provider": {
                **params["provider"],
                "model": "upstage/solar-decide",
                "extra_body": {
                    "provider": {
                        "only": ["upstage/zdr"],
                        "allow_fallbacks": False,
                        "max_price": {"prompt": 0.05, "completion": 0},
                    }
                },
            },
        },
    )
    for population in payload["populations"]:
        population["agents"] = ["solar" if a == "mimo" else a for a in population["agents"]]
    payload["preflight"]["seed_start"] = 20371940
    payload["notes"] = (
        "Registered without inspecting final profits after the six-model MiMo league "
        "stopped on its first truncated response despite its published maximum output "
        "allowance of 131072 tokens. Preserve that failed league and every charge; "
        "never resume it into an admitted ranking. Substitute previously tested native "
        "Solar Decide, conditional on a new independent three-deal qualification at "
        "these exact settings. Solar uses the same market_grid_v2 menu as Jev; at most "
        "26 legal options. Final six treatments: Luna, Muse Contributor, DeepSeek V4.1 "
        "Flash, GLM 5.3 Flash, Solar Decide and Jev 1.13. All other AgentSpecs unchanged. "
        "Fresh final seeds 20371040..20371049, disjoint from all earlier phases. Same "
        "ten complementary 3/3 splits, Bayesian bot at both tables, full rotations: "
        "80 tables, 40 seat games and 480 calls per model; each pair shares four "
        "independent deals (16 games), every model meets the bot on ten deals. "
        "Reuse exact qualified Luna/DeepSeek/GLM/Muse/Jev samples without selecting "
        "profits; all qualification, health and failed-league charges carry ONCE into "
        "the unchanged 8.40 USD execution cap, including excluded MiMo charges. "
        "Earlier external 0.2871667798 known plus 0.95 unknown-charge reserve plus "
        "8.40 stays under the authorized 10 USD first-stage ceiling. Selected quality "
        ">=95% usable, no truncation, all charges known, p95 <=900 seconds; check final "
        "quality separately. Reasoning enabled without numeric thinking caps: DeepSeek "
        "full 262144 output allowance, 2400s deadline; GLM high, other chats default. "
        "All models receive the same own-hand/public-market calculator. Treatment "
        "comparison includes scaffolds, routes and quantization. Profit primary; "
        "Elo-scaled Bradley-Terry secondary, whole-deal bootstrap across both tables. "
        "Up to two receipt-verified resumptions within the original dollar/call cap; "
        "failed calls remain in lifetime denominators. First truncation stops spending. "
        "Exploratory sample, no universal ranking; future expensive bridge requires "
        "a measured preflight. No Sol or Claude calls in this stage."
    )
    return payload


if __name__ == "__main__":
    payload = assisted_payload()
    config = BenchmarkConfig.model_validate(payload)
    path = Path("configs/production/cheap-league-assisted.yaml")
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    print(f"{path}: {config.total_games} tables; {config.deals} deal seeds; $8.40 cap")

"""The model harness in a real game, driven by a scripted client."""

from __future__ import annotations

import orjson
import pytest

from figgiebench.agents import build_agent
from figgiebench.agents.llm.agent import BeliefMode, LLMAgent
from figgiebench.engine.actions import RejectionReason
from figgiebench.engine.config import GameConfig, MarketConfig, Scheduler
from figgiebench.engine.game import GameEngine
from figgiebench.providers.base import LLMRequest
from figgiebench.providers.cache import CacheMode, CachingClient
from figgiebench.providers.stub import StubClient
from figgiebench.runner.budget import BudgetGuard
from figgiebench.telemetry.usage import CallOutcome, TokenUsage

pytestmark = pytest.mark.integration

BUY_HEARTS = orjson.dumps(
    {
        "action": {"type": "buy", "suit": "hearts", "price": None},
        "belief": {"spades": 0.1, "clubs": 0.1, "hearts": 0.7, "diamonds": 0.1},
    }
).decode()

BID_HEARTS = orjson.dumps(
    {
        "action": {"type": "bid", "suit": "hearts", "price": 6},
        "belief": {"spades": 0.1, "clubs": 0.1, "hearts": 0.7, "diamonds": 0.1},
    }
).decode()


def table(model_agent: LLMAgent):
    """One model seat against three baselines."""
    return [
        model_agent,
        build_agent("seller", "seller"),
        build_agent("noise", "noise"),
        build_agent("fund", "fundamentalist"),
    ]


def config(**market) -> GameConfig:
    market.setdefault("scheduler", Scheduler.ROUND_ROBIN)
    market.setdefault("max_decisions", 40)
    return GameConfig(market=MarketConfig(**market))


async def play(agent: LLMAgent, seed: int = 4242):
    return await GameEngine(game_id="llm", seed=seed, agents=table(agent), config=config()).run()


class TestHappyPath:
    async def test_the_engine_cannot_tell_a_model_from_a_baseline(self):
        client = StubClient([BID_HEARTS])
        result = await play(LLMAgent("model", client=client))

        assert client.calls, "the model was never asked"
        decisions = [d for d in result.decisions if d.player_id == "model"]
        assert decisions
        assert all(d.requested_action["type"] == "bid" for d in decisions)
        assert sum(o.final_wealth for o in result.outcomes) == 1400

    async def test_beliefs_and_usage_reach_the_decision_log(self):
        result = await play(LLMAgent("model", client=StubClient([BID_HEARTS])))
        decision = next(d for d in result.decisions if d.player_id == "model")
        assert decision.belief is not None
        assert decision.belief["hearts"] == pytest.approx(0.7)
        assert decision.usage is not None
        assert decision.usage["input_tokens"] > 0
        assert decision.metadata["track"] == "rules_only"
        assert decision.metadata["coercions"] == []

    async def test_usage_totals_are_aggregated_per_seat(self):
        result = await play(LLMAgent("model", client=StubClient([BUY_HEARTS])))
        model = result.outcome_for("model")
        assert model.usage.calls == sum(1 for d in result.decisions if d.player_id == "model")
        assert model.usage.input_tokens > 0
        assert result.outcome_for("seller").usage.calls == 0

    async def test_the_prompt_carries_the_market_and_the_hand(self):
        client = StubClient([BID_HEARTS])
        await play(LLMAgent("model", client=client))
        request: LLMRequest = client.calls[0]
        payload = orjson.loads(request.user)
        assert payload["you"] == "model"
        assert set(payload["hand"]) == {"spades", "clubs", "hearts", "diamonds"}
        assert set(payload["market"]) == {"spades", "clubs", "hearts", "diamonds"}
        assert sum(payload["hand"].values()) == 10
        assert "goal" not in request.user.lower()


class TestTracks:
    async def test_the_assisted_track_supplies_computed_figures(self):
        client = StubClient([BID_HEARTS])
        await play(LLMAgent("model", client=client, track="assisted"))
        payload = orjson.loads(client.calls[0].user)
        analysis = payload["analysis"]
        assert sum(analysis["p_goal"].values()) == pytest.approx(1.0, abs=1e-3)
        assert set(analysis["values"]) == {"spades", "clubs", "hearts", "diamonds"}
        assert "ev_buy" in analysis["values"]["hearts"]

    async def test_the_rules_only_track_supplies_nothing_computed(self):
        client = StubClient([BID_HEARTS])
        await play(LLMAgent("model", client=client))
        assert "analysis" not in orjson.loads(client.calls[0].user)

    async def test_the_discovery_track_relabels_everything(self):
        client = StubClient([orjson.dumps({"action": {"type": "buy", "asset": "C"}}).decode()])
        result = await play(LLMAgent("model", client=client, track="discovery"))
        user = client.calls[0].user
        assert set(orjson.loads(user)["hand"]) == {"A", "B", "C", "D"}
        for word in ("spades", "clubs", "hearts", "diamonds"):
            assert word not in user.lower(), word
        # The abstract label still maps back to a real suit inside the engine.
        acted = [d for d in result.decisions if d.player_id == "model"]
        assert all(d.requested_action.get("suit") in (None, "hearts") for d in acted)

    async def test_the_memory_track_carries_notes_between_decisions(self):
        first = orjson.dumps({"action": {"type": "pass"}, "notes": "hearts looks strong"}).decode()
        second = orjson.dumps({"action": {"type": "pass"}, "notes": "still hearts"}).decode()
        client = StubClient([first, second])
        await play(LLMAgent("model", client=client, track="memory"))

        assert orjson.loads(client.calls[0].user)["your_notes"] is None
        assert orjson.loads(client.calls[1].user)["your_notes"] == "hearts looks strong"

    async def test_notes_are_not_requested_off_the_memory_track(self):
        client = StubClient([BID_HEARTS])
        await play(LLMAgent("model", client=client))
        assert "notes" not in client.calls[0].schema["properties"]


class TestFailures:
    async def test_a_malformed_response_becomes_a_recorded_pass(self):
        client = StubClient(["I would like to buy some hearts please"])
        result = await play(LLMAgent("model", client=client))

        decisions = [d for d in result.decisions if d.player_id == "model"]
        assert decisions
        for decision in decisions:
            assert decision.requested_action["type"] == "noop"
            assert decision.failure is not None
            assert "malformed" in decision.failure
            assert decision.metadata["failure_kind"] == RejectionReason.MALFORMED_ACTION.value
            assert decision.usage is not None
            assert decision.usage["outcome"] == CallOutcome.MALFORMED_JSON.value
        assert result.outcome_for("model").usage.failures == len(decisions)

    async def test_an_illegal_but_well_formed_action_is_rejected_not_repaired(self):
        """The harness never turns an illegal request into a legal one."""
        client = StubClient(
            [orjson.dumps({"action": {"type": "bid", "suit": "hearts", "price": 999}}).decode()]
        )
        result = await play(LLMAgent("model", client=client))
        decisions = [d for d in result.decisions if d.player_id == "model"]
        assert all(
            d.requested_action == {"type": "bid", "suit": "hearts", "price": 999} for d in decisions
        )
        assert all(d.rejection == RejectionReason.PRICE_ABOVE_CASH.value for d in decisions)
        assert result.outcome_for("model").stats.illegal_action_rate == 1.0

    async def test_a_provider_failure_is_recorded_and_does_not_stop_the_game(self):
        client = StubClient([""], outcome=CallOutcome.PROVIDER_ERROR)
        result = await play(LLMAgent("model", client=client))
        decisions = [d for d in result.decisions if d.player_id == "model"]
        assert decisions
        assert all(d.failure and "provider_error" in d.failure for d in decisions)
        assert sum(o.final_wealth for o in result.outcomes) == 1400

    async def test_partial_truncated_text_keeps_the_root_cause(self):
        client = StubClient(["{partial"], outcome=CallOutcome.TRUNCATED)
        result = await play(LLMAgent("model", client=client))
        decisions = [d for d in result.decisions if d.player_id == "model"]
        assert decisions
        assert all(d.usage["outcome"] == CallOutcome.TRUNCATED.value for d in decisions)

    async def test_coercions_are_recorded_on_the_decision(self):
        client = StubClient(['```json\n{"action":{"type":"bid","suit":"heart","price":"$7"}}\n```'])
        result = await play(LLMAgent("model", client=client))
        decision = next(d for d in result.decisions if d.player_id == "model")
        assert decision.requested_action == {"type": "bid", "suit": "hearts", "price": 7}
        coercions = decision.metadata["coercions"]
        assert any(c.startswith("suit_alias") for c in coercions)
        assert any(c.startswith("price_from_string") for c in coercions)


class TestBudget:
    async def test_an_exhausted_budget_skips_the_call_entirely(self):
        guard = BudgetGuard(max_calls=3)
        client = StubClient([BID_HEARTS])
        await play(LLMAgent("model", client=client, budget=guard))
        assert len(client.calls) == 3
        assert "call limit" in str(guard.as_dict()["stop_reason"])

    async def test_an_exhausted_api_key_stops_the_run_after_the_first_call(self):
        """An account limit is fatal: no remaining seat could have played either."""
        guard = BudgetGuard()
        client = StubClient([""], outcome=CallOutcome.ACCOUNT_LIMITED)
        await play(LLMAgent("model", client=client, budget=guard))
        assert len(client.calls) == 1
        assert "account limit" in str(guard.stop_reason)
        assert guard.exhausted

    async def test_spend_is_metered_through_the_guard(self):
        guard = BudgetGuard()
        client = StubClient(
            [BID_HEARTS],
            usage=TokenUsage(input_tokens=500, output_tokens=50, cost_usd=0.001),
        )
        await play(LLMAgent("model", client=client, budget=guard))
        assert guard.calls == len(client.calls)
        assert guard.spent_usd == pytest.approx(0.001 * len(client.calls))


class TestBeliefCadence:
    async def test_checkpoint_mode_asks_less_often_than_always(self):
        always = StubClient([BID_HEARTS])
        await play(LLMAgent("model", client=always, belief_mode=BeliefMode.ALWAYS))
        asked_always = sum(1 for c in always.calls if "belief" in c.schema["properties"])

        checkpoints = StubClient([BID_HEARTS])
        await play(
            LLMAgent(
                "model",
                client=checkpoints,
                belief_mode=BeliefMode.CHECKPOINTS,
                belief_checkpoints=(0.0, 0.5),
            )
        )
        asked_checkpoints = sum(1 for c in checkpoints.calls if "belief" in c.schema["properties"])
        assert asked_always == len(always.calls)
        assert 0 < asked_checkpoints < asked_always

    async def test_never_mode_asks_for_no_belief(self):
        client = StubClient([orjson.dumps({"action": {"type": "pass"}}).decode()])
        result = await play(LLMAgent("model", client=client, belief_mode=BeliefMode.NEVER))
        assert all("belief" not in c.schema["properties"] for c in client.calls)
        assert all(d.belief is None for d in result.decisions if d.player_id == "model")


class TestCache:
    async def test_the_cache_is_off_by_default(self, tmp_path):
        inner = StubClient([BID_HEARTS])
        cached = CachingClient(inner, path=tmp_path / "cache.jsonl")
        await play(LLMAgent("model", client=cached))
        assert cached.hits == 0
        assert not (tmp_path / "cache.jsonl").exists()

    async def test_replay_mode_serves_repeats_and_marks_them(self, tmp_path):
        inner = StubClient([BID_HEARTS])
        cached = CachingClient(inner, path=tmp_path / "cache.jsonl", mode=CacheMode.READ_WRITE)
        request = LLMRequest(system="s", user="u", schema={})

        first = await cached.complete(request)
        second = await cached.complete(request)

        assert len(inner.calls) == 1
        assert first.text == second.text
        assert second.usage.outcome is CallOutcome.CACHED
        assert cached.describe()["cache_mode"] == "read_write"


async def test_params_record_the_prompt_and_provider():
    agent = LLMAgent("model", client=StubClient([BID_HEARTS]), track="strategy")
    params = agent.params()
    assert params["track"] == "strategy"
    assert len(params["prompt_sha256"]) == 64
    assert params["provider"]["model"] == "stub-model-v1"
    assert agent.describe()["kind"] == "llm"

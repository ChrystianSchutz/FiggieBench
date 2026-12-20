"""Transport, probability validation and legal menu checks without paid requests."""

from __future__ import annotations

import asyncio
import copy
from dataclasses import replace

import httpx
import orjson
import pytest

from figgiebench.agents.llm.lexicon import standard_lexicon
from figgiebench.agents.llm.menu import build_action_menu
from figgiebench.agents.llm.schema import decision_schema, parse_decision
from figgiebench.engine.actions import Bid, Offer
from figgiebench.engine.cards import Suit
from figgiebench.engine.state import GameState
from figgiebench.engine.view import observation_payload
from figgiebench.providers.base import LLMRequest, UnavailableModelError
from figgiebench.providers.decisions import DecisionsClient, _choice
from figgiebench.providers.openai_compat import OpenAICompatibleClient
from figgiebench.telemetry.usage import CallOutcome

STANDARD = standard_lexicon()


def menu_request(state: GameState) -> LLMRequest:
    observation = state.observe("alice", decisions_remaining=48)
    payload = observation_payload(observation)
    payload["candidate_actions"] = build_action_menu(observation, STANDARD)
    return LLMRequest(
        system="Figgie rules; maximize terminal profit.",
        user=orjson.dumps(payload).decode(),
        schema=decision_schema(STANDARD),
    )


async def test_only_opted_in_known_catalog_routes_retry_unbilled_model_refusals(state, monkeypatch):
    client = OpenAICompatibleClient(
        model="catalog-confirmed", retry_attempts=1, retry_unavailable_models=True
    )
    attempts = 0

    async def refuse_once(payload):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise UnavailableModelError("temporary upstream model_not_found")
        return {
            "choices": [{"message": {"content": '{"action":{"type":"pass"}}'}}],
            "usage": {"cost": 0.0001},
        }

    monkeypatch.setattr(client, "_post", refuse_once)
    try:
        response = await client.complete(menu_request(state))
    finally:
        await client.aclose()
    assert response.usage.attempts == 2
    assert response.usage.outcome is CallOutcome.OK
    assert response.usage.cost_usd == 0.0001
    assert not response.metadata.get("uncertain_attempt_receipts")


@pytest.mark.parametrize("cash, maximum", [(300, 1000), (4, 4), (0, 20)])
def test_menu_actions_execute_legally_with_quotes_and_cash_bounds(state: GameState, cash, maximum):
    state.rules = replace(state.rules, max_quote_price=maximum)
    state.apply_action("bob", Bid(Suit.CLUBS, min(3, maximum)), sim_time_ms=1)
    state.apply_action("carol", Offer(Suit.HEARTS, min(4, maximum)), sim_time_ms=2)
    state.apply_action("alice", Bid(Suit.SPADES, 1), sim_time_ms=3)
    state.cash["alice"] = cash
    state.hands["alice"] = state.hands["alice"].with_delta(Suit.DIAMONDS, -2)
    menu = build_action_menu(state.observe("alice", decisions_remaining=48), STANDARD)
    assert len(menu) <= 26
    assert "pass" in menu and "cancel_spades" in menu
    assert not any(
        a["type"] in {"offer", "sell"} and a["suit"] == "diamonds" for a in menu.values()
    )
    for action in menu.values():
        parsed = parse_decision(lexicon=STANDARD, payload={"action": action}, text="")
        assert parsed.ok
        result = copy.deepcopy(state).apply_action("alice", parsed.action, sim_time_ms=4)
        assert result.accepted, (action, result.rejection)


def test_rounded_probability_mass_is_normalized_but_bad_choices_are_rejected():
    criteria = {"a": "first", "b": "second", "c": "third"}
    choice, probabilities = _choice(
        {"type": "choice", "choice": "a", "probabilities": {"a": 0.33, "b": 0.33, "c": 0.33}},
        criteria,
    )
    assert choice == "a" and sum(probabilities.values()) == pytest.approx(1)
    with pytest.raises(ValueError, match="maximum-probability"):
        _choice(
            {"type": "choice", "choice": "a", "probabilities": {"a": 0.1, "b": 0.8, "c": 0.1}},
            criteria,
        )


async def test_typed_decisions_use_native_endpoint_and_keep_raw_receipt_and_goal(state):
    client = DecisionsClient(model="typesafe/jev-1.13", retry_attempts=0)
    request = menu_request(state)

    def respond(http_request):
        assert str(http_request.url) == "https://openrouter.ai/api/alpha/decisions"
        payload = orjson.loads(http_request.content)
        assert "messages" not in payload and "reasoning" not in payload
        assert "candidate_actions" not in payload["state"]["observation"]
        assert "goal" in payload["questions"]
        answers = {}
        for name, question in payload["questions"].items():
            options = list(question["criteria"])
            selected = "pass" if name == "action" else "clubs"
            answers[name] = {
                "type": "choice",
                "choice": selected,
                "probabilities": {option: float(option == selected) for option in options},
                "confidence": 1,
            }
        return httpx.Response(
            200,
            json={
                "id": "gen-dec-fixture",
                "model": "typesafe/jev-1.13-20260917",
                "answers": answers,
                "usage": {"input_tokens": 400, "output_tokens": 80, "cost": 0.0000168},
            },
        )

    await client._client.aclose()
    client._client = httpx.AsyncClient(
        base_url=client.base_url, transport=httpx.MockTransport(respond)
    )
    try:
        response = await client.complete(request)
    finally:
        await client.aclose()
    parsed = parse_decision(lexicon=STANDARD, text=response.text)
    assert parsed.ok and parsed.belief is not None
    assert response.usage.outcome is CallOutcome.OK
    assert response.usage.input_tokens == 400 and response.usage.output_tokens == 80
    assert response.usage.cost_usd == pytest.approx(0.0000168)
    assert response.metadata["raw_decisions_response"]["id"] == "gen-dec-fixture"
    assert response.metadata["raw_decisions_response"]["answers"]["goal"]["choice"] == "clubs"


@pytest.mark.parametrize(
    "answer",
    [
        {"type": "choice", "choice": "invented", "probabilities": {"pass": 1}},
        {"type": "choice", "choice": "pass", "probabilities": {"pass": -1}},
        {"type": "choice", "choice": "pass", "probabilities": {"pass": 0.1}},
        {"type": "choice", "choice": "pass", "probabilities": {"pass": float("nan")}},
    ],
)
async def test_invalid_typed_answers_do_not_hide_their_cost(answer):
    client = DecisionsClient(model="typesafe/jev-1.13")
    try:
        response = client._to_response(
            {
                "answers": {"action": answer},
                "_decision_questions": {
                    "action": {"criteria": {"pass": '{"type":"pass","suit":null,"price":null}'}}
                },
                "usage": {"input_tokens": 400, "output_tokens": 50, "cost": 0.0000168},
            },
            10,
            1,
        )
    finally:
        await client.aclose()
    assert response.usage.outcome is CallOutcome.MALFORMED_JSON
    assert response.usage.cost_usd == pytest.approx(0.0000168)
    assert not response.text


@pytest.mark.parametrize("terminal", [True, False])
async def test_stream_keeps_final_usage_and_rejects_premature_eof(terminal):
    pieces = [
        {"id": "stream-fixture", "choices": [{"delta": {"content": '{"action":'}}]},
        {"choices": [{"delta": {"content": '{"type":"pass"}}'}, "finish_reason": "stop"}]},
        {"choices": [], "usage": {"prompt_tokens": 20, "completion_tokens": 8, "cost": 0.003}},
    ]
    body = ": OPENROUTER PROCESSING\r\n\r\n" + "".join(
        f"data: {orjson.dumps(piece).decode()}\r\n\r\n" for piece in pieces
    )
    if terminal:
        body += "data: [DONE]\r\n\r\n"
    client = OpenAICompatibleClient(model="fixture", stream=True, retry_attempts=0)

    def respond(request):
        payload = orjson.loads(request.content)
        assert payload["stream"] and payload["stream_options"]["include_usage"]
        return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})

    await client._client.aclose()
    client._client = httpx.AsyncClient(
        base_url=client.base_url, transport=httpx.MockTransport(respond)
    )
    try:
        response = await client.complete(LLMRequest(system="s", user="u", schema={}))
    finally:
        await client.aclose()
    assert response.usage.cost_usd == 0.003
    assert response.usage.output_tokens == 8
    assert response.metadata["raw_sse"] == body
    assert response.usage.outcome is (CallOutcome.OK if terminal else CallOutcome.PROVIDER_ERROR)


async def test_sse_keepalives_cannot_extend_absolute_deadline():
    class EndlessStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            while True:
                await asyncio.sleep(0.005)
                yield b": keepalive\n\n"

    def respond(request):
        return httpx.Response(
            200,
            stream=EndlessStream(),
            headers={"content-type": "text/event-stream", "x-generation-id": "partial-fixture"},
        )

    client = OpenAICompatibleClient(model="fixture", stream=True, timeout_s=0.03, retry_attempts=0)
    await client._client.aclose()
    client._client = httpx.AsyncClient(
        base_url=client.base_url, transport=httpx.MockTransport(respond)
    )
    try:
        response = await client.complete(LLMRequest(system="s", user="u", schema={}))
    finally:
        await client.aclose()
    assert response.usage.outcome is CallOutcome.TIMEOUT
    assert response.usage.cost_usd is None
    assert response.metadata["response_id"] == "partial-fixture"

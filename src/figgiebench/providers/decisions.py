"""OpenRouter Decisions API bridge; typed probabilities are never treated as prose."""

from __future__ import annotations

import asyncio
import math
import time
from dataclasses import replace
from typing import Any, ClassVar

import orjson

from figgiebench.providers.base import LLMRequest, LLMResponse
from figgiebench.providers.openai_compat import OpenAICompatibleClient, _with_outcome
from figgiebench.providers.pricing import PriceTable
from figgiebench.telemetry.usage import CallOutcome


class DecisionsClient(OpenAICompatibleClient):
    """Select from an agent-supplied menu, optionally reporting a goal distribution."""

    _completion_path: ClassVar[str] = "/alpha/decisions"

    def __init__(
        self,
        *,
        model: str,
        base_url: str = "https://openrouter.ai/api",
        api_key: str | None = None,
        provider_name: str = "openrouter_decisions",
        timeout_s: float = 60,
        retry_attempts: int = 1,
        structured_output: str = "decisions",
        extra_body: dict[str, Any] | None = None,
        price_table: PriceTable | None = None,
        retry_timeouts: bool = False,
        concurrency: int | None = None,
        min_interval_s: float = 0,
    ) -> None:
        """Configure the typed endpoint; generation/reasoning parameters are unsupported."""
        if structured_output != "decisions" or set(extra_body or {}) - {"provider"}:
            msg = "Decisions API accepts routing preferences, not chat or reasoning settings"
            raise ValueError(msg)
        if not math.isfinite(min_interval_s) or min_interval_s < 0:
            msg = "minimum request interval must be finite and nonnegative"
            raise ValueError(msg)
        self.min_interval_s = min_interval_s
        self._pace_lock = asyncio.Lock()
        self._last_started = 0.0
        super().__init__(
            model=model,
            base_url=base_url,
            api_key=api_key,
            provider_name=provider_name,
            timeout_s=timeout_s,
            retry_attempts=retry_attempts,
            structured_output=structured_output,
            extra_body=extra_body,
            price_table=price_table,
            retry_timeouts=retry_timeouts,
            concurrency=concurrency,
        )

    def _payload(self, request: LLMRequest) -> dict[str, Any]:
        observation = orjson.loads(request.user)
        menu = observation.pop("candidate_actions", None)
        if not isinstance(menu, dict) or not menu or len(menu) > 255:
            msg = "typed decision provider requires a finite candidate_actions menu"
            raise ValueError(msg)
        questions: dict[str, Any] = {
            "action": {
                "type": "choice",
                "instructions": (
                    "Choose exactly one offered legal market action to maximize final chip profit, "
                    "Use the rules and visible state. Pass when trading is unfavorable. "
                    "The criteria are executable actions; they are not ranked recommendations."
                ),
                "criteria": {key: orjson.dumps(action).decode() for key, action in menu.items()},
            }
        }
        belief = request.schema.get("properties", {}).get("belief")
        if belief:
            questions["goal"] = {
                "type": "choice",
                "instructions": "Which suit is the payout goal? Report uncertainty across suits.",
                "criteria": {label: f"{label} is the goal suit" for label in belief["properties"]},
            }
        return {
            "model": self.model,
            "state": {"rules": request.system, "observation": observation},
            "questions": questions,
            **self.extra_body,
        }

    async def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        async with self._pace_lock:
            await asyncio.sleep(
                max(0, self.min_interval_s - (time.monotonic() - self._last_started))
            )
            self._last_started = time.monotonic()
        body = await super()._post(payload)
        # This request-local context avoids shared mutable state under concurrent calls.
        body["_decision_questions"] = payload["questions"]
        return body

    def describe(self) -> dict[str, Any]:
        """Record request pacing as part of the provider treatment."""
        return {**super().describe(), "min_interval_s": self.min_interval_s}

    def _to_response(self, body: dict[str, Any], latency_ms: float, attempts: int) -> LLMResponse:
        raw_usage = body.get("usage")
        usage = dict(raw_usage) if isinstance(raw_usage, dict) else {}
        usage["prompt_tokens"] = usage.get("input_tokens", 0)
        usage["completion_tokens"] = usage.get("output_tokens", 0)
        adapted = {**body, "usage": usage}
        error: str | None = None
        if not body.get("error"):
            try:
                questions = body["_decision_questions"]
                answers = body["answers"]
                selected, _ = _choice(answers["action"], questions["action"]["criteria"])
                result: dict[str, Any] = {
                    "action": orjson.loads(questions["action"]["criteria"][selected])
                }
                if "goal" in questions:
                    _, probabilities = _choice(answers["goal"], questions["goal"]["criteria"])
                    result["belief"] = probabilities
                adapted["choices"] = [
                    {"message": {"content": orjson.dumps(result).decode()}, "finish_reason": "stop"}
                ]
            except (KeyError, TypeError, ValueError) as exc:
                error = f"invalid typed decision: {exc}"
                adapted["error"] = {"message": error}
        response = super()._to_response(adapted, latency_ms, attempts)
        if error:
            response = replace(
                response,
                usage=_with_outcome(response.usage, CallOutcome.MALFORMED_JSON),
                finish_reason=error,
            )
        return replace(
            response,
            metadata={
                **response.metadata,
                "protocol": "decisions",
                "probability_mass": {
                    name: sum(answer["probabilities"].values())
                    for name, answer in body.get("answers", {}).items()
                    if isinstance(answer, dict)
                    and isinstance(answer.get("probabilities"), dict)
                    and all(
                        isinstance(value, (int, float))
                        for value in answer["probabilities"].values()
                    )
                },
                "raw_decisions_response": {
                    key: value for key, value in body.items() if not key.startswith("_")
                },
            },
        )


def _choice(answer: dict[str, Any], criteria: dict[str, Any]) -> tuple[str, dict[str, float]]:
    """Reject absent choices, invented labels and invalid probability distributions."""
    choice = answer["choice"]
    probabilities = answer["probabilities"]
    if answer.get("type") != "choice" or choice not in criteria:
        msg = "unknown option or answer type"
        raise ValueError(msg)
    if set(probabilities) != set(criteria):
        msg = "probability labels differ from the offered options"
        raise ValueError(msg)
    if any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not 0 <= value <= 1
        for value in probabilities.values()
    ):
        msg = "invalid probabilities"
        raise ValueError(msg)
    # Live Jev receipts round each probability to two decimals. Bound mass drift
    # by that rounding precision, preserve raw receipts, then normalize beliefs.
    cent_rounded = all(
        abs(value * 100 - round(value * 100)) < 1e-8 for value in probabilities.values()
    )
    tolerance = len(probabilities) * 0.005 + 1e-8 if cent_rounded else 0.001
    total = sum(probabilities.values())
    if total <= 0 or abs(total - 1) > tolerance:
        msg = "invalid probabilities"
        raise ValueError(msg)
    choice_tolerance = 0.01 + 1e-8 if cent_rounded else 1e-8
    if probabilities[choice] + choice_tolerance < max(probabilities.values()):
        msg = "selected option is not a maximum-probability option"
        raise ValueError(msg)
    return choice, {label: value / total for label, value in probabilities.items()}

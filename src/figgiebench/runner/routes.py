"""Read-only route, feature, price and credit checks before paid preflight."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import httpx
import orjson
from dotenv import find_dotenv, load_dotenv

from figgiebench.runner.config import BenchmarkConfig


def capture_routes(config: BenchmarkConfig, directory: Path) -> None:
    """Freeze endpoint metadata and ensure current funds cover the declared budget."""
    dotenv = find_dotenv(usecwd=True)
    if dotenv:
        load_dotenv(dotenv, override=False)
    routes: dict[str, Any] = {}
    with httpx.Client(timeout=30) as client:
        for agent in config.agents:
            provider = agent.params.get("provider") or {}
            if provider.get("type") not in {"openrouter", "openrouter_decisions"}:
                continue
            model = provider["model"]
            response = client.get(f"https://openrouter.ai/api/v1/models/{model}/endpoints")
            response.raise_for_status()
            data = response.json()["data"]
            routing = provider.get("extra_body", {}).get("provider", {})
            only = routing.get("only", [])
            endpoints = [
                endpoint
                for endpoint in data["endpoints"]
                if endpoint.get("status") == 0
                and _within_price_ceiling(endpoint, routing.get("max_price", {}))
                and (
                    not only
                    or any(
                        endpoint["tag"] == tag or endpoint["tag"].startswith(tag + "/")
                        for tag in only
                    )
                )
            ]
            if not endpoints:
                msg = f"no active pinned endpoint for {model}"
                raise ValueError(msg)
            if config.budget.max_call_cost_usd is not None:
                _check_reservation(model, agent.params, endpoints, config.budget.max_call_cost_usd)
            is_decisions = provider.get("type") == "openrouter_decisions"
            if is_decisions and "decisions" not in data["architecture"]["output_modalities"]:
                msg = f"{model} does not advertise typed decision output"
                raise ValueError(msg)
            if (
                not is_decisions
                and provider.get("structured_output", "json_schema") == "json_schema"
                and not any(
                    "structured_outputs" in endpoint.get("supported_parameters", [])
                    for endpoint in endpoints
                )
            ):
                msg = f"pinned route for {model} does not advertise JSON-schema support"
                raise ValueError(msg)
            routes[agent.id] = {"model": model, "pinned": only, "endpoints": endpoints}
        if routes:
            providers = [
                agent.params["provider"]
                for agent in config.agents
                if agent.params.get("provider", {}).get("type")
                in {"openrouter", "openrouter_decisions"}
            ]
            key = os.environ.get(providers[0].get("api_key_env", "OPENROUTER_API_KEY"))
            if not key:
                msg = "missing OpenRouter key"
                raise ValueError(msg)
            headers = {"Authorization": f"Bearer {key}"}
            response = client.get("https://openrouter.ai/api/v1/key", headers=headers)
            response.raise_for_status()
            key_data = response.json()["data"]
            response = client.get("https://openrouter.ai/api/v1/credits", headers=headers)
            response.raise_for_status()
            account_data = response.json()["data"]
            available = float(account_data["total_credits"]) - float(account_data["total_usage"])
            if key_data.get("limit_remaining") is not None:
                available = min(available, float(key_data["limit_remaining"]))
            if config.budget.max_cost_usd is None or config.budget.max_cost_usd > available:
                msg = (
                    "declared total budget exceeds available OpenRouter allowance "
                    f"(${available:.2f})"
                )
                raise ValueError(msg)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "routes.json").write_bytes(orjson.dumps(routes, option=orjson.OPT_INDENT_2))


def _within_price_ceiling(endpoint: dict[str, Any], ceiling: dict[str, Any]) -> bool:
    """Apply OpenRouter's declared USD-per-million-token routing ceilings."""
    rates = endpoint.get("pricing", {})
    for name in ("prompt", "completion", "request"):
        if name in ceiling:
            if rates.get(name) is None:
                return False
            multiplier = 1 if name == "request" else 1_000_000
            if float(rates[name]) * multiplier > float(ceiling[name]):
                return False
    return True


def _check_reservation(
    model: str, params: dict[str, Any], endpoints: list[dict[str, Any]], reservation: float
) -> None:
    """Use maximum published rates and an input-byte bound, including schema overhead."""
    for endpoint in endpoints:
        rates = endpoint["pricing"]
        variants = [rates, *rates.get("overrides", [])]
        input_rate = max(
            max(
                float(variant.get("prompt", rates["prompt"])),
                float(variant.get("input_cache_write", rates.get("input_cache_write", 0))),
                float(variant.get("input_cache_write_1h", rates.get("input_cache_write_1h", 0))),
            )
            for variant in variants
        )
        output_rate = max(
            float(variant.get("completion", rates["completion"])) for variant in variants
        )
        input_bytes = int(params.get("max_input_bytes", 50_000)) + 2048
        upper = input_bytes * input_rate + int(params.get("max_output_tokens", 700)) * output_rate
        upper += max(float(variant.get("request", rates.get("request", 0))) for variant in variants)
        provider = params.get("provider", {})
        # A transport failure can be billed even if a later attempt succeeds.
        upper *= int(provider.get("retry_attempts", 2)) + 1 if provider else 1
        if upper > reservation:
            msg = (
                f"{model}: current route prices exceed the configured "
                f"call reservation (${upper:.4f})"
            )
            raise ValueError(msg)

"""Provider construction and local credential loading."""

from __future__ import annotations

from typing import Any

from figgiebench.providers import factory, openai_compat


def test_build_client_loads_key_from_dotenv(tmp_path, monkeypatch):
    variable = "FIGGIEBENCH_TEST_API_KEY"
    (tmp_path / ".env").write_text(f"{variable}=from-dotenv\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(variable, raising=False)
    captured: dict[str, Any] = {}

    def fake_build(provider_type, settings):
        captured.update(settings)
        return object()

    monkeypatch.setattr(factory, "_build_inner", fake_build)

    factory.build_client(
        {
            "type": "openai_compatible",
            "model": "example",
            "api_key_env": variable,
        }
    )

    assert captured["api_key"] == "from-dotenv"


def test_exported_key_takes_precedence_over_dotenv(tmp_path, monkeypatch):
    variable = "FIGGIEBENCH_TEST_EXPORTED_KEY"
    (tmp_path / ".env").write_text(f"{variable}=from-dotenv\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(variable, "from-shell")
    captured: dict[str, Any] = {}

    def fake_build(provider_type, settings):
        captured.update(settings)
        return object()

    monkeypatch.setattr(factory, "_build_inner", fake_build)

    factory.build_client(
        {
            "type": "openai_compatible",
            "model": "example",
            "api_key_env": variable,
        }
    )

    assert captured["api_key"] == "from-shell"


def test_openrouter_defaults_to_its_own_host(monkeypatch):
    captured: dict[str, Any] = {}

    def fake_client(**settings):
        captured.update(settings)
        return object()

    monkeypatch.setattr(openai_compat, "OpenAICompatibleClient", fake_client)
    factory._build_inner("openrouter", {"model": "test"})
    assert captured["base_url"] == "https://openrouter.ai/api/v1"
    assert captured["provider_name"] == "openrouter"
    factory._build_inner("openrouter", {"model": "test", "base_url": "https://proxy.example/v1"})
    assert captured["base_url"] == "https://proxy.example/v1"

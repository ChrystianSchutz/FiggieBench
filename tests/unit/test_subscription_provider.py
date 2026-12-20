"""The subscription-CLI provider: command lines, output parsing, batching, failures."""

from __future__ import annotations

import asyncio
import sys
import tempfile
from pathlib import Path

import orjson
import pytest

from figgiebench.providers.base import LLMRequest
from figgiebench.providers.subscription import (
    CLIResult,
    SubscriptionClient,
    _batch_prompt,
    _group_key,
    _split_answers,
    classify_failure,
    claude_argv,
    codex_argv,
    parse_claude_json,
    parse_codex_events,
)
from figgiebench.telemetry.usage import CallOutcome

SCHEMA = {"type": "object", "properties": {"action": {"type": "string"}}}
DECISION = {"action": "pass"}

# Trimmed from real `codex exec --json` output (codex-cli 0.154.0).
CODEX_OK = "\n".join(
    [
        '{"type":"thread.started","thread_id":"t"}',
        '{"type":"turn.started"}',
        '{"type":"item.completed","item":{"id":"item_0","type":"agent_message",'
        '"text":"{\\"ok\\":true}"}}',
        '{"type":"turn.completed","usage":{"input_tokens":12933,"cached_input_tokens":9984,'
        '"cache_write_input_tokens":0,"output_tokens":9,"reasoning_output_tokens":3}}',
    ]
)
CODEX_UNSUPPORTED = "\n".join(
    [
        '{"type":"thread.started","thread_id":"t"}',
        '{"type":"item.completed","item":{"id":"item_0","type":"error",'
        '"message":"Model metadata for `luna` not found."}}',
        '{"type":"error","message":"The \'luna\' model is not supported when using Codex '
        'with a ChatGPT account."}',
        '{"type":"turn.failed","error":{"message":"The \'luna\' model is not supported when '
        'using Codex with a ChatGPT account."}}',
    ]
)
# Trimmed from real `claude -p --output-format json` output (Claude Code 2.1.270).
CLAUDE_OK = orjson.dumps(
    {
        "result": '{"ok": true}',
        "is_error": False,
        "subtype": "success",
        "total_cost_usd": 0.002707,
        "usage": {
            "input_tokens": 828,
            "cache_creation_input_tokens": 10,
            "cache_read_input_tokens": 20,
            "output_tokens": 9,
            "output_tokens_details": {"thinking_tokens": 4},
        },
        "modelUsage": {
            "claude-haiku-4-5-20251001": {"inputTokens": 906, "outputTokens": 11},
            "claude-sonnet-5": {"inputTokens": 828, "outputTokens": 9},
        },
    }
).decode()


def make_request(user: str, *, system: str = "rules", effort: str | None = None) -> LLMRequest:
    return LLMRequest(system=system, user=user, schema=SCHEMA, reasoning_effort=effort)


def make_client(**kwargs) -> SubscriptionClient:
    """A client wired to a command that exists but is never actually run."""
    kwargs.setdefault("model", "test-model")
    return SubscriptionClient(command=sys.executable, **kwargs)


class FakeCLI:
    """Stands in for ``_run_cli``, recording prompts and returning canned output."""

    def __init__(self, *, failure: str | None = None, **usage: object) -> None:
        self.calls: list[tuple[str, str, object, str | None]] = []
        self.failure = failure
        self.usage = usage

    async def __call__(
        self, system: str, user: str, schema: object = None, effort: str | None = None
    ) -> CLIResult:
        self.calls.append((system, user, schema, effort))
        if self.failure is not None:
            return CLIResult.failed(self.failure)
        count = user.count("### Position") or 1
        if count == 1:
            text = orjson.dumps(DECISION).decode()
        else:
            answers = {str(i): {"action": f"pass-{i}"} for i in range(1, count + 1)}
            text = orjson.dumps({"answers": answers}).decode()
        return CLIResult(text=text, **self.usage)  # type: ignore[arg-type]


class TestConstruction:
    def test_unknown_backend_is_rejected(self):
        with pytest.raises(ValueError, match="unknown backend"):
            make_client(backend="gemini-cli")

    def test_the_model_must_be_named(self):
        with pytest.raises(ValueError, match="explicit `model`"):
            SubscriptionClient(command=sys.executable, backend="codex")

    def test_batch_size_must_be_positive(self):
        with pytest.raises(ValueError, match="batch_size"):
            make_client(batch_size=0)

    def test_a_missing_cli_is_reported_before_the_run_starts(self):
        with pytest.raises(RuntimeError, match="not on PATH"):
            SubscriptionClient(model="m", command="figgiebench-no-such-cli")

    def test_manifest_flags_batched_runs_as_not_comparable(self):
        batched = make_client(batch_size=8).describe()
        unbatched = make_client(batch_size=1).describe()
        assert batched["comparable_to_api_runs"] is False
        assert unbatched["comparable_to_api_runs"] is True
        assert "subscription" in batched["billing"]


class TestCommandLines:
    def test_codex_ignores_the_users_config_and_names_the_model(self):
        argv = codex_argv("codex", model="gpt-5.6-terra", effort="high", schema_path=Path("s.json"))
        assert argv[:2] == ["codex", "exec"]
        for flag in ("--ignore-user-config", "--ephemeral", "--json", "--skip-git-repo-check"):
            assert flag in argv
        assert argv[argv.index("--model") + 1] == "gpt-5.6-terra"
        assert argv[argv.index("--sandbox") + 1] == "read-only"
        assert 'model_reasoning_effort="high"' in argv
        assert argv[argv.index("--output-schema") + 1] == "s.json"
        assert argv[-1] == "-", "the prompt is read from stdin"

    def test_codex_without_effort_or_schema_adds_neither(self):
        argv = codex_argv("codex", model="gpt-5.6-luna", effort=None, schema_path=None)
        assert "-c" not in argv
        assert "--output-schema" not in argv

    def test_claude_runs_without_tools_or_its_own_system_prompt(self):
        argv = claude_argv("claude", model="opus", effort="medium", system="RULES")
        assert argv[:2] == ["claude", "-p"]
        assert argv[argv.index("--model") + 1] == "opus"
        assert argv[argv.index("--tools") + 1] == ""
        assert argv[argv.index("--system-prompt") + 1] == "RULES"
        assert argv[argv.index("--effort") + 1] == "medium"
        assert "--no-session-persistence" in argv


class TestParsing:
    def test_codex_message_and_usage_are_read(self):
        result = parse_codex_events(CODEX_OK)
        assert result.failure is None
        assert result.text == '{"ok":true}'
        assert result.cached_input_tokens == 9984
        assert result.input_tokens == 12933 - 9984
        assert result.output_tokens == 9
        assert result.reasoning_tokens == 3

    def test_an_unsupported_codex_model_is_classified_as_unavailable(self):
        result = parse_codex_events(CODEX_UNSUPPORTED)
        assert result.outcome is CallOutcome.UNAVAILABLE_MODEL
        assert "not supported" in str(result.failure)

    def test_codex_output_without_a_message_is_a_failure(self):
        assert parse_codex_events('{"type":"turn.started"}').failure is not None

    def test_claude_result_usage_and_working_model_are_read(self):
        result = parse_claude_json(CLAUDE_OK)
        assert result.text == '{"ok": true}'
        assert result.model == "claude-sonnet-5", "the CLI's own haiku side call is ignored"
        assert result.input_tokens == 828
        assert result.cached_input_tokens == 20
        assert result.cache_write_tokens == 10
        assert result.reasoning_tokens == 4
        assert result.notional_cost_usd == pytest.approx(0.002707)

    def test_a_claude_error_payload_is_a_classified_failure(self):
        stdout = orjson.dumps(
            {"is_error": True, "subtype": "success", "result": "Claude AI usage limit reached"}
        ).decode()
        result = parse_claude_json(stdout)
        assert result.outcome is CallOutcome.ACCOUNT_LIMITED

    def test_plain_claude_text_is_passed_through(self):
        assert parse_claude_json("plain text").text == "plain text"

    @pytest.mark.parametrize(
        ("message", "outcome"),
        [
            ("cli timed out after 600s", CallOutcome.TIMEOUT),
            ("You've hit your usage limit. Try again later.", CallOutcome.ACCOUNT_LIMITED),
            ("model_not_found: gpt-9", CallOutcome.UNAVAILABLE_MODEL),
            ("HTTP 429 Too Many Requests", CallOutcome.RATE_LIMITED),
            ("cli exited 1: something odd", CallOutcome.PROVIDER_ERROR),
        ],
    )
    def test_failures_are_classified_for_the_runner(self, message: str, outcome: CallOutcome):
        assert classify_failure(message) is outcome


class TestGrouping:
    def test_the_same_framing_batches_together(self):
        assert _group_key(make_request("a")) == _group_key(make_request("b"))

    def test_a_different_system_prompt_does_not_batch(self):
        assert _group_key(make_request("a")) != _group_key(make_request("a", system="strategy"))

    def test_a_different_reasoning_budget_does_not_batch(self):
        assert _group_key(make_request("a")) != _group_key(make_request("a", effort="high"))


class TestBatchPrompt:
    def test_a_single_position_asks_for_one_object(self):
        prompt = _batch_prompt([make_request("position text")])
        assert "position text" in prompt
        assert "### Position" not in prompt

    def test_several_positions_are_numbered_and_declared_independent(self):
        prompt = _batch_prompt([make_request("first"), make_request("second")])
        assert "INDEPENDENT" in prompt
        assert "### Position 1" in prompt
        assert "### Position 2" in prompt
        assert prompt.index("first") < prompt.index("second")


class TestSplitAnswers:
    def test_one_answer_per_position_is_recovered_in_order(self):
        text = orjson.dumps({"answers": {"1": {"a": 1}, "2": {"a": 2}}}).decode()
        assert _split_answers(text, 2) == [{"a": 1}, {"a": 2}]

    def test_a_missing_position_becomes_none_without_shifting_the_rest(self):
        text = orjson.dumps({"answers": {"1": {"a": 1}, "3": {"a": 3}}}).decode()
        assert _split_answers(text, 3) == [{"a": 1}, None, {"a": 3}]

    def test_unparseable_output_yields_one_none_per_position(self):
        assert _split_answers("I cannot help with that.", 3) == [None, None, None]

    def test_a_bare_object_answers_a_single_position(self):
        assert _split_answers(orjson.dumps(DECISION).decode(), 1) == [DECISION]

    def test_a_wrapped_object_also_answers_a_single_position(self):
        text = orjson.dumps({"answers": {"1": DECISION}}).decode()
        assert _split_answers(text, 1) == [DECISION]

    def test_a_response_without_an_answers_map_fails_the_whole_batch(self):
        assert _split_answers(orjson.dumps(DECISION).decode(), 2) == [None, None]


class TestRealProcess:
    async def test_cancelling_a_call_terminates_its_child(self, monkeypatch):
        client = make_client(timeout_s=60)
        started = asyncio.Event()
        processes = []
        spawn = asyncio.create_subprocess_exec

        async def capture(*args, **kwargs):
            process = await spawn(*args, **kwargs)
            processes.append(process)
            started.set()
            return process

        monkeypatch.setattr(asyncio, "create_subprocess_exec", capture)
        task = asyncio.create_task(
            client._execute([sys.executable, "-c", "import time; time.sleep(60)"], "")
        )
        await asyncio.wait_for(started.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert processes[0].returncode is not None

    async def test_a_schema_file_is_written_passed_and_removed(self, tmp_path, monkeypatch):
        """Regression: an unclosed mkstemp descriptor made this raise on Windows."""
        monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
        # The Python interpreter stands in for codex: it rejects the arguments and exits
        # non-zero, which exercises the whole schema-file lifecycle around a real process.
        client = make_client(backend="codex", workdir=str(tmp_path), timeout_s=60)

        result = await client._run_cli("rules", "position", SCHEMA, "low")

        assert result.failure is not None
        assert result.failure.startswith("cli exited")
        assert not list(tmp_path.glob("figgiebench-schema-*"))


class TestInvocation:
    async def test_effort_and_schema_reach_a_single_position_call(self):
        client = make_client(batch_size=1, reasoning_effort="low")
        cli = FakeCLI()
        client._run_cli = cli  # type: ignore[method-assign]

        await client.complete(make_request("position", effort="high"))
        await client.complete(make_request("position"))

        assert cli.calls[0][2] == SCHEMA
        assert cli.calls[0][3] == "high", "the request's effort wins"
        assert cli.calls[1][3] == "low", "the client's effort is the default"

    async def test_tokens_and_the_working_model_are_recorded(self):
        client = make_client(batch_size=1)
        client._run_cli = FakeCLI(  # type: ignore[method-assign]
            input_tokens=800,
            output_tokens=40,
            reasoning_tokens=30,
            model="claude-opus-5",
            notional_cost_usd=0.01,
        )

        response = await client.complete(make_request("position"))

        assert response.usage.input_tokens == 800
        assert response.usage.reasoning_tokens == 30
        assert response.usage.cost_usd is None, "a subscription call has no per-call price"
        assert client.describe()["resolved_model"] == "claude-opus-5"
        assert client.describe()["notional_cost_usd"] == pytest.approx(0.01)

    async def test_an_unavailable_model_reaches_the_agent_as_that_outcome(self):
        client = make_client(batch_size=1)
        client._run_cli = FakeCLI(failure="codex: model is not supported")  # type: ignore[method-assign]
        response = await client.complete(make_request("position"))
        assert response.usage.outcome is CallOutcome.UNAVAILABLE_MODEL


class TestBatching:
    async def test_a_full_batch_is_answered_in_one_invocation(self, monkeypatch):
        client = make_client(batch_size=3)
        cli = FakeCLI()
        monkeypatch.setattr(client, "_run_cli", cli)

        responses = await asyncio.gather(
            *(client.complete(make_request(f"position {i}")) for i in range(3))
        )

        assert len(cli.calls) == 1
        assert cli.calls[0][2] is None, "a batch is not one decision, so no decision schema"
        assert [r.payload for r in responses] == [
            {"action": "pass-1"},
            {"action": "pass-2"},
            {"action": "pass-3"},
        ]
        assert all(r.usage.outcome is CallOutcome.OK for r in responses)

    async def test_a_partial_batch_is_sent_once_the_wait_window_elapses(self, monkeypatch):
        client = make_client(batch_size=8, batch_wait_s=0.01)
        cli = FakeCLI()
        monkeypatch.setattr(client, "_run_cli", cli)

        response = await client.complete(make_request("lonely position"))

        assert len(cli.calls) == 1
        assert response.payload == DECISION

    async def test_requests_with_different_framing_are_sent_separately(self, monkeypatch):
        client = make_client(batch_size=4, batch_wait_s=0.01)
        cli = FakeCLI()
        monkeypatch.setattr(client, "_run_cli", cli)

        await asyncio.gather(
            client.complete(make_request("a")),
            client.complete(make_request("b", system="strategy")),
        )

        assert len(cli.calls) == 2

    async def test_batch_size_one_bypasses_the_queue(self, monkeypatch):
        client = make_client(batch_size=1)
        cli = FakeCLI()
        monkeypatch.setattr(client, "_run_cli", cli)

        response = await client.complete(make_request("only position"))

        assert len(cli.calls) == 1
        assert "### Position" not in cli.calls[0][1]
        assert response.payload == DECISION

    async def test_a_batch_splits_its_token_counts(self, monkeypatch):
        client = make_client(batch_size=2)
        monkeypatch.setattr(client, "_run_cli", FakeCLI(input_tokens=1000, output_tokens=100))

        responses = await asyncio.gather(
            client.complete(make_request("a")), client.complete(make_request("b"))
        )

        assert [r.usage.input_tokens for r in responses] == [500, 500]
        assert [r.usage.output_tokens for r in responses] == [50, 50]

    async def test_a_failed_invocation_answers_every_queued_request(self, monkeypatch):
        client = make_client(batch_size=2)
        monkeypatch.setattr(client, "_run_cli", FakeCLI(failure="cli exited 1: boom"))

        responses = await asyncio.gather(
            client.complete(make_request("a")), client.complete(make_request("b"))
        )

        assert all(r.usage.outcome is CallOutcome.PROVIDER_ERROR for r in responses)
        assert all(r.finish_reason == "cli exited 1: boom" for r in responses)

    async def test_a_crashing_batch_does_not_leave_a_game_waiting(self, monkeypatch):
        client = make_client(batch_size=2)

        async def explode(*args: object) -> CLIResult:
            msg = "subprocess vanished"
            raise RuntimeError(msg)

        monkeypatch.setattr(client, "_run_cli", explode)

        responses = await asyncio.wait_for(
            asyncio.gather(client.complete(make_request("a")), client.complete(make_request("b"))),
            timeout=5,
        )

        assert all(r.usage.outcome is CallOutcome.PROVIDER_ERROR for r in responses)
        assert all("subprocess vanished" in (r.finish_reason or "") for r in responses)

    async def test_close_flushes_a_batch_that_never_filled(self, monkeypatch):
        client = make_client(batch_size=8, batch_wait_s=30.0)
        cli = FakeCLI()
        monkeypatch.setattr(client, "_run_cli", cli)

        task = asyncio.create_task(client.complete(make_request("stranded")))
        await asyncio.sleep(0)
        await client.aclose()

        assert (await asyncio.wait_for(task, timeout=5)).payload == DECISION
        assert len(cli.calls) == 1

    async def test_answer_counts_are_recorded_for_the_manifest(self, monkeypatch):
        client = make_client(batch_size=2)
        monkeypatch.setattr(client, "_run_cli", FakeCLI())

        await asyncio.gather(client.complete(make_request("a")), client.complete(make_request("b")))

        assert client.describe()["invocations"] == 1
        assert client.describe()["answers"] == 2

"""Running the benchmark through a coding-assistant CLI instead of a metered API.

Some models are reachable on a flat-rate subscription through their vendor's CLI --
``codex exec`` for OpenAI models and ``claude -p`` for Anthropic models -- but not
through an API key you already hold. This adapter shells out to one of those, so a run
costs subscription quota rather than per-token billing.

**Each invocation is a bare model call, as far as the CLI allows.**

* The model is always named explicitly. A CLI's default model depends on the account,
  the CLI version and the user's own config file, so a run that relied on it would not
  record what it measured. Codex additionally runs with ``--ignore-user-config`` and
  ``--ephemeral``, so the user's default model, reasoning level and personality never
  leak into a benchmark and no session is saved.
* Claude runs with ``--tools ""`` and a replacement system prompt: no tools, and no
  Claude Code system prompt (which would otherwise add ~20k input tokens per call).
  Codex runs read-only in a temporary directory.
* Reasoning effort is passed through: ``-c model_reasoning_effort=...`` for Codex,
  ``--effort`` for Claude.
* For single-position calls Codex receives the decision schema via ``--output-schema``.

**Accounting.** Both CLIs report token usage in their JSON output, and it is recorded.
Per-call cost stays ``None`` -- unknown, not free -- because a subscription has no
per-call price; Claude's own ``total_cost_usd`` is kept in the manifest as a *notional*
API-equivalent figure only.

**Failures are classified**, because the runner acts on them: a model the account
cannot use (``unavailable_model``) or an exhausted subscription limit
(``account_limited``) halts the run instead of producing games in which a seat only
passed.

**Batching.** A CLI invocation costs seconds of process startup, so independent
positions can be sent together. Any ``batch_size`` above 1 changes the task, is stored
in the manifest, and belongs on its own leaderboard.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import tempfile
import time
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import orjson

from figgiebench.providers.base import LLMRequest, LLMResponse
from figgiebench.telemetry.hashing import sha256_text
from figgiebench.telemetry.usage import CallOutcome, TokenUsage

__all__ = [
    "CLIResult",
    "SubscriptionClient",
    "classify_failure",
    "claude_argv",
    "codex_argv",
    "parse_claude_json",
    "parse_codex_events",
]

_BACKENDS = {"codex", "claude"}
_DETAIL = 400
"""Characters of CLI error output kept in a failure message."""
_CODEX_SILENT = "codex produced no final message"
_CLAUDE_SILENT = "claude produced no output"
_SILENT = {_CODEX_SILENT, _CLAUDE_SILENT}
"""Parser failures that say nothing; a non-zero exit code and stderr say more."""

_ACCOUNT_MARKERS = (
    "usage limit",
    "limit reached",
    "limit will reset",
    "quota",
    "credit balance",
    "insufficient",
    "upgrade your plan",
    "out of extra usage",
    "exceeded your",
)
_UNAVAILABLE_MARKERS = (
    "not supported",
    "model_not_found",
    "not_found_error",
    "does not exist",
    "unknown model",
    "invalid model",
    "no access to model",
)


@dataclass(frozen=True, slots=True)
class CLIResult:
    """What one CLI invocation produced.

    Attributes:
        text: The model's final message.
        failure: Why the invocation produced no usable message, if it did not.
        outcome: Classified outcome; ``OK`` unless ``failure`` is set.
        model: The model the CLI reports having used, when it reports one.
        notional_cost_usd: The CLI's own API-equivalent price estimate, if any.
    """

    text: str = ""
    failure: str | None = None
    outcome: CallOutcome = CallOutcome.OK
    input_tokens: int = 0
    cached_input_tokens: int = 0
    cache_write_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    model: str | None = None
    notional_cost_usd: float | None = None

    @classmethod
    def failed(cls, message: str, outcome: CallOutcome | None = None) -> CLIResult:
        """A failed invocation, classified from its message unless told otherwise."""
        return cls(failure=message, outcome=outcome or classify_failure(message))


@dataclass(slots=True)
class _Pending:
    """One request waiting for a batch to be sent."""

    request: LLMRequest
    future: asyncio.Future[LLMResponse]


class SubscriptionClient:
    """Calls a local coding-assistant CLI under the user's subscription.

    Attributes:
        backend: ``codex`` or ``claude``.
        batch_size: How many independent decisions to answer per invocation. ``1``
            keeps the task identical to an API run at the cost of speed.
        batch_wait_s: How long to wait for a batch to fill before sending a short one.
        reasoning_effort: Default effort when a request does not carry one.
        output_schema: Give Codex the decision schema for single-position calls.
    """

    def __init__(
        self,
        *,
        backend: str = "codex",
        model: str | None = None,
        command: str | None = None,
        reasoning_effort: str | None = None,
        batch_size: int = 1,
        batch_wait_s: float = 0.5,
        concurrency: int = 2,
        timeout_s: float = 600.0,
        output_schema: bool = True,
        extra_args: Sequence[str] = (),
        workdir: str | None = None,
    ) -> None:
        """Create a subscription-backed client.

        Raises:
            ValueError: If the backend is unknown, the model is missing, or the
                parameters are out of range.
            RuntimeError: If the CLI is not on PATH.
        """
        if backend not in _BACKENDS:
            msg = f"unknown backend {backend!r}; available: {', '.join(sorted(_BACKENDS))}"
            raise ValueError(msg)
        if not model:
            msg = (
                f"the {backend} backend needs an explicit `model`: a CLI's default model "
                "depends on the account, the CLI version and the user's config"
            )
            raise ValueError(msg)
        if batch_size < 1:
            msg = f"batch_size must be at least 1, got {batch_size}"
            raise ValueError(msg)
        requested = command or backend
        # Resolve through PATH here rather than at exec time: on Windows these CLIs are
        # installed as `.cmd` shims, which a bare name does not find.
        resolved = shutil.which(requested)
        if resolved is None:
            msg = f"{requested!r} is not on PATH; install the CLI or set `command`"
            raise RuntimeError(msg)

        self.backend = backend
        self.command = resolved
        self._model = model
        self.reasoning_effort = reasoning_effort
        self.batch_size = batch_size
        self.batch_wait_s = batch_wait_s
        self.timeout_s = timeout_s
        self.output_schema = output_schema
        self.extra_args = tuple(extra_args)
        self.workdir = Path(workdir) if workdir else Path(tempfile.gettempdir())
        self._semaphore = asyncio.Semaphore(concurrency)
        self._concurrency = concurrency
        self._pending: dict[str, list[_Pending]] = {}
        self._timers: dict[str, asyncio.Task[None]] = {}
        self._lock = asyncio.Lock()
        self.invocations = 0
        self.answered = 0
        self.resolved_model: str | None = None
        self.notional_cost_usd = 0.0

    @property
    def provider(self) -> str:
        """Provider name, recorded in the manifest."""
        return f"subscription:{self.backend}"

    @property
    def model(self) -> str:
        """The model identifier requested from the CLI."""
        return self._model

    def describe(self) -> dict[str, Any]:
        """Manifest entry, including the facts that make this run non-comparable."""
        return {
            "provider": self.provider,
            "model": self._model,
            "resolved_model": self.resolved_model,
            "command": self.command,
            "reasoning_effort": self.reasoning_effort,
            "batch_size": self.batch_size,
            "concurrency": self._concurrency,
            "output_schema": self.output_schema and self.backend == "codex",
            "billing": "subscription (no per-call cost is available)",
            "notional_cost_usd": round(self.notional_cost_usd, 6),
            "comparable_to_api_runs": self.batch_size == 1,
            "invocations": self.invocations,
            "answers": self.answered,
        }

    async def aclose(self) -> None:
        """Flush anything still queued and cancel pending timers."""
        for timer in list(self._timers.values()):
            timer.cancel()
        self._timers.clear()
        async with self._lock:
            groups = list(self._pending.items())
            self._pending.clear()
        for _, batch in groups:
            await self._run_batch(batch)

    # ------------------------------------------------------------- batching

    async def complete(self, request: LLMRequest) -> LLMResponse:
        """Queue a request and wait for its answer."""
        if self.batch_size == 1:
            return (await self._invoke([request]))[0]

        loop = asyncio.get_running_loop()
        pending = _Pending(request=request, future=loop.create_future())
        key = _group_key(request)
        ready: list[_Pending] | None = None

        async with self._lock:
            group = self._pending.setdefault(key, [])
            group.append(pending)
            if len(group) >= self.batch_size:
                ready = self._pending.pop(key)
                self._cancel_timer(key)
            elif key not in self._timers:
                self._timers[key] = loop.create_task(self._flush_later(key))

        if ready is not None:
            await self._run_batch(ready)
        return await pending.future

    async def _flush_later(self, key: str) -> None:
        """Send a partially filled batch once the wait window elapses."""
        try:
            await asyncio.sleep(self.batch_wait_s)
        except asyncio.CancelledError:  # pragma: no cover - shutdown path
            return
        async with self._lock:
            batch = self._pending.pop(key, [])
            self._timers.pop(key, None)
        if batch:
            await self._run_batch(batch)

    def _cancel_timer(self, key: str) -> None:
        timer = self._timers.pop(key, None)
        if timer is not None:
            timer.cancel()

    async def _run_batch(self, batch: list[_Pending]) -> None:
        """Answer one batch and resolve its futures."""
        if not batch:
            return
        try:
            responses = await self._invoke([item.request for item in batch])
        except Exception as exc:  # a failed batch must never leave its games hanging
            responses = [
                LLMResponse(
                    text="",
                    usage=TokenUsage(cost_usd=None, outcome=CallOutcome.PROVIDER_ERROR),
                    finish_reason=f"error: {type(exc).__name__}: {exc}",
                )
                for _ in batch
            ]
        for item, response in zip(batch, responses, strict=True):
            if not item.future.done():
                item.future.set_result(response)

    # ------------------------------------------------------------ invocation

    async def _invoke(self, requests: Sequence[LLMRequest]) -> list[LLMResponse]:
        """Run the CLI once for a group of requests."""
        first = requests[0]
        schema = first.schema if len(requests) == 1 and self.output_schema else None
        effort = first.reasoning_effort or self.reasoning_effort
        started = time.perf_counter()

        async with self._semaphore:
            self.invocations += 1
            result = await self._run_cli(first.system, _batch_prompt(requests), schema, effort)
        count = len(requests)
        if result.model:
            self.resolved_model = result.model
        if result.notional_cost_usd:
            self.notional_cost_usd += result.notional_cost_usd

        def usage(outcome: CallOutcome) -> TokenUsage:
            # Token counts belong to the whole invocation; a batch splits them evenly.
            return TokenUsage(
                input_tokens=result.input_tokens // count,
                cached_input_tokens=result.cached_input_tokens // count,
                cache_write_tokens=result.cache_write_tokens // count,
                output_tokens=result.output_tokens // count,
                reasoning_tokens=result.reasoning_tokens // count,
                latency_ms=(time.perf_counter() - started) * 1000 / count,
                cost_usd=None,
                outcome=outcome,
            )

        if result.failure is not None:
            return [
                LLMResponse(text="", usage=usage(result.outcome), finish_reason=result.failure)
                for _ in requests
            ]

        answers = _split_answers(result.text, count)
        self.answered += sum(1 for answer in answers if answer is not None)
        return [
            LLMResponse(
                text="" if answer is None else orjson.dumps(answer).decode(),
                payload=answer,
                usage=usage(CallOutcome.OK if answer is not None else CallOutcome.MALFORMED_JSON),
                finish_reason="stop" if answer is not None else "missing_answer",
            )
            for answer in answers
        ]

    async def _run_cli(
        self,
        system: str,
        user: str,
        schema: Mapping[str, Any] | None = None,
        effort: str | None = None,
    ) -> CLIResult:
        """Run the CLI once and parse what it printed."""
        schema_path: Path | None = None
        if self.backend == "claude":
            argv = claude_argv(
                self.command,
                model=self._model,
                effort=effort,
                system=system,
                extra_args=self.extra_args,
            )
            stdin_text = user
        else:
            if schema is not None:
                # mkstemp returns an open descriptor; left open, Windows refuses to let
                # the file be written again or deleted ("used by another process").
                descriptor, name = tempfile.mkstemp(prefix="figgiebench-schema-", suffix=".json")
                os.close(descriptor)
                schema_path = Path(name)
                schema_path.write_bytes(orjson.dumps(dict(schema)))
            argv = codex_argv(
                self.command,
                model=self._model,
                effort=effort,
                schema_path=schema_path,
                extra_args=self.extra_args,
            )
            stdin_text = f"{system}\n\n---\n\n{user}"

        try:
            return await self._execute(argv, stdin_text)
        finally:
            if schema_path is not None:
                schema_path.unlink(missing_ok=True)

    async def _execute(self, argv: Sequence[str], stdin_text: str) -> CLIResult:
        try:
            process = await asyncio.create_subprocess_exec(
                *argv,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=str(self.workdir),
            )
        except OSError as exc:
            return CLIResult.failed(f"cli failed to start: {exc}", CallOutcome.PROVIDER_ERROR)

        try:
            stdout, stderr = await asyncio.wait_for(
                process.communicate(stdin_text.encode("utf-8")), timeout=self.timeout_s
            )
        except TimeoutError:
            # Abandoning the coroutine does not stop the child. A benchmark makes
            # hundreds of these calls, so a leaked CLI process per timeout would
            # exhaust the machine long before the run finished.
            await _terminate(process)
            return CLIResult.failed(f"cli timed out after {self.timeout_s}s", CallOutcome.TIMEOUT)
        except asyncio.CancelledError:
            await _terminate(process)
            raise

        output = stdout.decode("utf-8", "replace")
        parsed = (
            parse_claude_json(output) if self.backend == "claude" else parse_codex_events(output)
        )
        if process.returncode != 0 and (parsed.failure is None or parsed.failure in _SILENT):
            detail = (stderr.decode("utf-8", "replace").strip() or output.strip())[-_DETAIL:]
            return CLIResult.failed(f"cli exited {process.returncode}: {detail}")
        return parsed


# ------------------------------------------------------------ command lines


def codex_argv(
    command: str,
    *,
    model: str,
    effort: str | None,
    schema_path: Path | None,
    extra_args: Sequence[str] = (),
) -> list[str]:
    """The ``codex exec`` command line for one bare, reproducible model call."""
    argv = [
        command,
        "exec",
        "--skip-git-repo-check",
        "--ephemeral",
        "--ignore-user-config",
        "--ignore-rules",
        "--sandbox",
        "read-only",
        "--color",
        "never",
        "--json",
        "--model",
        model,
    ]
    if effort:
        argv.extend(["-c", f'model_reasoning_effort="{effort}"'])
    if schema_path is not None:
        argv.extend(["--output-schema", str(schema_path)])
    argv.extend(extra_args)
    argv.append("-")
    return argv


def claude_argv(
    command: str,
    *,
    model: str,
    effort: str | None,
    system: str,
    extra_args: Sequence[str] = (),
) -> list[str]:
    """The ``claude -p`` command line: no tools, no Claude Code system prompt, no session."""
    argv = [
        command,
        "-p",
        "--model",
        model,
        "--output-format",
        "json",
        "--tools",
        "",
        "--no-session-persistence",
        "--system-prompt",
        system,
    ]
    if effort:
        argv.extend(["--effort", effort])
    argv.extend(extra_args)
    return argv


# ------------------------------------------------------------------ parsing


def parse_codex_events(stdout: str) -> CLIResult:
    """Read ``codex exec --json`` output: the final agent message and the turn's usage."""
    text: str | None = None
    usage: Mapping[str, Any] = {}
    errors: list[str] = []
    for line in stdout.splitlines():
        try:
            event = orjson.loads(line)
        except orjson.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue
        kind = event.get("type")
        if kind == "item.completed":
            item = event.get("item") or {}
            if item.get("type") == "agent_message" and isinstance(item.get("text"), str):
                text = item["text"]
        elif kind == "turn.completed":
            usage = event.get("usage") or {}
        elif kind in {"error", "turn.failed"}:
            message = event.get("message") or (event.get("error") or {}).get("message")
            if message:
                errors.append(str(message))

    if text is None:
        if not errors:
            return CLIResult.failed(_CODEX_SILENT, CallOutcome.PROVIDER_ERROR)
        return CLIResult.failed(f"codex: {errors[-1][:_DETAIL]}")
    total_input = _int(usage.get("input_tokens"))
    cached = _int(usage.get("cached_input_tokens"))
    return CLIResult(
        text=text,
        input_tokens=max(0, total_input - cached),
        cached_input_tokens=cached,
        cache_write_tokens=_int(usage.get("cache_write_input_tokens")),
        output_tokens=_int(usage.get("output_tokens")),
        reasoning_tokens=_int(usage.get("reasoning_output_tokens")),
    )


def parse_claude_json(stdout: str) -> CLIResult:
    """Read ``claude -p --output-format json`` output."""
    try:
        payload = orjson.loads(stdout)
    except orjson.JSONDecodeError:
        payload = None
    if not isinstance(payload, dict):
        stripped = stdout.strip()
        if not stripped:
            return CLIResult.failed(_CLAUDE_SILENT, CallOutcome.PROVIDER_ERROR)
        return CLIResult(text=stripped)

    result = payload.get("result")
    if payload.get("is_error") or payload.get("subtype") not in {None, "success"}:
        reason = result if isinstance(result, str) and result else payload.get("subtype")
        return CLIResult.failed(f"claude: {str(reason)[:_DETAIL]}")

    usage = payload.get("usage") or {}
    details = usage.get("output_tokens_details") or {}
    cost = payload.get("total_cost_usd")
    return CLIResult(
        text=result if isinstance(result, str) else "",
        input_tokens=_int(usage.get("input_tokens")),
        cached_input_tokens=_int(usage.get("cache_read_input_tokens")),
        cache_write_tokens=_int(usage.get("cache_creation_input_tokens")),
        output_tokens=_int(usage.get("output_tokens")),
        reasoning_tokens=_int(details.get("thinking_tokens")),
        model=_main_model(payload.get("modelUsage")),
        notional_cost_usd=float(cost) if isinstance(cost, int | float) else None,
    )


def _main_model(model_usage: object) -> str | None:
    """The model that did the work, ignoring the small side calls the CLI makes itself."""
    if not isinstance(model_usage, dict) or not model_usage:
        return None

    def volume(name: str) -> int:
        entry = model_usage.get(name) or {}
        return sum(
            _int(entry.get(key))
            for key in (
                "inputTokens",
                "outputTokens",
                "cacheReadInputTokens",
                "cacheCreationInputTokens",
            )
        )

    candidates = [name for name in model_usage if "haiku" not in name] or list(model_usage)
    return str(max(candidates, key=volume))


def classify_failure(message: str) -> CallOutcome:
    """Map a CLI failure message to the outcome the runner acts on."""
    lowered = message.lower()
    if "timed out" in lowered:
        return CallOutcome.TIMEOUT
    if any(marker in lowered for marker in _ACCOUNT_MARKERS):
        return CallOutcome.ACCOUNT_LIMITED
    if any(marker in lowered for marker in _UNAVAILABLE_MARKERS):
        return CallOutcome.UNAVAILABLE_MODEL
    if "429" in lowered or "rate limit" in lowered or "overloaded" in lowered:
        return CallOutcome.RATE_LIMITED
    return CallOutcome.PROVIDER_ERROR


def _int(value: object) -> int:
    return int(value) if isinstance(value, int | float) and not isinstance(value, bool) else 0


async def _terminate(process: asyncio.subprocess.Process) -> None:
    """Stop a child process and reap it, escalating to a kill if it ignores the first."""
    if process.returncode is not None:
        return
    with suppress(ProcessLookupError):
        process.terminate()
    try:
        await asyncio.wait_for(process.wait(), timeout=5.0)
    except TimeoutError:
        with suppress(ProcessLookupError):
            process.kill()
        with suppress(TimeoutError):
            await asyncio.wait_for(process.wait(), timeout=5.0)


def _group_key(request: LLMRequest) -> str:
    """Requests batch together only when the whole task framing matches."""
    return sha256_text(
        "\x1f".join(
            [
                request.system,
                orjson.dumps(request.schema, option=orjson.OPT_SORT_KEYS).decode(),
                str(request.max_output_tokens),
                str(request.reasoning_effort),
            ]
        )
    )


def _batch_prompt(requests: Sequence[LLMRequest]) -> str:
    """Render several independent positions as one prompt."""
    if len(requests) == 1:
        return (
            f"{requests[0].user}\n\n"
            "Reply with a single JSON object matching this schema and nothing else:\n"
            f"{orjson.dumps(requests[0].schema, option=orjson.OPT_INDENT_2).decode()}"
        )

    parts = [
        f"You are given {len(requests)} INDEPENDENT positions from different games.",
        "They share no history and no players. Decide each one on its own; do not let",
        "one position influence another.",
        "",
        "Answer with a single JSON object of the form",
        '{"answers": {"1": <decision>, "2": <decision>, ...}}',
        f"with one entry per position, numbered 1 to {len(requests)}, where each",
        "<decision> matches this schema exactly:",
        orjson.dumps(requests[0].schema, option=orjson.OPT_INDENT_2).decode(),
        "",
        "Output the JSON object and nothing else.",
    ]
    for index, request in enumerate(requests, start=1):
        parts.extend(["", f"### Position {index}", request.user])
    return "\n".join(parts)


def _split_answers(text: str, expected: int) -> list[dict[str, Any] | None]:
    """Recover one decision per position from a batched response."""
    from figgiebench.agents.llm.schema import extract_json_object  # noqa: PLC0415

    payload = extract_json_object(text)
    if payload is None:
        return [None] * expected
    if expected == 1:
        inner = payload.get("answers")
        if isinstance(inner, dict) and len(inner) == 1:
            only = next(iter(inner.values()))
            return [only if isinstance(only, dict) else None]
        return [payload]

    answers = payload.get("answers")
    if not isinstance(answers, dict):
        return [None] * expected
    result: list[dict[str, Any] | None] = []
    for index in range(1, expected + 1):
        value = answers.get(str(index), answers.get(index))
        result.append(value if isinstance(value, dict) else None)
    return result

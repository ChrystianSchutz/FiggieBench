"""The ``figgiebench`` command line."""

from __future__ import annotations

import asyncio
import math
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

import orjson
import polars as pl
import typer
from httpx import HTTPError
from rich.console import Console
from rich.table import Table

from figgiebench import BENCHMARK_VERSION, __version__
from figgiebench.agents.registry import available_agents
from figgiebench.engine.game import GameResult
from figgiebench.evaluation.analysis import Analysis, analyze_run
from figgiebench.evaluation.ratings import rate_league
from figgiebench.evaluation.report import render_report
from figgiebench.runner.artifacts import (
    RunWriter,
    load_game_records,
    write_provider_diagnostics,
)
from figgiebench.runner.config import BenchmarkConfig, load_config
from figgiebench.runner.quality import check_quality
from figgiebench.runner.replay import find_record, replay_record
from figgiebench.runner.routes import capture_routes
from figgiebench.runner.tournament import BenchmarkRunner, estimate_run
from figgiebench.runner.validation import validate_runtime

app = typer.Typer(
    name="figgiebench",
    help="Benchmark LLM agents in Jane Street's Figgie market game.",
    no_args_is_help=True,
    add_completion=False,
)
# Redirected output (a log file, CI) has no terminal width; rich would fall back to 80
# columns and elide every cell of the wide leaderboard.
console = Console(width=None if sys.stdout.isatty() else 240)

ConfigArg = Annotated[Path, typer.Argument(help="Path to a benchmark YAML config.")]
RunDirArg = Annotated[Path, typer.Argument(help="Run directory produced by `run`.")]


@app.callback()
def _root(
    version: Annotated[bool, typer.Option("--version", help="Print versions and exit.")] = False,
) -> None:
    """Root options."""
    if version:
        console.print(f"figgiebench {__version__} (benchmark {BENCHMARK_VERSION})")
        raise typer.Exit


# ------------------------------------------------------------------ commands


@app.command()
def agents() -> None:
    """List the agent types a config may reference."""
    table = Table(title="Registered agents")
    table.add_column("type", style="bold")
    for name in available_agents():
        table.add_row(name)
    console.print(table)


@app.command()
def validate(config: ConfigArg) -> None:
    """Check that a config is well formed and every reference resolves."""
    parsed = _load(config)
    validate_runtime(parsed)
    console.print(f"[green]OK[/green] {config}")
    console.print(f"  name          {parsed.name}")
    console.print(f"  config hash   {parsed.config_hash()[:16]}")
    console.print(f"  populations   {', '.join(p.name for p in parsed.populations)}")
    console.print(f"  deals         {parsed.deals}")
    console.print(
        f"  games         {parsed.total_games}"
        f" ({'with' if parsed.seat_rotation else 'without'} seat rotation)"
    )
    if not parsed.seat_rotation:
        console.print(
            "  [yellow]warning[/yellow] seat rotation is off: paired comparisons "
            "will be far noisier"
        )
    _warn_mean_cost_admission(parsed)


def _warn_mean_cost_admission(parsed: BenchmarkConfig) -> None:
    """Say when a dollar cap admits in-flight calls at mean cost, not a worst-case reservation."""
    if parsed.budget.max_cost_usd is not None and parsed.budget.max_call_cost_usd is None:
        console.print(
            "  [yellow]warning[/yellow] budget.max_cost_usd without budget.max_call_cost_usd: "
            "in-flight calls are admitted at the mean observed cost and unknown charges "
            "do not halt the run"
        )


@app.command()
def estimate(config: ConfigArg) -> None:
    """Project the size and cost of a run before starting it."""
    parsed = _load(config)
    projection = estimate_run(parsed)
    table = Table(title=f"Estimate: {parsed.name}")
    table.add_column("quantity")
    table.add_column("value", justify="right")
    table.add_row("games", str(projection["games"]))
    table.add_row("decisions per game", str(projection["decisions_per_game"]))
    table.add_row("total decisions", f"{projection['total_decisions']:,}")
    table.add_row("model-backed seats per game", str(projection["llm_seats_per_game"]))
    table.add_row("estimated model calls", f"{projection['estimated_model_calls']:,}")
    for key, value in projection["budget"].items():
        table.add_row(key, "unlimited" if value is None else str(value))
    console.print(table)
    console.print(
        "\nCall counts are an upper bound: they assume every decision opportunity is "
        "taken. Dollar cost depends on your provider's prices and on prompt caching, "
        "so set [bold]budget.max_cost_usd[/bold] rather than trusting an estimate."
    )


@app.command()
def run(
    config: ConfigArg,
    output: Annotated[
        Path | None, typer.Option("--output", "-o", help="Run directory (default: results/).")
    ] = None,
    quiet: Annotated[bool, typer.Option("--quiet", "-q", help="Suppress progress.")] = False,
    resume: Annotated[
        bool,
        typer.Option(
            "--resume",
            help="Continue an interrupted run in the -o directory, skipping its scorable games.",
        ),
    ] = False,
) -> None:
    """Play a benchmark, writing each game to disk as soon as it finishes."""
    parsed = _load(config)
    directory = output or Path("results") / f"{parsed.name}-{_timestamp()}"
    _run_config(parsed, directory, quiet=quiet, resume=resume)


def _run_config(parsed: BenchmarkConfig, directory: Path, *, quiet: bool, resume: bool) -> None:
    """Execute a frozen config with automatic preflight and preserved spend."""
    validate_runtime(parsed)
    _warn_mean_cost_admission(parsed)
    writer = RunWriter(directory)
    if resume and not (directory / "manifest.json").exists():
        console.print("[red]cannot resume without an existing experiment manifest[/red]")
        raise typer.Exit(code=1)
    if writer.has_games and not resume:
        console.print(
            f"[red]{directory} already holds games[/red]: pass --resume to continue that run, "
            "or choose another --output"
        )
        raise typer.Exit(code=1)

    sha, dirty = _git_state()
    if parsed.require_clean_git and (dirty is not False or sha is None):
        console.print("[red]a clean Git commit is required for this experiment[/red]")
        raise typer.Exit(code=1)
    runner = BenchmarkRunner(parsed, git_sha=sha, git_dirty=dirty)
    skip = (
        _prepare_resume(writer, runner)
        if resume and (writer.path / "manifest.json").exists()
        else frozenset()
    )
    if dirty:
        console.print(
            "[yellow]warning:[/yellow] uncommitted changes in the working tree; the manifest "
            "records git_dirty=true"
        )

    if parsed.preflight.enabled and not resume:
        _automatic_preflight(parsed, directory, runner, quiet=quiet)

    writer.start(runner.outcome.manifest(), resume=resume)
    console.print(f"[bold]{parsed.name}[/bold]: {parsed.total_games} games -> {directory}")
    interrupted = _play(runner, writer, skip, quiet=quiet)
    path = writer.finalize(runner.outcome.manifest())
    _print_run_summary(runner, writer, resume_hint=f"figgiebench run CONFIG -o {directory}")

    if writer.scorable_games:
        try:
            analysis = _analyze_and_write(
                path,
                bootstrap_samples=parsed.evaluation.bootstrap_samples,
                confidence_level=parsed.evaluation.confidence_level,
            )
        except ValueError as exc:
            console.print(f"[yellow]no leaderboard:[/yellow] {exc}")
        else:
            _print_leaderboard(analysis)
    console.print(f"\nartefacts: {path}")
    if interrupted:
        raise typer.Exit(code=130)
    if runner.outcome.status != "completed" or writer.void_games:
        raise typer.Exit(code=2)
    if parsed.preflight.enabled:
        quality = check_quality(
            path,
            [agent.id for agent in parsed.agents if agent.type == "llm"],
            parsed.preflight.quality,
        )
        if not quality["passed"]:
            console.print(f"[red]quality gate failed:[/red] {quality['failures']}")
            raise typer.Exit(code=3)


def _automatic_preflight(
    parsed: BenchmarkConfig, directory: Path, runner: BenchmarkRunner, *, quiet: bool
) -> None:
    """Play a separate sample with final settings before admitting the full run."""
    try:
        capture_routes(parsed, directory)
    except (ValueError, OSError, HTTPError) as exc:
        console.print(f"[red]route/budget check failed:[/red] {exc}")
        raise typer.Exit(code=1) from None
    payload = parsed.model_dump(mode="json")
    payload.update(
        name=f"{parsed.name}-preflight",
        deals=parsed.preflight.deals,
        seed_start=parsed.preflight.seed_start,
        concurrency=parsed.preflight.concurrency or parsed.concurrency,
    )
    payload["preflight"]["enabled"] = False
    payload["populations"] = [
        {**population, "deal_indices": None}
        for population in payload["populations"]
        if parsed.preflight.populations is None
        or population["name"] in parsed.preflight.populations
    ]
    payload["preflight"]["populations"] = None
    payload["budget"]["max_cost_usd"] = min(
        parsed.preflight.max_cost_usd, parsed.budget.max_cost_usd or parsed.preflight.max_cost_usd
    )
    preliminary = BenchmarkConfig.model_validate(payload)
    preflight_path = directory / "preflight"
    _run_config(preliminary, preflight_path, quiet=quiet, resume=False)
    quality = check_quality(
        preflight_path,
        [agent.id for agent in parsed.agents if agent.type == "llm"],
        parsed.preflight.quality,
    )
    if not quality["passed"]:
        console.print(f"[red]preflight failed; final run not started:[/red] {quality['failures']}")
        raise typer.Exit(code=3)
    budget = orjson.loads((preflight_path / "manifest.json").read_bytes())["budget"]
    if parsed.preflight.max_projected_cost_usd is not None:
        projection = _preflight_cost_projection(parsed, quality, budget)
        (directory / "cost-projection.json").write_bytes(
            orjson.dumps(projection, option=orjson.OPT_INDENT_2)
        )
        if not projection["passed"]:
            console.print(
                "[red]preflight cost projection exceeds registered allowance; "
                "final run not started[/red]"
            )
            raise typer.Exit(code=3)
    runner.budget_carryover = budget
    runner.outcome.budget_carryover = budget
    runner.budget.restore(
        spent_usd=budget["spent_usd"],
        calls=budget["calls"],
        priced_calls=budget["priced_calls"],
        unpriced_calls=budget["unpriced_calls"],
        games=0,
    )


def _preflight_cost_projection(
    config: BenchmarkConfig, quality: dict[str, Any], budget: dict[str, Any]
) -> dict[str, Any]:
    """Project all planned calls from measured preflight means, with declared margin."""
    if config.market.scheduler.value != "round_robin" or config.market.max_decisions is None:
        msg = "preflight dollar projection requires finite round-robin decisions"
        raise ValueError(msg)
    calls_per_seat = math.ceil(config.market.max_decisions / config.rules.num_players)
    plans = BenchmarkRunner(config).plan()
    models = {}
    for agent, row in quality["models"].items():
        calls = sum(agent in plan.seating for plan in plans) * calls_per_seat
        models[agent] = {
            "planned_calls": calls,
            "observed_mean_call_usd": row["known_cost_usd"] / row["calls"],
            "projected_final_cost_usd": calls * row["known_cost_usd"] / row["calls"],
        }
    expected = sum(row["projected_final_cost_usd"] for row in models.values())
    guarded = float(budget["spent_usd"]) + expected * config.preflight.projection_safety_factor
    ceiling = min(
        config.preflight.max_projected_cost_usd or float("inf"),
        config.budget.max_cost_usd or float("inf"),
    )
    return {
        "models": models,
        "expected_final_cost_usd": expected,
        "preflight_cost_usd": budget["spent_usd"],
        "guarded_total_cost_usd": guarded,
        "safety_factor": config.preflight.projection_safety_factor,
        "ceiling_usd": ceiling,
        "passed": guarded <= ceiling,
        "note": "Planning estimate, not a guaranteed future price; hard budget still applies.",
    }


@app.command()
def production(
    *,
    budget_usd: Annotated[
        float,
        typer.Option(
            "--budget-usd", min=0.01, help="Total allowance including preflight; required."
        ),
    ],
    config: Annotated[Path, typer.Option("--config")] = Path("configs/production/bridge-sol.yaml"),
    output: Annotated[Path | None, typer.Option("--output", "-o")] = None,
    pilot_deals: Annotated[
        int | None,
        typer.Option(
            "--pilot-deals", min=20, max=199, help="Variance/cost pilot on separate seeds."
        ),
    ] = None,
    quiet: Annotated[bool, typer.Option("--quiet", "-q")] = False,
    check_only: Annotated[
        bool, typer.Option("--check", help="Check routes, prices and funds without model calls.")
    ] = False,
) -> None:
    """Run the expensive registered lineup after clean-code and reliability gates."""
    parsed = _load(config)
    if (
        not parsed.require_clean_git
        or not parsed.preflight.enabled
        or not parsed.seat_rotation
        or parsed.deals < 10
        or parsed.budget.max_call_cost_usd is None
    ):
        console.print(
            "[red]production requires clean Git, preflight, seat rotation, >=10 deals "
            "and a conservative budget.max_call_cost_usd reservation[/red]"
        )
        raise typer.Exit(code=1)
    payload = parsed.model_dump(mode="json")
    payload["budget"]["max_cost_usd"] = budget_usd
    if pilot_deals is not None:
        payload["name"] = f"{parsed.name}-variance-pilot"
        payload["deals"] = pilot_deals
        payload["seed_start"] = parsed.seed_start - 10_000
        payload["notes"] = f"Variance/cost pilot; {pilot_deals} independent deals. " + parsed.notes
    run_kind = "variance-pilot" if pilot_deals is not None else "production"
    configured = BenchmarkConfig.model_validate(payload)
    directory = output or Path("results") / f"{run_kind}-{_timestamp()}"
    if check_only:
        validate_runtime(configured)
        sha, dirty = _git_state()
        if dirty is not False or sha is None:
            console.print("[red]a clean Git commit is required for production checks[/red]")
            raise typer.Exit(code=1)
        try:
            capture_routes(configured, directory)
        except (ValueError, OSError, HTTPError) as exc:
            console.print(f"[red]route/budget check failed:[/red] {exc}")
            raise typer.Exit(code=1) from None
        console.print("Routes, features, reservations and funds checked; zero model calls.")
        return
    _run_config(
        configured,
        directory,
        quiet=quiet,
        resume=False,
    )


def _prepare_resume(writer: RunWriter, runner: BenchmarkRunner) -> frozenset[str]:
    """Load an earlier attempt, carry its spend into the budget, and return games to skip."""
    try:
        state = writer.prepare_resume(runner.config.config_hash(), provenance=runner.provenance)
    except ValueError as exc:
        console.print(f"[red]cannot resume:[/red] {exc}")
        raise typer.Exit(code=1) from None
    previous = orjson.loads((writer.path / "manifest.json").read_bytes())
    runner.budget_carryover = dict(previous.get("budget_carryover") or {})
    runner.outcome.budget_carryover = runner.budget_carryover
    runner.budget.restore(
        spent_usd=state.spent_usd + float(runner.budget_carryover.get("spent_usd", 0)),
        calls=state.calls + int(runner.budget_carryover.get("calls", 0)),
        priced_calls=state.priced_calls + int(runner.budget_carryover.get("priced_calls", 0)),
        unpriced_calls=state.unpriced_calls + int(runner.budget_carryover.get("unpriced_calls", 0)),
        games=len(state.completed_ids),
    )
    if state.unresolved_calls or (
        runner.config.budget.max_call_cost_usd is not None and state.unpriced_calls
    ):
        console.print(
            f"[red]cannot resume:[/red] {state.unresolved_calls} calls have unknown "
            "completion/billing; reconcile calls.jsonl with provider billing first"
        )
        raise typer.Exit(code=1)
    console.print(
        f"resuming: {len(state.completed_ids)} scorable games on record, "
        f"${state.spent_usd:.4f} over {state.calls} calls already spent; "
        f"{state.void_games} void game(s) will be replayed"
        + (f"; dropped {state.torn_lines} torn line" if state.torn_lines else "")
    )
    return state.completed_ids


@app.command()
def ratings(
    run_dir: RunDirArg,
    anchor: Annotated[str, typer.Option("--anchor")] = "fundamentalist",
    samples: Annotated[int, typer.Option("--samples", min=100)] = 1000,
    with_run: Annotated[list[Path] | None, typer.Option("--with-run")] = None,
) -> None:
    """Write Elo-scale exploratory ratings; require a complete, clean rotated run."""
    try:
        frames, manifests = _rating_frames([run_dir, *(with_run or [])])
        result = rate_league(frames, anchor=anchor, samples=samples)
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from None
    result["config_hashes"] = [manifest["config_hash"] for manifest in manifests]
    result["provenance"] = manifests[0]["provenance"]
    path = run_dir / "ratings.json"
    path.write_bytes(orjson.dumps(result, option=orjson.OPT_INDENT_2))
    table = Table(title="Exploratory Elo-scale Bradley-Terry ratings")
    for column in ["agent", "rating", "95% deal-cluster interval", "games"]:
        table.add_column(column)
    for row in result["ratings"]:
        table.add_row(
            row["agent_id"],
            f"{row['rating']:.0f}",
            f"[{row['low']:.0f}, {row['high']:.0f}]",
            str(row["games"]),
        )
    console.print(table)
    console.print(f"{result['independent_deals']} independent deal seeds; {path}")
    console.print(result["limitations"])


def _rating_frames(paths: list[Path]) -> tuple[pl.DataFrame, list[dict[str, Any]]]:
    """Join checked phases without duplicate games or changed bridge treatments."""
    if len({path.resolve() for path in paths}) != len(paths):
        msg = "duplicate rating run directories would double-count matches"
        raise ValueError(msg)
    frames = []
    manifests = []
    treatments: dict[str, Any] = {}
    identity: dict[str, Any] | None = None
    for index, path in enumerate(paths):
        manifest = orjson.loads((path / "manifest.json").read_bytes())
        config = manifest["config"]
        if (
            manifest.get("status") != "completed"
            or manifest.get("git_dirty") is not False
            or manifest.get("void_games", 0)
            or not config["seat_rotation"]
        ):
            msg = "ratings require complete clean runs with all seat rotations"
            raise ValueError(msg)
        if config["preflight"]["enabled"]:
            quality = path / "quality.json"
            if not quality.exists() or not orjson.loads(quality.read_bytes())["passed"]:
                msg = "ratings require a passed final quality gate"
                raise ValueError(msg)
        current = {
            "rules": config["rules"],
            "market": config["market"],
            "source": manifest["provenance"]["source_sha256"],
        }
        if identity is not None and current != identity:
            msg = "rating phases must use identical source, rules and market settings"
            raise ValueError(msg)
        identity = current
        for spec in config["agents"]:
            params = dict(spec["params"])
            if spec["type"] == "llm":
                params.setdefault("max_input_bytes", 50000)
            treatment = {"type": spec["type"], "params": params}
            if spec["id"] in treatments and treatments[spec["id"]] != treatment:
                msg = f"changed bridge treatment for {spec['id']}; use a distinct agent id"
                raise ValueError(msg)
            treatments[spec["id"]] = treatment
        frame = pl.read_parquet(path / "games.parquet")
        frames.append(
            frame.with_columns(
                (pl.lit(f"phase-{index}:") + pl.col("game_id")).alias("game_id"),
                (pl.lit(f"phase-{index}:") + pl.col("block_id")).alias("block_id"),
            )
        )
        manifests.append(manifest)
    return pl.concat(frames, how="diagonal_relaxed"), manifests


@app.command("reconcile-call")
def reconcile_call(
    run_dir: RunDirArg,
    call_id: Annotated[str, typer.Option("--call-id")],
    cost_usd: Annotated[float, typer.Option("--cost-usd", min=0)],
    evidence: Annotated[str, typer.Option("--evidence", help="Provider billing record reference.")],
) -> None:
    """Record a verified external charge for a call interrupted before its receipt."""
    try:
        RunWriter(run_dir).reconcile_call(call_id, cost_usd, evidence=evidence)
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from None
    console.print("billing evidence recorded; the missing model answer remains unknown")


def _play(runner: BenchmarkRunner, writer: RunWriter, skip: frozenset[str], *, quiet: bool) -> bool:
    """Run the benchmark to its end; return whether it was interrupted with Ctrl+C."""
    try:
        with console.status("running...") as status:

            def progress(done: int, total: int, result: GameResult) -> None:
                status.update(f"game {done}/{total} ({result.game_id})")

            asyncio.run(runner.run(progress=None if quiet else progress, sink=writer, skip=skip))
    except KeyboardInterrupt:
        runner.outcome.interrupted = True
        return True
    return False


def _print_run_summary(runner: BenchmarkRunner, writer: RunWriter, *, resume_hint: str) -> None:
    """Say how the run ended and what is on disk."""
    outcome = runner.outcome
    if outcome.interrupted:
        console.print(
            "[yellow]interrupted:[/yellow] every finished game is saved; continue with "
            f"`{resume_hint} --resume`"
        )
    if outcome.budget.stop_reason:
        console.print(f"[yellow]stopped early:[/yellow] {outcome.budget.stop_reason}")
    if outcome.failed_games:
        console.print(
            f"[red]{len(outcome.failed_games)} game(s) crashed[/red]; see failed-games.jsonl"
        )
    console.print(
        f"[green]done[/green] {outcome.completed_games}/{len(outcome.plans)} games "
        f"({writer.scorable_games} scorable, {writer.void_games} void) "
        f"in {outcome.duration_s:.1f}s, ${outcome.budget.spent_usd:.4f} over "
        f"{outcome.budget.calls} model calls"
    )


@app.command()
def analyze(
    run_dir: RunDirArg,
    bootstrap: Annotated[int, typer.Option(help="Bootstrap replicates.")] = 10_000,
    level: Annotated[float, typer.Option(help="Confidence level.")] = 0.95,
) -> None:
    """Recompute summary.json, leaderboard.csv and report.md for a run."""
    analysis = _analyze_and_write(run_dir, bootstrap_samples=bootstrap, confidence_level=level)
    _print_leaderboard(analysis)
    console.print(f"\nwrote summary.json, leaderboard.csv and report.md to {run_dir}")


@app.command()
def leaderboard(run_dir: RunDirArg) -> None:
    """Print the leaderboard for an analysed run."""
    path = Path(run_dir) / "leaderboard.csv"
    if not path.exists():
        console.print(f"[red]no leaderboard.csv in {run_dir}[/red]; run `analyze` first")
        raise typer.Exit(code=1)
    _print_frame(pl.read_csv(path), title=f"Leaderboard: {run_dir}")


@app.command()
def replay(
    run_dir: RunDirArg,
    game_id: Annotated[
        str | None, typer.Option("--game-id", help="Which game (default: the first).")
    ] = None,
) -> None:
    """Replay a stored game and verify it reproduces the recorded balances."""
    record = find_record(run_dir, game_id)
    result = asyncio.run(replay_record(record, verify=True))
    console.print(
        f"[green]replay verified[/green] {result.game_id}: "
        f"goal={result.settlement.goal_suit.value}, {len(result.trades)} trades"
    )
    table = Table(title="Final balances")
    for column in ("player", "cash", "goal cards", "wealth", "P&L"):
        table.add_column(column, justify="right" if column != "player" else "left")
    for outcome in result.outcomes:
        table.add_row(
            outcome.player_id,
            str(outcome.final_cash),
            str(outcome.goal_cards),
            str(outcome.final_wealth),
            f"{outcome.net_profit:+d}",
        )
    console.print(table)


@app.command("inspect-game")
def inspect_game(
    run_dir: RunDirArg,
    game_id: Annotated[
        str | None, typer.Option("--game-id", help="Which game (default: the first).")
    ] = None,
    events: Annotated[int, typer.Option(help="How many events to show.")] = 40,
) -> None:
    """Show the deal, the tape and the settlement of one stored game."""
    record = find_record(run_dir, game_id)
    console.print(f"[bold]{record['game_id']}[/bold]  seed={record['seed']}")
    deal = record["deal"]
    console.print(
        f"deck {deal['deck_counts']}, common={deal['common_suit']}, "
        f"goal={deal['goal_suit']} ({deal['goal_size']} cards)"
    )
    table = Table(title="Seats")
    for column in ("seat", "player", "initial hand", "final hand", "goal", "P&L"):
        table.add_column(column)
    for outcome in record["outcomes"]:
        table.add_row(
            str(outcome["seat"]),
            outcome["player_id"],
            _compact(outcome["initial_hand"]),
            _compact(outcome["final_hand"]),
            str(outcome["goal_cards"]),
            f"{outcome['net_profit']:+d}",
        )
    console.print(table)

    tape = [event for event in record["events"] if event["event_type"] == "trade"][:events]
    if tape:
        trades = Table(title=f"Tape (first {len(tape)})")
        for column in ("t (s)", "suit", "price", "buyer", "seller"):
            trades.add_column(column)
        for event in tape:
            trades.add_row(
                f"{event['sim_time_ms'] / 1000:.1f}",
                str(event["suit"]),
                str(event["price"]),
                str(event["buyer"]),
                str(event["seller"]),
            )
        console.print(trades)


@app.command()
def compare(
    run_dir: RunDirArg,
    left: Annotated[str, typer.Argument(help="First agent id.")],
    right: Annotated[str, typer.Argument(help="Second agent id.")],
) -> None:
    """Show the paired difference between two agents in a run."""
    analysis = analyze_run(run_dir)
    key = (left, right) if (left, right) in analysis.pairwise else (right, left)
    if key not in analysis.pairwise:
        console.print(f"[red]{left} and {right} share no rotation blocks in this run[/red]")
        raise typer.Exit(code=1)
    interval = analysis.pairwise[key]
    sign = 1 if key == (left, right) else -1
    console.print(
        f"[bold]{left}[/bold] - [bold]{right}[/bold] = "
        f"{sign * interval.point:+.2f} chips/game "
        f"[{sign * interval.high if sign < 0 else interval.low:+.2f}, "
        f"{sign * interval.low if sign < 0 else interval.high:+.2f}] "
        f"at {int(interval.level * 100)}% over {interval.blocks} blocks"
    )
    adjusted = analysis.pairwise_adjusted_p.get(key)
    if adjusted is not None:
        console.print(f"Holm-adjusted p = {adjusted:.4f}")
    if not interval.excludes_zero:
        console.print("[yellow]The interval covers zero: this run does not separate them.[/yellow]")


# ------------------------------------------------------------------ helpers


def _load(path: Path) -> BenchmarkConfig:
    """Load a config, reporting validation errors without a traceback."""
    try:
        parsed = load_config(path)
        validate_runtime(parsed)
        return parsed
    except FileNotFoundError:
        console.print(f"[red]no such config:[/red] {path}")
        raise typer.Exit(code=1) from None
    except (ValueError, TypeError, KeyError) as exc:
        console.print(f"[red]invalid config {path}:[/red]\n{exc}")
        raise typer.Exit(code=1) from None


def _analyze_and_write(
    directory: Path, *, bootstrap_samples: int, confidence_level: float
) -> Analysis:
    """Analyse a run and write the derived artefacts."""
    write_provider_diagnostics(directory)
    analysis = analyze_run(
        directory, bootstrap_samples=bootstrap_samples, confidence_level=confidence_level
    )
    path = Path(directory)
    manifest: dict[str, Any] = {}
    manifest_path = path / "manifest.json"
    if manifest_path.exists():
        manifest = orjson.loads(manifest_path.read_bytes())
    (path / "summary.json").write_bytes(
        orjson.dumps(analysis.as_dict(), option=orjson.OPT_INDENT_2)
    )
    analysis.leaderboard_frame().write_csv(path / "leaderboard.csv")
    (path / "report.md").write_text(render_report(analysis, manifest), encoding="utf-8")
    return analysis


def _print_leaderboard(analysis: Analysis) -> None:
    """Render the leaderboard to the console."""
    for warning in analysis.warnings:
        console.print(f"[yellow]warning:[/yellow] {warning}")
    _print_frame(analysis.leaderboard_frame(), title="Leaderboard")


def _print_frame(frame: pl.DataFrame, *, title: str) -> None:
    table = Table(title=title)
    for column in frame.columns:
        table.add_column(column, justify="right" if column != "agent" else "left")
    for row in frame.iter_rows():
        table.add_row(*("" if value is None else str(value) for value in row))
    console.print(table)


def _compact(hand: dict[str, int]) -> str:
    """Render a hand as ``S4/C2/H2/D2``."""
    return "/".join(f"{suit[0].upper()}{count}" for suit, count in hand.items())


def _timestamp() -> str:
    return datetime.now(tz=UTC).strftime("%Y%m%d-%H%M%S")


def _git_state() -> tuple[str | None, bool | None]:
    """Current commit and whether tracked files differ from it; ``None`` outside git.

    A commit alone does not identify the code that ran if the tree was dirty.
    """
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"],  # noqa: S607 - git resolved from PATH by design
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        status = subprocess.run(
            ["git", "status", "--porcelain"],  # noqa: S607
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None, None
    sha = head.stdout.strip() or None
    if sha is None or status.returncode != 0:
        return sha, None
    return sha, bool(status.stdout.strip())


def _game_ids(run_dir: Path) -> list[str]:
    """Game ids present in a run directory."""
    return [str(record["game_id"]) for record in load_game_records(run_dir)]


if __name__ == "__main__":  # pragma: no cover
    app()

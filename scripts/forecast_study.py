"""Frozen predictive modeling experiment and prospective trading test."""

import argparse
import asyncio
import hashlib
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from scripts.solver_study import write_json
from scripts.write_run_note import write_note

from figgiebench.agents import build_agent
from figgiebench.agents.base import BaseAgent, Decision
from figgiebench.engine import GameConfig, MarketConfig, Scheduler, run_game
from figgiebench.engine.actions import Action, Buy, NoOp, Sell, Side
from figgiebench.engine.cards import Suit, SuitCounts
from figgiebench.engine.config import GameContext
from figgiebench.engine.events import PublicEvent, QuotePosted, Trade
from figgiebench.engine.state import Observation
from figgiebench.inference.posterior import posterior_from_hand
from figgiebench.runner.provenance import implementation_provenance

type Array = NDArray[np.float64]
type Json = dict[str, Any]
LINES = (
    ("fundamentalist", "spread", "pickoff", "seller"),
    ("noise", "tilt", "seller", "hoarder"),
    ("adaptive", "fundamentalist", "bottom_feeder", "spread"),
)
MODELS = ("uniform", "hand", "tape", "combined")
CLOCK = (0, 32000, 64000, 96000)
MARKET = GameConfig(
    market=MarketConfig(
        scheduler=Scheduler.ROUND_ROBIN, round_robin_interval_ms=1000, max_decisions=96
    )
)
RIDGES = (0.001, 0.01, 0.1)
SPLITS = {
    "train": (3100000, 256),
    "validation": (3200000, 64),
    "test": (3300000, 128),
    "play": (3400000, 64),
}


def hand_log(hand: SuitCounts) -> Array:
    p = posterior_from_hand(hand).goal_probabilities().as_array()
    return np.asarray(np.log(np.maximum(p, 1e-15)), dtype=np.float64)


class Tape:
    """Six public quote/trade summaries per candidate and per partner suit."""

    def __init__(self) -> None:
        self.count = np.zeros((4, 3))
        self.price = np.zeros((4, 3))

    def observe(self, event: PublicEvent) -> None:
        if isinstance(event, QuotePosted):
            col = 0 if event.side == Side.BID else 1
        elif isinstance(event, Trade):
            col = 2
        else:
            return
        i = event.suit.order
        self.count[i, col] += 1
        self.price[i, col] += np.log1p(event.price)

    def features(self) -> Array:
        own = np.column_stack((np.log1p(self.count), self.price / np.maximum(1, self.count)))
        return np.column_stack((own, own[[s.counterpart.order for s in Suit]]))


def forecast(model: str, x: Array, prior: Array, weights: Json) -> Array:
    if model == "uniform":
        return np.full_like(prior, 0.25)
    if model == "hand":
        return np.asarray(softmax(prior, axis=-1), dtype=np.float64)
    offset = prior if model == "combined" else 0
    return np.asarray(
        softmax(offset + x @ np.asarray(weights[model]["coefficients"]), axis=-1), dtype=np.float64
    )


class Forecaster(BaseAgent):
    kind = "forecast_taker"

    def __init__(self, player: str, model: str, weights: Json) -> None:
        super().__init__(player)
        self.model, self.weights = model, weights

    async def reset(self, context: GameContext) -> None:
        await super().reset(context)
        self.prior, self.tape = hand_log(context.initial_hand), Tape()

    async def observe(self, event: PublicEvent) -> None:
        self.tape.observe(event)

    async def act(self, observation: Observation) -> Decision:
        p = forecast(self.model, self.tape.features(), self.prior, self.weights)
        choices: list[tuple[float, Action]] = [(0.0, NoOp())]
        for suit in Suit:
            book = observation.quote_view(suit)
            price = 20 * p[suit.order]
            if (
                book.ask is not None
                and book.ask_owner != self.agent_id
                and book.ask <= observation.cash
            ):
                choices.append((price - book.ask, Buy(suit)))
            if book.bid is not None and book.bid_owner != self.agent_id and observation.hand[suit]:
                choices.append((book.bid - price, Sell(suit)))
        return Decision(action=max(choices, key=lambda item: item[0])[1])


def table(job: tuple[int, int, int, str, Json]) -> Json:
    seed, field, rotation, model, weights = job
    lineup = (model, "fundamentalist", "spread", "seller") if model else LINES[field]
    seating = lineup[rotation:] + lineup[:rotation]
    agents = [
        Forecaster(f"seat-{i}", model, weights)
        if model and name == model
        else build_agent(f"seat-{i}", name)
        for i, name in enumerate(seating)
    ]
    result = asyncio.run(
        run_game(game_id="forecast-table", seed=seed, config=MARKET, agents=agents)
    )
    if (
        len(result.decisions) != 96
        or any(d.failure for d in result.decisions)
        or sum(o.net_profit for o in result.outcomes) != 0
    ):
        raise ValueError("Incomplete table or invalid settlement")
    if model:
        focal = result.outcomes[seating.index(model)]
        return {
            "seed": seed,
            "model": model,
            "rotation": rotation,
            "profit": focal.net_profit,
            "fills": focal.stats.trades_as_aggressor,
            "rejections": focal.stats.rejections_total,
        }
    frames = []
    tape, idx = Tape(), 0
    for ms in CLOCK:
        while ms and idx < len(result.events) and result.events[idx].sim_time_ms <= ms:
            tape.observe(result.events[idx])
            idx += 1
        frames.append(tape.features().tolist())
    return {
        "seed": seed,
        "field": field,
        "goal": result.deal.goal_suit.order,
        "frames": frames,
        "priors": [hand_log(o.initial_hand).tolist() for o in result.outcomes],
    }


def arrays(rows: list[Json], horizons: tuple[int, ...]) -> tuple[Array, Array, Array]:
    # Flatten table, horizon and seat dimensions. The four class rows stay together.
    x = np.asarray([r["frames"] for r in rows])[:, horizons]
    x = np.repeat(x[:, :, None], 4, axis=2).reshape(-1, 4, 12)
    prior = np.repeat(np.asarray([r["priors"] for r in rows])[:, None], len(horizons), axis=1)
    goal = np.repeat(np.eye(4)[[r["goal"] for r in rows]], 4 * len(horizons), axis=0)
    return x, prior.reshape(-1, 4), goal


def fit_model(x: Array, prior: Array, y: Array, ridge: float) -> Array:
    def objective(w: Array) -> tuple[float, Array]:
        logits = prior + x @ w
        loss = (logsumexp(logits, axis=1) - (y * logits).sum(axis=1)).mean()
        grad = np.einsum("nc,nck->k", softmax(logits, axis=1) - y, x) / len(y)
        return float(loss + ridge * (w @ w) / 2), grad + ridge * w

    result = minimize(
        objective,
        np.zeros(x.shape[-1]),
        jac=True,
        method="L-BFGS-B",
        options={"ftol": 1e-12, "maxiter": 400},
    )
    if not result.success:
        raise ValueError(result.message)
    return np.asarray(result.x, dtype=np.float64)


def select(rows: list[Json]) -> Json:
    x, h, y = arrays([r for r in rows if r["seed"] < SPLITS["validation"][0]], (1, 2, 3))
    vx, vh, vy = arrays([r for r in rows if r["seed"] >= SPLITS["validation"][0]], (1, 2, 3))
    weights = {}
    for model in ("tape", "combined"):
        candidates = []
        for ridge in RIDGES:
            w = fit_model(x, h if model == "combined" else np.zeros_like(h), y, ridge)
            logits = vx @ w + (vh if model == "combined" else 0)
            loss = float(np.mean(logsumexp(logits, axis=1) - (vy * logits).sum(axis=1)))
            candidates.append(
                {"ridge": ridge, "validation_log_loss": loss, "coefficients": w.tolist()}
            )
        weights[model] = min(candidates, key=lambda c: c["validation_log_loss"])
        weights[model]["grid_loss"] = [c["validation_log_loss"] for c in candidates]
    return weights


def paired(values: Array) -> Json:
    draws = np.random.default_rng(42118).integers(0, len(values), (10000, len(values)))
    return {
        "mean": float(values.mean()),
        "ci": np.percentile(values[draws].mean(axis=1), [2.5, 97.5]).tolist(),
    }


def score(rows: list[Json], weights: Json) -> Json:
    x, prior, y = arrays(rows, (0, 1, 2, 3))
    n = SPLITS["test"][1]
    scores: Json = {}
    briers, example = {}, {}
    for model in MODELS:
        p = forecast(model, x, prior, weights)
        pred = np.isclose(p, p.max(axis=1, keepdims=True), rtol=0, atol=1e-14)
        measures = {
            "brier": ((p - y) ** 2).sum(axis=1),
            "log_loss": -(y * np.log(p.clip(1e-15))).sum(axis=1),
            "accuracy": (pred * y).sum(axis=1) / pred.sum(axis=1),
        }
        scores[model] = {}
        for metric, values in measures.items():
            grid = values.reshape(n, 3, 4, 4).mean(axis=3)
            scores[model][metric] = {
                "familiar": grid[:, :2, :].mean(axis=(0, 1)).tolist(),
                "unseen": grid[:, 2, :].mean(axis=0).tolist(),
            }
            if metric == "brier":
                briers[model] = grid[:, :2, -1].mean(axis=1)
        example[model] = p.reshape(n, 3, 4, 4, 4)[0, 0, :, 0, :].tolist()
    return {
        "scores": scores,
        "paired": paired(briers["combined"] - briers["hand"]),
        "example": {"goal": rows[0]["goal"], "curves": example},
    }


def plays(rows: list[Json]) -> Json:
    means, summary = {}, {}
    for model in MODELS:
        data = [r for r in rows if r["model"] == model]
        means[model] = np.array([r["profit"] for r in data]).reshape(-1, 4).mean(axis=1)
        summary[model] = {
            "profit": float(means[model].mean()),
            "fills": float(np.mean([r["fills"] for r in data])),
            "rejections": sum(r["rejections"] for r in data),
        }
    return {"models": summary, "paired": paired(means["combined"] - means["hand"])}


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def run(root: Path, phase: str, workers: int) -> None:
    splits = ("train", "validation") if phase == "fit" else (phase,)
    weights: Json = {}
    if phase != "fit":
        saved = root / "fit" / "summary.json"
        manifest = json.loads((saved.parent / "manifest.json").read_bytes())
        if (
            manifest["status"] != "completed"
            or digest(saved.read_bytes()) != manifest["summary_sha256"]
        ):
            raise ValueError("Unverified frozen weights")
        weights = json.loads(saved.read_bytes())
    jobs: list[tuple[int, int, int, str, Json]] = []
    for split in splits:
        start, n = SPLITS[split]
        for seed in range(start, start + n):
            if phase == "play":
                jobs.extend((seed, 0, r, m, weights) for m in MODELS for r in range(4))
            else:
                jobs.extend((seed, f, 0, "", {}) for f in range(3 if phase == "test" else 2))
    directory = root / phase
    directory.mkdir(parents=True, exist_ok=False)
    config = {
        "phase": phase,
        "splits": {s: SPLITS[s] for s in splits},
        "lineups": LINES,
        "models": MODELS,
        "horizons_ms": CLOCK,
        "ridge": RIDGES,
        "weights": weights,
        "play_opponents": ["fundamentalist", "spread", "seller"],
        "decisions": 96,
    }
    write_json(directory / "config.json", config)
    m: Json = {
        "config": config,
        "config_hash": digest((directory / "config.json").read_bytes()),
        "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "git_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"])),
        "provenance": implementation_provenance(),
        "script_sha256": digest(Path(__file__).read_bytes()),
        "rerun_command": (
            f'python -m scripts.forecast_study {phase} --root "{root}" --workers {workers}'
        ),
        "planned_games": len(jobs),
        "completed_games": 0,
        "scorable_games": 0,
        "void_games": 0,
        "status": "running",
    }
    write_json(directory / "manifest.json", m)
    write_note(directory, purpose=f"Forecast {phase}. Local CPU only, zero model-provider calls.")
    rows = []
    try:
        with (
            ProcessPoolExecutor(workers) as pool,
            (directory / "tables.jsonl").open("xb") as journal,
        ):
            for row in pool.map(table, jobs, chunksize=8):
                journal.write((json.dumps(row, separators=(",", ":")) + "\n").encode())
                rows.append(row)
        result = (
            select(rows)
            if phase == "fit"
            else score(rows, weights)
            if phase == "test"
            else plays(rows)
        )
        write_json(directory / "summary.json", result)
        m.update(
            status="completed",
            scorable_games=len(rows),
            summary_sha256=digest((directory / "summary.json").read_bytes()),
        )
    finally:
        if m["status"] == "running":
            m["status"] = "interrupted"
        m.update(
            completed_games=len(rows),
            table_sha256=digest((directory / "tables.jsonl").read_bytes())
            if (directory / "tables.jsonl").exists()
            else None,
        )
        write_json(directory / "manifest.json", m)
        write_note(directory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("fit", "test", "play"))
    parser.add_argument("--root", type=Path, default=Path("results/forecast-study"))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    run(args.root, args.phase, args.workers)

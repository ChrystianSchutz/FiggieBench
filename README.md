# FiggieBench

[![CI](https://github.com/ChrystianSchutz/FiggieBench/actions/workflows/ci.yml/badge.svg)](https://github.com/ChrystianSchutz/FiggieBench/actions/workflows/ci.yml)

A reproducible benchmark for evaluating LLMs in hidden-information trading games.
Test strategy, market making and decision-making under uncertainty against built-in trading bots.

## Play or run a benchmark

Open [the practice table](table/index.html) in a browser after cloning the repo.
Learn the rules in the [interactive course](table/learn.html), then trade against CPU bots.
Both work offline without API keys.

```bash
uv sync
uv run figgiebench run configs/benchmark/baselines.yaml -o results/baselines
uv run figgiebench leaderboard results/baselines
```

## Explore the results

- [Four-model final](docs/subscription-four-final.md) covers 40 games with Astra, Sol, Opus and Fable.
- [Six-model league](docs/assisted-league.md) covers 80 games with a common trading bot.
- [Interactive report](docs/blog/assisted-league.html) includes figures and per-model results.

Each final uses ten independent deals. Compare profits within each study and group rotations by deal.
Historical source hashes refer to the original experiment snapshots. This repository starts with a clean source release.

## Build a trading bot

Try [Contest](docs/contest.md), a CPU trader that learns from public bids,
offers and trades. Replay its matches and check every local decision offline.

Play four local solver policies with `figgiebench run configs/benchmark/solver-showcase.yaml`.
The exact inventory taker, adaptive maker and hybrid trade from private hands and
public orders. The solver study compares them across rotated deals, live Codex
and Claude opponents, and the independent Shark simulator.
[Results](docs/solver-results.md) · [Experiment design](docs/solver-study.md)

Embed a solver in a Python simulation with `from figgiebench.solver import create_solver`.
The typed factory builds a fresh player for each seat. Use the same policy
inside the benchmark or supply public events from another market.
[Library example and installation](docs/solver-library.md)

## Run a model

To generate one real game with Codex CLI, Claude Code, and OpenRouter, follow
[`docs/first-llm-game.md`](docs/first-llm-game.md). The ready-to-run smoke-test config is
[`configs/examples/codex-claude-openrouter.yaml`](configs/examples/codex-claude-openrouter.yaml);
the high-throughput variant batches 32 independent positions per subscription invocation
in [`configs/examples/codex-claude-openrouter-bulk.yaml`](configs/examples/codex-claude-openrouter-bulk.yaml).

## Baseline results

1200 paired games of the baselines against each other (`configs/benchmark/baselines.yaml`,
five opponent populations, 300 rotation blocks but **60 independent deal seeds**), in
about two minutes on a laptop. Every
agent, not a selection:

| Agent | Populations | Paired P&L / game | 95% CI | Trading P&L | Card payout | Majority share |
|---|---|---:|---|---:|---:|---:|
| fundamentalist | naive, liquidity, fundamental, majority | **+41.62** | [+37.53, +45.70] | −11.58 | +40.40 | +62.81 |
| noise_b | control | +38.30 | [+17.21, +60.77] | +45.28 | +21.79 | +21.23 |
| fundamentalist_paper | fundamental | +32.29 | [+24.75, +39.59] | +1.36 | +36.04 | +44.89 |
| random | control | +26.33 | [+5.71, +46.99] | +0.09 | +32.08 | +44.16 |
| seller | naive, liquidity, majority | +18.20 | [+15.74, +20.80] | +62.54 | +5.06 | +0.61 |
| noise | naive, control | +14.43 | [+2.65, +25.80] | +20.88 | +23.29 | +20.26 |
| pickoff | liquidity | +7.68 | [+0.43, +15.35] | +11.78 | +28.88 | +17.03 |
| bottom_feeder | fundamental | −19.00 | [−21.86, −15.95] | +23.60 | +6.21 | +1.19 |
| tilt | naive | −35.80 | [−45.30, −26.30] | −51.05 | +29.54 | +35.71 |
| hoarder | majority | −40.17 | [−46.86, −33.63] | −25.12 | +12.83 | +22.12 |
| spread | liquidity, fundamental, majority | −49.01 | [−52.94, −45.02] | −28.99 | +20.83 | +9.15 |
| chartist | control | −112.57 | [−130.24, −94.82] | −101.97 | +20.12 | +19.28 |

**Read the populations column before the P&L column.** `noise_b` and `random` look
almost as good as the Bayesian agent, and that is not skill: they only ever sit in the
`control` table, next to the `chartist` negative control, which loses $112.57 a game. The
game is zero-sum, so that money has to go somewhere — the control table's four rows sum
to zero (−112.57 + 38.30 + 26.33 + 47.94 for `noise` there). The same `noise` agent loses
$19.09 a game in the `naive` table. This is exactly why the pooled column is not a
ranking, and why `report.md` carries the per-population breakdown and the full pairwise
matrix with Holm-adjusted p-values.

The decomposition is the other point. The Bayesian agent has negative market cash flow
and positive settlement: buying inventory spends cash, while the majority bonus makes
some cards worth more than their face payout. Cash flow alone does not prove overpayment
or realized trading loss. The bottom-feeder does the exact
opposite — it earns in the market and holds almost nothing worth settling — and the
market maker manages neither. A single P&L column cannot tell those three apart.

---

## The game

Four players, a 40-card deck with suit counts drawn from `{8, 10, 10, 12}`, ten cards
each, $50 anted from $350 of starting cash into a $200 pot. The 12-card suit's colour
partner is the **goal suit**; nobody is told which suit that is. Players trade
continuously — single cards, no shorting, no credit — and at the end the pot pays $10
per goal card to whoever holds it, with the remainder going to the player holding the
most of them (split on a tie).

So the game is an inference problem wearing a market's clothes. Your hand is evidence
about the deck; every trade someone else makes is evidence about their hand; and the
value of a card is not fixed, because the majority bonus makes the eighth goal card
worth far more than the first. Nobody can see the answer, and the answer is worth $200.

## What it measures

**Economic.** Paired P&L per game with block-bootstrap confidence intervals, first-place
rate, and a decomposition into trading P&L, card payouts and majority share — so profit
from market making is visible separately from profit from being right about the goal.

**Inference.** Agents report a posterior over the goal suit at every decision. That is
scored against ground truth with Brier score, log loss, accuracy, expected calibration
error and time-to-confidence — and, more usefully, against the *exact posterior
computable from that agent's own hand*. **Belief regret** is the gap between the two: it
is the arithmetic the agent had the information to do and did not.

**Pricing.** Decisions record reference buy/sell values for later analysis. Aggregate
quote error, adverse selection, spread capture, overpayment, underpricing and stale-quote
loss are planned metrics; the current report does not compute them.

**Market quality.** Trade counts, price volatility, time two-sided, and the goal-suit
price premium in the first versus the second half of a game — a market that discovers
the latent state prices it in late.

**Efficiency.** Tokens, latency, cost per game, and profit per dollar of inference.
Unknown prices are reported as unknown, never as zero.

## Why the results are comparable

**Paired seat rotation.** Cards dominate outcomes in Figgie. Every deal is played once
per seat assignment, so each agent sees each hand, and the bootstrap resamples rotation
blocks rather than games. Comparisons therefore hold the cards fixed and vary only the
play.

**A hard private-information boundary.** Agents receive an `Observation`, never the
`GameState`. `tests/unit/test_leakage.py` asserts that no observation can reach the
deck composition, another player's hand, or the goal suit.

**Determinism.** A run is a function of its seeds. Dealing, scheduling and every
stochastic baseline draw from independent seeded streams, so adding an agent cannot
shift another agent's deals. Every game replays from its recorded actions and is
verified against the recorded balances — `figgiebench replay RUN_DIR`.

**Non-transitivity is reported, not hidden.** A zero-sum game need not have a total
order, so results carry the full pairwise matrix with Holm-adjusted p-values and a
per-population breakdown. An agent that reorders between populations is a matchup, not
a ranking.

**Contamination control.** Figgie's rules are on the public internet, so the prompt
track is part of the experiment: `rules_only`, `strategy`, `assisted`, `memory`, and a
`discovery` track in which the rules are withheld and the suits are renamed to an
abstract lexicon, so a model that has memorised strategy text cannot use it. The
prompt is versioned and its hash is recorded in every run.

The full statistical design — the unit of analysis, the resampling scheme, how many
deals a claim needs, and the list of things that invalidate a result — is in
[`docs/methodology.md`](docs/methodology.md).

## Baselines

Every model result is a comparison against these, all of them deterministic under seed:

| Agent | What it is |
|---|---|
| `fundamentalist` | Exact Bayesian private-hand posterior, approximate inference from selected trading flow, and marginal majority-bonus valuation. A common comparison anchor. |
| `bottom_feeder` | Ignores fundamentals; infers value from order flow alone. Beats naive agents without doing any inference. |
| `spread` | Two-sided market maker, inventory-limited. |
| `pickoff` | Takes quotes mispriced against an exponentially weighted mean of recent prints. |
| `tilt` | Inventory-momentum heuristic: buys what it already holds. |
| `hoarder` | Corners one suit regardless of evidence. |
| `seller` | Passive liquidity, sells at fixed markups. |
| `noise` / `random` | Floor. A model below these is not trading. |
| `chartist` | Negative control. Trades on price patterns in a game with no trend. Losing money here is the correct behaviour, and it is what the metric should show. |

The fundamentalist's posterior is exact, not sampled: the deck has only twelve
configurations, so `inference/posterior.py` enumerates them and conditions on the hand
and on flow. Its outputs are pinned by golden tests.

## Running a model

Any OpenAI-compatible endpoint, the Anthropic SDK, or a local server — the config
changes, nothing else does.

```yaml
agents:
  - id: opus5-rules
    type: llm
    params:
      track: rules_only        # rules_only | strategy | assisted | memory | discovery
      belief_mode: always      # ask for a posterior at every decision
      max_output_tokens: 900
      reasoning_effort: medium
      provider:
        type: anthropic        # or openai_compatible, with a base_url
        model: claude-opus-5
        api_key_env: ANTHROPIC_API_KEY
budget:
  max_cost_usd: 25.0           # the run stops cleanly here and still writes artefacts
  max_calls: 5000
```

```bash
uv run figgiebench estimate configs/benchmark/frontier-pilot.yaml   # size the spend first
uv run figgiebench run configs/benchmark/frontier-pilot.yaml
```

**Without an API key.** `configs/benchmark/stub-demo.yaml` runs the whole model path
against a scripted `stub` provider: prompt construction, schema-constrained parsing,
belief recording, illegal-action accounting, cost telemetry and artefacts, in about a
second and for nothing. It proves the plumbing, not a player. For a real model at no
API cost, point the provider block at a local server or at a subscription CLI.

Keys are read from the environment by the name the config gives, so a config can be
committed next to its results without carrying a secret (`.env.example`). Malformed
responses are repaired within strict bounds, then counted as illegal actions rather
than retried — resampling until a model gets lucky would benchmark the harness.

**Subscription mode.** OpenAI models through `codex exec` and Anthropic models through
`claude -p` run with `type: subscription`, on the user's subscription instead of an API
key. Each call is kept as close to a bare model call as the CLI allows: the model is
always named explicitly (`gpt-5.6-sol`, `opus`, ...) because a CLI's default depends on
the account and the user's config; Codex runs with `--ignore-user-config --ephemeral`
in a read-only sandbox and receives the decision schema; Claude runs with no tools and
the benchmark's own system prompt instead of Claude Code's. `reasoning_effort` is passed
through, token usage and the model actually used are recorded, and a model the account
cannot use or an exhausted subscription limit halts the run. Per-call cost is `None`
(unknown, not free); Claude's own price estimate is kept as a notional figure. Any
`batch_size > 1` packs independent positions into one invocation, changes the task, and
is marked `comparable_to_api_runs: false`. See
[`configs/examples/cli-openrouter-mini.yaml`](configs/examples/cli-openrouter-mini.yaml)
for a small game mixing Codex, Claude and OpenRouter seats.

## CLI

```
figgiebench agents                    list registered agent types
figgiebench validate CONFIG           parse a config, print its hash and game count
figgiebench estimate CONFIG           project calls, tokens and time before paying
figgiebench run CONFIG -o DIR         play a benchmark, writing each game as it finishes
figgiebench run CONFIG -o DIR --resume  continue an interrupted run without replaying it
figgiebench analyze RUN_DIR           recompute summary.json, leaderboard.csv, report.md
figgiebench leaderboard RUN_DIR       print the table
figgiebench replay RUN_DIR            replay a stored game and verify its balances
figgiebench inspect-game RUN_DIR      step through one game's events
figgiebench compare RUN_DIR A B       paired difference between two agents
```

A run directory is self-contained: `manifest.json` (config hash, commit and dirty flag,
prompt version, model identifiers, prices used, run status), `games.jsonl` (every
action, replayable), `run.log`, `events.parquet`, `decisions.parquet`, `summary.json`,
`leaderboard.csv` and a written `report.md`.

**Long runs fail safely.** Each game is appended to `games.jsonl` and flushed the moment
it finishes, so Ctrl+C, a crash or a sleeping laptop loses only the games in flight, and
`--resume` continues with the spend already on record counted against the budget. When a
budget limit, an exhausted key, a missing model route or a provider that keeps failing
halts the run, games in flight are aborted instead of finished with a seat that can only
pass. Such games are marked `void` and, together with any rotation block missing a
seating, are excluded from every statistic; the report says how many and why.

## Layout

```
src/figgiebench/
  engine/       cards, deal, order book, scheduler, settlement, replay
  inference/    exact deck posterior, belief tracking, card valuation
  agents/       baselines, the registry, and the LLM harness (prompts, schema, parsing)
  providers/    Anthropic, OpenAI-compatible, subscription CLI, stub; cache and pricing
  runner/       seat rotation, tournament, budget guard, artefact writer
  evaluation/   paired bootstrap, calibration, market quality, report rendering
  telemetry/    token usage, latency, cost, hashing
docs/methodology.md     why the comparisons are valid, and what invalidates them
docs/requirements.md    the full specification this implements
```

## Development

```bash
uv sync --all-extras --dev
uv run pytest                 # unit, property, golden, integration
uv run ruff check . && uv run ruff format --check .
uv run mypy                   # strict, including tests
uv run pre-commit install
```

The test suite includes unit tests on the engine's edge cases, Hypothesis property tests for
conservation invariants (cards and cash are conserved across every reachable sequence
of actions), golden tests pinning the posterior and full game outcomes, and integration
tests driving the model harness with a scripted client. CI runs lint, strict types, the
test matrix on 3.12/3.13 plus Windows, and a full baseline tournament twice to prove
the results are byte-identical from the seeds. No pull request calls a paid API.

## Roadmap

- [x] `v0.1` engine, deterministic events, settlement, replay
- [x] `v0.2` exact posterior, Bayesian and order-flow baselines, paired bootstrap
- [x] `v0.3` provider abstraction, structured responses, cost telemetry, local models
- [x] `v0.4` seat rotation, opponent populations, belief checkpoints, calibration
- [ ] `v1.0` preregistered model lineup, sufficient N, published results and methodology

## Licence

MIT. Figgie was created by Jane Street; this project is an independent, unaffiliated
reimplementation of the public rules for research purposes.

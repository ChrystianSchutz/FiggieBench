# Generate the first LLM game

FiggieBench does not ask an LLM to generate game source code. The engine creates a
deterministic deal, then asks each LLM for one market decision at a time. This guide
runs one game with Codex CLI, Claude Code, OpenRouter, and the Bayesian fundamentalist.

The example is an integration smoke test. One game cannot support a model ranking or
any statistical conclusion.

## What gets generated

For every decision, the runner:

1. creates a private `Observation` containing only that player's hand, cash, inventory,
   public quotes, and recent public events;
2. renders the selected prompt track (`rules_only` in this example);
3. sends the prompt through the configured provider;
4. parses a schema-constrained action and goal-suit belief;
5. validates and applies the action to the deterministic engine; and
6. records the decision, latency, token/cost metadata, and resulting market event.

After the final decision, the engine settles the hidden goal suit and writes a
self-contained run directory with the manifest, replay log, Parquet event/decision
tables, summary, leaderboard, and Markdown report.

```text
YAML config
    -> seeded deal
    -> private observation
    -> versioned prompt
    -> Codex / Claude / OpenRouter decision
    -> validation and market event
    -> settlement
    -> replayable results and report
```

## 1. Install the project

From the repository root:

```powershell
uv sync --all-extras --dev
```

First prove the entire model path without credentials or API spend:

```powershell
uv run figgiebench run configs/benchmark/stub-demo.yaml -o results/stub-demo
uv run figgiebench leaderboard results/stub-demo
```

The stub checks the harness, not model quality.

## 2. Authenticate the subscription CLIs

Check Codex and start the browser login only when needed:

```powershell
codex login status
codex login
```

Check Claude Code and log in only when needed:

```powershell
claude auth status --text
claude auth login
```

The benchmark invokes `codex exec` and `claude -p` non-interactively. It disables model
tools because the player must decide only from its supplied observation. No Codex or
Claude API key is needed when those CLIs are authenticated through subscriptions.

Every subscription seat must name its `model`. The CLI default depends on the account
and on your own config file, so it is never used. Codex is run with
`--ignore-user-config`, so the default model, reasoning level and personality in
`~/.codex/config.toml` do not apply. Claude accepts the aliases `sonnet` and `opus`, and
the manifest records the full model name the CLI reports. Codex model slugs are not the
short marketing names — `luna` is rejected, `gpt-5.6-luna` works. The slugs your
account can use are listed in `~/.codex/models_cache.json`.

For a small game mixing GPT-5.6 Sol, Terra and Luna (Codex), Claude Opus and Sonnet, and
one OpenRouter model, run
[`configs/examples/cli-openrouter-mini.yaml`](../configs/examples/cli-openrouter-mini.yaml).

## 3. Add the OpenRouter key

Create a `.env` file in the repository root (next to `pyproject.toml`) and add:

```dotenv
OPENROUTER_API_KEY=sk-or-v1-...
```

The file is ignored by Git and loaded automatically. Alternatively, expose the key
only in the current PowerShell session:

```powershell
$env:OPENROUTER_API_KEY = "sk-or-v1-..."
```

Do not paste the key into YAML or commit `.env`. The example uses OpenRouter's
OpenAI-compatible endpoint and `openrouter/auto`. For reproducible research, replace
the router with a pinned model slug before collecting benchmark results.

## 4. Validate and estimate before running

```powershell
uv run figgiebench validate configs/examples/codex-claude-openrouter.yaml
uv run figgiebench estimate configs/examples/codex-claude-openrouter.yaml
```

Subscription calls have unknown per-call cost and are reported as such. OpenRouter
spend is also unknown to the local estimator for `openrouter/auto`; set a provider-side
credit limit before running. The YAML hard-stops the smoke test after 12 model calls and
one game.

## 5. Generate the game and inspect it

```powershell
uv run figgiebench run configs/examples/codex-claude-openrouter.yaml `
  -o results/codex-claude-openrouter-demo

uv run figgiebench leaderboard results/codex-claude-openrouter-demo
uv run figgiebench inspect-game results/codex-claude-openrouter-demo
uv run figgiebench replay results/codex-claude-openrouter-demo
```

The expected output directory contains:

```text
manifest.json
games.jsonl
events.parquet
decisions.parquet
summary.json
leaderboard.csv
report.md
```

## 6. Move from a demo to a comparison

For high throughput, use the prepared bulk config:

```powershell
uv run figgiebench estimate configs/examples/codex-claude-openrouter-bulk.yaml
uv run figgiebench run configs/examples/codex-claude-openrouter-bulk.yaml `
  -o results/codex-claude-openrouter-bulk
```

It runs 16 deals with four seat rotations, so 64 games are in the plan. Up to 64 games
run concurrently. Whenever 32 games are waiting for Codex or Claude, their 32 current
positions become one CLI invocation. At the configured 32 market decisions per game,
the upper bound is 512 answers per model, or roughly 16 full CLI invocations for Codex
and 16 for Claude rather than 1,024 separate CLI process starts.

OpenRouter is different: its calls are sent concurrently over one reusable HTTP client,
but remain individual metered requests. The benchmark cannot submit future turns of a
single game in advance because their observations depend on earlier trades.

Increase `deals` to scale the run. Keep runner `concurrency` at least as large as the
subscription `batch_size`; otherwise batches flush partially after `batch_wait_s`.
Batching independent positions is fast, but `batch_size > 1` changes the task and the
manifest marks the run as not comparable with one-position API runs. Use `batch_size: 1`
only for the final apples-to-apples research comparison.

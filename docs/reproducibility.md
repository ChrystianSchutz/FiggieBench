# Reproducibility: what is pinned, what may change, and what a change costs

A benchmark number is worth exactly as much as the description of what produced it.
This file says which identifiers pin a FiggieBench result, when each of them must be
bumped, and which changes invalidate published numbers rather than merely extending
them.

## A run is a function of its seeds

Dealing, scheduling and every stochastic baseline draw from independent seeded streams
(`engine/rng.py`), so adding an agent to a config cannot shift another agent's deals.
Games run concurrently but are internally sequential, and results are collected in plan
order rather than completion order, so concurrency does not enter the output.

Two runs of the same config, at the same commit, with the same model responses, produce
identical game outcomes and leaderboards. Timestamps and attempt IDs intentionally differ.
CI checks the deterministic leaderboard by running a full baseline
tournament twice; the model half cannot be proven this way, because providers are not
deterministic, which is why every game is stored replayable.

`figgiebench replay RUN_DIR` re-executes a stored game from its recorded actions and
verifies the resulting balances against the recorded ones. A run whose games do not
replay is a bug report, not a result.

## The five identifiers a result carries

Every `manifest.json` records all of them, and no result should be quoted without at
least the first three.

**`benchmark_version`** (`figgiebench/__init__.py`). Bump when baseline behaviour or
the observation schema changes. Results across two benchmark versions are not
comparable, because the agents were not playing the same game.

**`config_hash`**. Content hash of the resolved config: rules, market, agents, provider
settings, populations, seeds. Any difference in what was run gives a different hash.

**`git_sha`** and **`git_dirty`**. The commit the run executed at, and whether tracked
or untracked files differed from it. A dirty run cannot be reproduced from its commit alone.
Guarded profiles require a clean tree and record source/dependency/price fingerprints.

**`prompt_sha256`** and `PROMPT_VERSION` (`agents/llm/prompts.py`). The exact system
prompt each model received, hashed per agent and recorded on every decision. The
prompt is part of the benchmark, not an implementation detail: changing a word in
`prompts/*.md` changes the experiment, so `PROMPT_VERSION` is bumped with it.

**`OBSERVATION_SCHEMA_VERSION`** (`engine/state.py`). The fields an agent may see. Bump
whenever a field is added, removed or renamed — including in
`engine/view.py:observation_payload`, since that is what a model actually reads. Two
runs at different observation schema versions asked the models different questions.

## Prices and cost

`$/game` is summed from per-call usage records, never projected from decision counts.
OpenRouter reports the amount actually charged per call and that number is preferred
over the static table in `data/pricing.yaml`, because it already includes routing,
discounts and cache pricing. Where no price is available the cost is recorded as
unknown, never as zero, and `manifest.json` keeps priced and unpriced calls apart.

Subscription-mode runs have no per-call price at all. Batched runs are marked
`comparable_to_api_runs: false`; single-position runs preserve the decision format but
still carry a vendor CLI wrapper. Keep their billing and provider conditions explicit.

## Stopped, voided and resumed runs

A model run is long and paid for, so the runner assumes it will be interrupted.

- **Games are written as they finish.** `games.jsonl` is append-only and flushed per
  game; the Parquet tables and the final manifest are rebuilt from it at the end, even
  after Ctrl+C. `run.log` has one line per game.
- **Calls are saved before the game finishes.** `calls.jsonl` is fsynced at admission
  and on return, including raw text, request and provider IDs. `billing.json` retains
  known charges and marks uncertain admissions, even if no game finished.
- **A halt aborts games in flight.** Cost limit, call limit, an exhausted key (`402`, or
  OpenRouter's `403`), a model route that does not exist (`404`) and
  `max_consecutive_provider_failures` transport failures in a row all stop model calls.
  A game already running at that moment would otherwise continue with a seat that can
  only pass while the baselines trade, and would look like a normal result.
- **A game cap is not a halt.** `max_games` stops new games from starting; games already
  running finish normally.
- **Void games are never scored.** A game is `void` if it was aborted, if a model call
  in it was skipped for budget, if a call hit an account or route refusal, or if an
  agent raised. The analysis drops void games and then every rotation block missing one
  of its seatings, because a partial block no longer holds the cards fixed. Both counts
  are in `summary.json` (`excluded`) and at the top of `report.md`.
- **A crashing game does not end the run.** The error and traceback go to
  `failed-games.jsonl` and the run carries on.
- **`--resume` continues, it does not restart.** It refuses a directory produced by a
  different config hash or implementation/prompt/dependency fingerprint, keeps scorable games, moves void ones to `void-games.jsonl` to
  be played again, drops a torn final line, and seeds the budget with the spend already
  on record, preserving original provenance and attempt history. An admitted call
  without known billing blocks paid resume. Reconcile it using `figgiebench reconcile-call`
  with the provider's ledger charge and evidence; never assume a lost response was free.

## What invalidates a result

- **Non-default `GameRules`.** A structural variant; do not mix it onto the canonical
  leaderboard. See [`game-rules.md`](game-rules.md).
- **A low valid-response rate.** A seat whose model returned an unusable answer passed
  instead of trading. Below roughly 95% usable responses the P&L column is a
  structured-output result wearing a strategy result's clothes; the analysis emits this
  as a warning, and it should be read before the ranking.
- **Provider or account failures.** Calls that never reached a model are reported
  separately from calls a model answered badly (`provider-outcomes.csv`,
  `provider-errors.csv`). An exhausted key now stops the run outright, because the
  alternative — filling a result directory with games in which nobody played — looks
  exactly like a finished experiment.
- **Too few independent deals.** Rotation-block means are clustered by shared deal
  seed across populations. Fewer than 20 distinct seeds triggers an exploratory warning;
  this threshold is not a power calculation. One deal gives no interval or p-value.
- **Mixed prompt tracks or mixed populations.** Different questions, different answers.
  The per-population breakdown and the pairwise matrix are published for this reason.

## Changing a prompt, a baseline, or the observation

1. Make the change.
2. Bump the version it belongs to, from the list above.
3. Regenerate the golden fixtures deliberately (`scripts/generate_golden.py`) and read
   the diff. A golden test that changes without an intended reason is the point of
   having it.
4. Say in the commit message which published numbers the change retires.

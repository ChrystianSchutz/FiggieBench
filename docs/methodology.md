# Methodology

How a FiggieBench number is produced, and what has to be true before it means anything.
The code referenced here is `src/figgiebench/runner/rotation.py`,
`src/figgiebench/evaluation/bootstrap.py` and
`src/figgiebench/evaluation/analysis.py`; the full specification is
[`requirements.md`](requirements.md).

> Research integrity update (2026-10-03): inference now resamples whole **deal-seed
> clusters** across populations. Rotation-block means define the point estimate;
> blocks sharing a seed are sampled together. Pairwise comparisons match common
> population blocks first, then cluster their differences. Count distinct seeds,
> not the sum of population blocks. One deal leaves uncertainty undefined; two deals
> still cannot support publication. See [RESEARCH.md](../RESEARCH.md).

## 1. The problem with the obvious approach

Play *n* games, average each agent's profit, rank the averages. In Figgie that
produces confident nonsense, for three reasons.

**The cards decide most of it.** A hand with five cards of the eventual goal suit wins
against most play. Across a few hundred games the deal noise is far larger than the
skill difference the benchmark is trying to measure, so an unpaired comparison is
mostly a comparison of luck.

**Seats are not independent observations.** The game is zero-sum: one seat's profit is
another's loss. Treating four seats from one game as four samples understates the
variance badly.

**The distribution is bimodal, not normal.** The majority bonus arrives as a lump of
100–120 chips or not at all. Small samples need care with normal approximations;
the bootstrap preserves the clustered design and avoids assuming normal per-game P&L.
Large-sample normal approximations are not ruled out merely by bimodality.

These three points are not original to this project; they are the central lesson of
DiSilvio, Luo and Ozerov's 2021 study of Figgie agents, and the design below follows
from them.

## 2. The unit of analysis is a rotation block, not a game

A **deal** is one shuffle: a fixed assignment of 40 cards to four hands, with a fixed
goal suit.

A **rotation block** is that deal played once per seating rotation, so every agent
plays every hand of it. With four agents that is four games from one deal.

A **run** is a set of deals, each played as a full block, for one population of agents.

Because every agent in a block has held every hand, the deal noise that dominates a
single game cancels *within* the block. The block's within-agent mean profit is
therefore a paired measurement: what remains after subtracting the cards is the play.

Seat rotation is mandatory for any published comparison. `seat_rotation: false` exists
for fast debugging runs and makes the results non-comparable; the manifest records
which was used.

## 3. Confidence intervals: deal-cluster bootstrap

Intervals resample **whole deal-seed clusters** with replacement (10,000 replicates
by default), recompute the statistic and take percentile bounds. All population
blocks that reuse a seed stay together. The point estimate remains weighted by the
number of rotation blocks, even when cluster sizes differ.

This preserves within-game dependence, seat rotation and the correlation between
populations sharing the same cards. Resampling games or treating population blocks
of a shared deal as independent would break these properties.

The bootstrap is non-parametric, so the bimodality is not a problem: no normality is
assumed anywhere.

**Pairwise differences** use the same blocks. For agents A and B, the statistic is the
per-block difference of their mean profits, over the population blocks in which both
played. Only these shared blocks are then clustered by deal seed. This prevents
pairing agents that faced different opponents merely because a seed matches.
One independent seed returns no interval or p-value. Bootstrap p-values use an
approximate null-centred tail calculation; Holm correction does not cure small samples.

**Multiple comparisons.** A run with *k* agents yields *k*(*k*−1)/2 pairwise tests, so
p-values are Holm-adjusted across the whole family. Unadjusted p-values are not
reported.

## 4. Rankings are not a total order

Figgie is zero-sum and non-transitive: A can beat B, B beat C, and C beat A, because
each result depends on the mixture of the other agents present. A single leaderboard
number therefore cannot be the whole claim.

So every run publishes three things, and the third is the one that settles arguments:

1. the pooled leaderboard, useful only as a summary;
2. the full pairwise matrix with adjusted p-values;
3. the per-population breakdown, plus each agent's **worst-population** profit.

An agent whose ranking reorders between populations has a matchup advantage, not a
skill advantage, and the per-population table is where that becomes visible. The
worst-population column is the robustness metric: it is the number that cannot be
bought by choosing convenient opponents.

The pooled column is only a like-for-like ranking when every agent faced the same
populations. When they did not, the analysis emits a warning saying so, and the pooled
column must not be quoted as a ranking.

## 5. How many deals

Determined from measured variance, not chosen for looking sufficient. The interval
half-width is the quantity to watch: it is reported for every estimate.

| Purpose | Paired deals | Status |
|---|---|---|
| Development | 10–20 | Debugging only. Never a performance claim. |
| Pilot | ~50 per key matchup | Sizes the variance and the per-game cost of the real run. |
| Publication candidate | ~200 per major comparison | 800 games; justify actual precision/power. |

Below 20 independent deal seeds the analysis marks every interval as exploratory. That warning
appears in `summary.json` and in the generated report, and it is not decorative: at
that size the intervals routinely span an effect twice the size of the one being
claimed.

**Stopping.** The supplied production profile uses a fixed sample size and budget.
Repeatedly checking an ordinary 95% interval and stopping when it becomes narrow
does not preserve its nominal coverage, even with a preregistered width threshold.
Adaptive sampling needs a valid sequential method or a separate fixed validation
sample. A budget-truncated run remains incomplete and is never promoted automatically.

## 6. Determinism, and what would break it

A run is a pure function of its config and its seeds. Dealing, the market scheduler and
every stochastic baseline draw from **independent** seeded streams, so adding an agent
to a config cannot shift the deals another agent receives — which would otherwise make
two runs silently incomparable.

Model calls are the one genuinely non-deterministic element, and they are recorded
rather than pretended away: every decision, prompt hash, response and token count is
written to the run directory. Every game replays exactly from its recorded actions and
is verified against the recorded balances (`figgiebench replay RUN_DIR`).

Within-run comparisons hold configuration fixed. Cross-run treatment comparisons
must explicitly document what changed (for example, prompt track), match the cards
and populations, and hold implementation/scheduling fixed. Their config hashes
necessarily differ. `figgiebench compare` operates within a single run.

## 7. The private-information boundary

An agent receives an `Observation`; it never sees `GameState`. The observation carries
the agent's own hand and cash, the public book, and a bounded window of recent public
events — never the deck composition, another player's hand, or the goal suit.

The window is bounded deliberately: an unbounded event history would make token cost
depend on how busy the market happened to be, which would confound the efficiency
metrics with market activity.

`tests/unit/test_leakage.py` asserts the boundary directly rather than trusting review.

## 8. Belief scoring

Agents report a posterior over the goal suit alongside each decision. It is scored
against ground truth with Brier score, log loss, accuracy, expected calibration error
(10 bins) and time-to-confidence (the fraction of the round elapsed before the true
suit first exceeds 75%).

The reference points that make those numbers readable:

- A uniform belief scores **0.75** Brier and **1.386** log loss. Anything worse than
  that is worse than declining to answer.
- **Belief regret** is the agent's log loss minus the log loss of the *exact*
  hand-only Bayesian posterior on the same information. Positive means the agent did
  worse than the arithmetic available to it from its own cards; negative means it
  extracted something from order flow that the hand alone does not contain — which is
  the interesting direction, and the one a good trader should reach. This is the metric
  that separates a model that cannot do the inference from one that merely had a bad
  hand.

Asking for a belief costs output tokens and may itself change play, so `belief_mode`
selects between every decision, fixed checkpoints, and never. The mode is recorded; a
`never` run cannot be compared on calibration, and a comparison between an `always` run
and a `checkpoints` run is a comparison of two different tasks.

## 9. Cost accounting

Cost is computed from **recorded token counts** and a price table
(`src/figgiebench/data/pricing.yaml`) when no provider-reported charge is available,
never estimated from decision counts. OpenRouter's reported charge takes precedence.
The source fingerprint includes the bundled table; clients record its content hash.
Custom pricing-file hashes are included in resume provenance.

An unknown model yields an unknown cost, never zero. Reporting a missing price as free
would silently place an unpriced model at the top of the profit-per-dollar table.

Cached prompt tokens are billed at the cached rate when the provider reports them
separately. Reasoning tokens are billed as output where the provider bills them that
way.

Subscription-CLI runs have no per-call cost available at all. They report `None`, are
excluded from cost tables, and — when `batch_size > 1` — are marked
`comparable_to_api_runs: false`, because a model answering ten independent positions in
one turn is not performing the same task as one answering a single position.

## 10. Contamination

Figgie's rules and a good deal of strategy commentary are on the public internet, so a
frontier model may have read them. That is not a flaw to be eliminated; it is a
variable to be controlled.

The prompt **track** is therefore part of the experiment:

- `rules_only` — the rules, nothing else.
- `strategy` — the rules plus explicit strategic guidance.
- `assisted` — strategy guidance and computed hand-only posterior/value tables,
  supplied in each observation rather than exposed as callable tools.
- `memory` — state carried between decisions.
- `discovery` — the rules are **withheld** and the suits are renamed to an abstract
  lexicon. A model that has memorised Figgie strategy text cannot map it onto the task;
  it has to infer the structure from the payoffs it observes.

The gap between `rules_only` and `discovery` is an exploratory contrast: it changes
instructions and suit names, so it cannot isolate memorization alone. Prompts are
versioned and hashed. Comparisons between tracks or versions require an explicit
treatment design; unrelated results should not be pooled.

## 11. What invalidates a result

Any one of these means the number is not a model-performance claim:

- fewer than 20 independent deal seeds (exploratory only, not a power threshold);
- `seat_rotation: false`;
- a single opponent population used to claim robustness outside that matchup;
- agents that faced different populations, compared on the pooled column;
- a run stopped early because the interesting agent was ahead;
- runs combined across unrelated configs, prompt versions or benchmark versions;
- a batched subscription run compared against per-call API runs.

The first four are detected automatically and printed as warnings in the report. The
last three are the reader's responsibility, and the manifest carries everything needed
to check them.

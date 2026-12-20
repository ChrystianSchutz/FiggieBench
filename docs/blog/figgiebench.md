---
title: "Knowing the price is only half the trade."
excerpt: "Private information, execution and the cost of counting an AI market correctly."
publishDate: "2026-10-03"
author: "Chrystian Schutz"
category: "AI & Software"
tags: ["llm-evaluation", "figgie", "markets", "research"]
image: "assets/og-card.png"
imageAlt: "Knowing the price is only half the trade: FiggieBench field notes"
draft: true
---

# Knowing the price is only half the trade.

*In this ten-deal diagnostic, assisted Luna earned +3.24 more net chips per game than rules-only Luna. The matched 95% interval is [-7.34, +15.33]. This is an exploratory intervention in one model, including an operational replication, not a ranking or an isolated test of arithmetic alone.*

The [standalone interactive edition](figgiebench.html) contains
12 visualizations,
editable private-hand inference and a production budget calculator. This draft is
an exploratory field report, ready for editorial development rather than publication
as a ranking. All measured numbers below are generated from the named run artifacts.

## Forty games can be two observations

The September pilot said 40 games. It reused two deal seeds across five opponent
populations and four seat rotations. These are useful controls, but they are not
forty independent decks. Treating the ten population blocks as independent hid
correlation shared through the cards.

![Historical games, blocks and independent deals](assets/sample.png)

The new bootstrap resamples entire deal-seed clusters. Pairwise matching happens
within population first. One seed cannot estimate an interval; two seeds remain
exploratory after the correction. The dirty historical tree and missing raw responses
cannot be repaired retroactively. I preserve them as diagnostics.

## What does a hand actually tell you?

Figgie has a 40-card deck with suit counts 12, 10, 10 and 8 in an unknown arrangement.
The other suit of the 12-card suit's colour pays. Seeing six clubs can therefore be
evidence for spades. There are only twelve legal decks, so the exact private-hand
posterior is practical to compute rather than guess.

![Exact posterior: one spade, six clubs, two hearts, one diamond](assets/posterior.png)

The interactive edition lets the reader edit that hand. Trading reveals selected
cards, not a uniform sample: conditioning on strategic flow using the same likelihood
is an approximation. The majority bonus also makes values inventory-dependent.

## Same cards, different help

I tested `openai/gpt-6-luna` through OpenRouter's OpenAI family. Rules-only Luna
receives the rules; assisted Luna receives strategy guidance and computed values.
Both use medium reasoning, JSON-schema output, no semantic repair retries, and
identical final deals in two opponent populations with all four seat rotations.

This changes a package of help. Without a strategy-only control, the difference
cannot be assigned to arithmetic alone. The samples are ten independent final deals,
40 population/rotation blocks across both conditions and 160 final games. A separate
preflight for each condition adds 48 games on disjoint seeds.

| Opponents | Luna condition | Mean net chips/game | 95% deal CI | Independent deals |
|---|---|---:|---|---:|
| naive | rules | +20.62 | [+5.75, +34.23] | 10 |
| naive | assisted | +27.50 | [+12.75, +41.50] | 10 |
| informed | rules | +51.40 | [+24.10, +75.50] | 10 |
| informed | assisted | +51.00 | [+31.05, +70.80] | 10 |

![Profit by condition and opponent population](assets/profit.png)

Naive table: Luna, fundamentalist, seller, noise. Informed table: Luna,
fundamentalist, spread, bottom-feeder. Compare within a table; pooling different
opponents is not a model ranking. A marginal interval is not a test of a difference.

![Matched assisted-minus-rules differences by independent deal](assets/paired.png)

Assisted minus rules, averaged across rotations and both populations:
**+3.24 chips/game**, with an exploratory 95% interval
**[-7.34, +15.33]**.
Paired cards do not eliminate model generation noise. This exploratory contrast is
not adjusted for other hypotheses in the article. It deserves a larger fixed study.

## A good trade can look like a bad trade

Each goal card pays ten chips; the remaining pot is a 100- or 120-chip majority
bonus. Overpaying for a card can be rational when it changes the chance of winning
that bonus. Selling valuable inventory can improve market cash flow while harming
settlement. So I report cash flow, card payout, majority share and the 50-chip ante.

![Decomposition of profit into cash flow and settlement](assets/decomposition.png)

The quote/trade edge metrics use a hand-only marginal-value reference, not an oracle.
In assisted Luna's 80 games, market cash flow averaged
**-29.25** chips, card payout
**39.00**, and majority share
**79.50**. After the **50**-chip ante, net profit was
**+39.25**. Negative cash flow here buys inventory;
it is not a realized trading loss.
The next research question is whether a model knows a price, accepts the right
liquidity and manages the majority position. One net-profit column cannot answer it.

## Believing, answering, acting

Rules-only Brier: **0.7312** across 160 predictions;
assisted: **0.6967** across 160. Uniform four-suit belief is
0.75. Predictions within a deal are dependent and these bars have no intervals.

![Goal-suit belief Brier scores](assets/belief.png)

Rules-only usable calls: **100.00%** of 960; assisted:
**100.00%** of 960. Historical Qwen's 91.32% belongs to a
different dirty pilot, so it is a reliability lesson rather than a matched comparison.
Illegal-action rates: 0.21% / 0.21%.

![All-call reliability with the 95% gate](assets/reliability.png)

Both conditions retain every raw request/response before parsing, with provider IDs,
token usage and billed cost. Uncertain admissions block paid resume until billing is
reconciled. A passed gate validates a sample, not future availability.

## What did a decision cost?

Final rules cost **$0.506200**, assisted **$0.281642**. Preflights cost
$0.144962 and $0.086060. The total measured API spend
for these two selected, complete conditions is **$1.018864**,
separate from simulated chips. The campaign accounting below also retains the failed
attempt and the final integration test.
P95 wall latency: 21.61s / 8.60s.

![Every final call's output tokens and wall latency](assets/calls.png)

### Price the answer, not just the token

For the 48-decision market used in the complete Luna study and routed historical
pilot, one model seat makes **12 calls per game**. Three LLM seats therefore require
36 paid calls in that game. The engine, deterministic bots and chip settlement
add no model bill. Four rotations make four games, not one independent deal.

| Model / recorded study | Calls | Usable | USD/call | USD/usable answer | USD/12-call seat-game | USD/100 such games |
|---|---:|---:|---:|---:|---:|---:|
| Luna / rules (clean Luna diagnostic) | 960 | 100.0% | $0.000527 | $0.000527 | $0.006328 | $0.633 |
| Luna / assisted (clean Luna diagnostic) | 960 | 100.0% | $0.000293 | $0.000293 | $0.003521 | $0.352 |
| DeepSeek V4 / Together (historical routed pilot) | 288 | 100.0% | $0.000225 | $0.000225 | $0.002701 | $0.270 |
| GLM 5.3 / Z.ai (historical routed pilot) | 288 | 100.0% | $0.000924 | $0.000924 | $0.011085 | $1.109 |
| Mercury 2.5 (historical routed pilot) | 288 | 100.0% | $0.000474 | $0.000474 | $0.005691 | $0.569 |
| Muse Spark Contributor (historical routed pilot) | 288 | 100.0% | $0.000737 | $0.000737 | $0.008840 | $0.884 |
| DeepSeek / old alias (historical failed protocol) | 1536 | 17.0% | $0.000639 | $0.003758 | $0.007663 | $0.766 |
| GLM / old alias (historical failed protocol) | 1536 | 26.6% | $0.000651 | $0.002445 | $0.007813 | $0.781 |
| Qwen 3.7 (historical failed protocol) | 1536 | 7.1% | $0.000304 | $0.004283 | $0.003647 | $0.365 |
| Muse / old rules track (historical failed protocol) | 512 | 97.7% | $0.000250 | $0.000256 | $0.002998 | $0.300 |

**Per call** is all recorded spend divided by all calls, including failures.
**Per usable answer** is that same spend divided by usable answers; it includes
money spent on failures, rather than averaging only the successful calls.
Usable means a parsed response, not a profitable trade or an accepted market action.
**Per game** above is a standardized 12-call **single-model seat**. The old
failed protocol had eight calls per seat-game, so its game column is a 12-call
equivalent, not the price actually observed for its shorter games. One hundred
games are 25 independent deals with four rotations, not 100 independent deals.
Preflight is excluded, and legacy recorded charges are not reconciled provider-ledger totals.
The 100-game column extrapolates the observed mean; it is not a measured 100-game invoice.
Qwen 3.8 from the later routed pilot has four calls with unknown charges and is
excluded from these complete-cost means; its reliability failures remain reported.

![Call versus usable-answer cost in the historical failed protocol](assets/decision-cost.png)

In the historical failed protocol, GLM's $1.000034 paid for 1,536 calls but only 409 usable answers. All-spend-per-usable-answer / mean-call-charge multipliers: GLM 3.76x; DeepSeek 5.89x; Qwen 3.7 14.09x. These are different historical configurations from the later routed pilot. They diagnose the cost of failure; they do not isolate reasoning's causal effect.

The hypothesis is that **a lower token price can produce a higher cost per useful
decision** when it buys much longer reasoning or many failed answers. These data
do not establish that cheap models cost more than Sol or Opus in this game: those
frontier runs have not been collected. Together's old DeepSeek route reported zero
reasoning tokens; do not transfer its charge to V4.1 or another route.
Hiding reasoning does not remove its charge, and a small output cap can consume
the entire allowance before the final JSON is written. See
[OpenRouter reasoning and billing](https://openrouter.ai/docs/guides/best-practices/reasoning-tokens).

Medium reasoning is an explicit experimental choice. Reported reasoning tokens are
telemetry, not an internal transcript. Real thinking time does not advance this
market's logical clock; a simulated latency intervention would be a separate study.

## The failure that a successful sample can hide

The original rules-only attempt stopped at 79 of 80 recorded games: **77 complete,
two void, one not started**. Two transport timeouts had no recoverable per-call bill.
The durable journal preserved 942 admissions and blocked paid resume. Known charges,
including its preflight: **$0.653712**.

![The incomplete attempt is retained in campaign accounting](assets/operations.png)

I repeated the whole rules-only condition from the same clean source and final seeds.
Concurrency changed from two to eight; logical market timing and model settings stayed
fixed. This is an operational replication after interruption, not selection on profit.
It is not a prespecified second replicate, and I do not average selected completed
blocks from the first attempt into the treatment contrast.
The conditions also ran at different wall times and concurrency. Their observed cost
and latency differences can reflect load, routing and caching; they cannot be assigned
to assistance alone. Reported output/reasoning counts are still useful diagnostics.

The final adapter/accounting integration test used clean commit
`56ddcd6b0b0a427ff28b03f1dfcacefbd8df124e`, separate seeds, 12 games and 144 calls.
Its quality gate passed: **100.00%** usable.
Confirmed recorded campaign charges: **$1.761776**.
The two unresolved individual timeout charges remain unknown; they are not
invented or redistributed among the calls.

## Watch one recorded market

The replay is the first complete rules-only game in sorted game-ID order:
`informed-d00000-r0`. I selected it mechanically, before interpreting its P&L.
The paying suit is revealed to the reader, not to the agent. The interactive slider
reveals successive prints; executable replay verifies the full final balances.

![Trade tape from a mechanically selected game](assets/replay.png)

## What would a real study cost?

The October 4 planning ceiling is **$50**. The initial study is now a multi-model
comparison with shared deals against fixed bots, not the 200-deal frontier scenario
below. Candidate additions and sample size depend on preflight cost and usability;
see [the current cost plan](../cost-plan.md). The following calculator is retained
as an illustrative larger-study scenario, not the allocation to spend now.

The prepared expensive profile uses GPT-6 Sol, Claude Opus 5.5 and Gemini 3.1 Pro
Preview through OpenRouter with a common Bayesian anchor. It proposes 200 deals,
800 final games and 28,800 final calls, plus a 432-call preflight. No expensive calls
were made for this draft. Roughly 50 deals with the final lineup should first estimate
variance, token usage and cost; 200 is a candidate sample, not automatic sufficiency.

![Illustrative high-end production cost scenario](assets/budget.png)

At 2,500 input and 1,000 output tokens/call, standard checked rates imply **$604.13**
including preflight, before headroom. At 2,500 input / 3,000 output, **$1,422.62**.
These are scenarios, not forecasts: expensive models can use very different reasoning
budgets. The interactive calculator exposes the assumptions. Route premiums,
retries and long-context overrides require live checks and an explicit allowance.

## Connections worth testing

[The Price of Thought](https://arxiv.org/abs/2609.30705), submitted in September 2026,
reports no reliable portfolio-return gain from greater reasoning effort across its
tested families. Its stock-market task differs from Figgie; the useful next question
here is a separately controlled reasoning-effort intervention with cost included.

[From Knowing to Doing](https://arxiv.org/abs/2605.28359) controls historical-market
memory and decomposes returns. Generated hidden decks avoid that specific historical
price leakage; they do not prevent models knowing the game's rules or prior strategies.

[DiSilvio, Luo and Ozerov](https://arxiv.org/abs/2110.00879) studied Figgie agents in
2021, including fundamentalists, bottom-feeders and chartist feedback loops. That
provides controls and hypotheses; it does not validate this implementation or ranking.

## Evidence and limits

Clean commit `23091c373f1074f9a2138c1415b26d6ab38d7439`, prompt 1.2.
Analysis used commit `7cb7b7bf7d75265ae87be06a0dbcd9926f0e7212`; the exported data also records source
and dependency fingerprints separately from the implementation that generated the games.
Both preflights and both final quality gates passed. Each final condition has ten deal seeds, not eighty independent
games. Chips are not dollars; this is not a real investment task. Baseline flow
inference and indivisible tie-chip allocation are documented approximations/deviations.

Sources: [official Figgie rules](https://www.figgie.com/how-to-play),
[OpenRouter structured outputs](https://openrouter.ai/docs/guides/features/structured-outputs),
the papers linked above. Chart data: [data.json](data.json).
Study overview: [RESEARCH.md](../../RESEARCH.md).

The interesting question is which information changed which decisions, against which
opponents, and how confidently we know it. The final study has to earn its headline.

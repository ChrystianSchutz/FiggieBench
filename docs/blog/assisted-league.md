# 6 agents, a ten-dollar question

Status: **Completed exploratory league**.

Can affordable models make good market decisions, and can we compare them without mistaking a cheap token rate for a cheap game? Figgie gives each player a private hand, a public market and a settlement that makes only one suit valuable. Buying the right cards matters; so does the price paid.

[Interactive report](assisted-league.html) | [Curated evidence](assisted-data.json) | [Frozen study design](../assisted-league.md)

Known retained charges: **$3.780125**; 11 unresolved calls reserved at $0.950000. This includes qualifications and failed attempts, counted once; the first-stage allowance is $10.

## What plays, and what is being compared?

Luna, Muse Contributor, DeepSeek V4.1 Flash and GLM 5.3 Flash generate JSON actions with reasoning enabled. Jev 1.13 and Solar Decide choose through the native Decisions API from at most 26 legal options. All receive the same calculator, based on their initial hand and public observations. Hidden opponent cards never enter it; the menu offers legal moves, not a recommended action. These are comparisons of models with their scaffolds and frozen provider routes, including quantization.

## A ten-chip card can change settlement by sixty

The most common suit has 12 cards and is worth nothing at settlement. Its same-color partner is the goal suit. Each goal card pays 10 chips, but the player with the most also receives the remaining pot. In a ten-card goal suit, holdings 3/3/2/2 split the 100-chip bonus between A and B. Moving one goal card from B to A makes the holdings 4/2/2/2: A gains 10 card chips and 50 bonus chips. This is conditional settlement arithmetic, not an observed match or a recommended trade price; real players cannot see all hidden holdings.

![Illustrative majority-bonus transfer](assets/assisted-majority-example.png)

Mercury chat failed upstream probes; Mercury Decide passed qualification but free quota blocked launch. MiMo's attempted league stopped on a thinking-only response despite its full published output allowance. Its 14881 reported output tokens did not exhaust the configured 131072 limit. Failures remain diagnostic and billed; Solar's replacement was registered before examining profits and required fresh qualification.

## Buy comparisons, not duplicate evidence

The schedule has 10 independent final deals, 80 tables and 40 seat games per model. Every complementary three/three split is played with the same Bayesian bot at both tables. Four rotations give every model every starting hand; they add no independent deals. Model pairs share four seeds and 16 games; each model faces the bot on ten seeds.

![Independent seed coverage](assets/assisted-coverage.png)

## Profit first; rating second

Mean chip profit is primary. Confidence intervals resample whole deal seeds across both tables, retaining their dependence. Ten deals support an exploratory comparison; overlapping intervals and opponent effects prevent a precise universal leaderboard.

| Agent | Mean chips | 95% deal interval | Games |
|---|---:|---:|---:|
| Muse Spark Contributor | +22.93 | [+9.05, +34.60] | 40 |
| DeepSeek V4.1 Flash | +21.77 | [+11.72, +31.10] | 40 |
| GPT-6 Luna | +3.40 | [-9.10, +15.95] | 40 |
| GLM 5.3 Flash | -2.10 | [-18.27, +12.30] | 40 |
| Bayesian bot | -4.41 | [-15.29, +4.34] | 80 |
| Jev 1.13 | -10.40 | [-27.15, +4.58] | 40 |
| Solar Decide | -26.77 | [-38.23, -15.72] | 40 |

![Primary profit and uncertainty](assets/assisted-profit.png)

Muse averaged +22.93 chips per game; DeepSeek averaged +21.77. Their direct profit-difference interval spans zero, so this sample does not resolve a winner between them. Mean profit and the secondary Elo scale can order them differently because winning more often and winning more chips are different objectives.

Jev held 34.9% of goal cards at settlement, versus Muse's 23.6%, yet averaged -10.40 chips. Its accounting was -31.65 market cash flow + 32.50 card payout + 38.75 majority bonus, less the 50-chip stake. Accumulating valuable inventory does not by itself make a profitable policy; the interval still leaves Jev's mean uncertain.

Trading cash flow alone can mislead: spending on inventory reduces cash, then settlement and a majority bonus can restore value. Stated beliefs, inventory, liquidity provision and per-game profit spread describe different parts of a policy; none alone proves the mechanism.

![Cash flow, card settlement and majority bonus](assets/assisted-settlement.png)

![Descriptive belief scores, not independent observations](assets/assisted-beliefs.png)

![Useful and stranded inventory](assets/assisted-inventory.png)

![Quoting and taking existing quotes](assets/assisted-execution.png)

![Observed profit quantiles, not confidence intervals](assets/assisted-distribution.png)

Elo-scaled Bradley-Terry ratings summarize within-game profit ordering, with the Bayesian bot anchored at 1000. Direct pair scores remain visible because opponents can change the ordering; [Alpha-Rank](https://arxiv.org/abs/1903.01373) studies nontransitive games. This fitted rating is specific to the observed schedule.

![Secondary Elo intervals](assets/assisted-ratings.png)

![Direct pair profit-order scores](assets/assisted-pairs.png)

The direct point scores form a small cycle: Luna over Muse, Muse over Jev, and Jev over Luna, each 9/16. Each edge has only four independent seeds and different other opponents; this is a reason to inspect the match graph, not proof of persistent nontransitivity. A single Elo number cannot preserve every observed head-to-head ordering.

## The bill for a decision; the bill for a game

A model seat-game contains 12 decisions; a table's bill is the sum of its model seats, and bots cost no inference. Final game prices divide all final-phase charges, including failed and replayed attempts, by completed seat games. Qualification bills are separate; earlier diagnostic prices are standardized 12-call equivalents. Unknown charges never become zero.

| Model | USD / call | USD / usable answer | USD / completed game | USD / 100 games at this mean |
|---|---:|---:|---:|---:|
| GPT-6 Luna | $0.000325 | $0.000325 | $0.003898 | $0.389813 |
| Muse Spark Contributor | $0.000646 | $0.000646 | $0.007757 | $0.775707 |
| DeepSeek V4.1 Flash | $0.001258 | $0.001258 | $0.015092 | $1.509151 |
| GLM 5.3 Flash | $0.000636 | $0.000636 | $0.007637 | $0.763669 |
| Solar Decide | $0.000188 | $0.000188 | $0.002255 | $0.225527 |
| Jev 1.13 | $0.000154 | $0.000154 | $0.001853 | $0.185332 |

The admitted final league cost **$1.539679** in total, or **$0.019246 per whole table** (three model seats). Earlier qualifications and failed attempts cost **$2.240446** known, with unknown-charge reserves listed separately. This preparation overhead is part of the first-stage invoice, not each model's final-game price.

![Known final versus preparation costs and separate reserve](assets/assisted-bill.png)

![Measured game prices](assets/assisted-cost.png)

A lower output-token price can still buy a more expensive decision if the model produces many more reasoning tokens. Reported zero reasoning tokens does not prove no internal computation; excluding reasoning text does not remove its charge. Earlier versions, providers and efforts are separate treatments, not forecasts for this run or for Sol.

DeepSeek cost 3.87 times as much per game as Luna. It reported an average 5588 reasoning tokens per call, against Luna's 388; total output was 6240 versus 422. Output volume helps explain why a cheaper output-token rate need not mean a cheaper game; input rates and caching also affect the bill. This is observed accounting, not an experiment isolating the effect of reasoning.

![Reported output and reasoning tokens](assets/assisted-thinking.png)

![Measured cost versus profit with uncertainty](assets/assisted-value.png)

Stability: 2880/2880 final calls were usable, with a largest model p95 of 308.5s. Earlier failed probes remain in costs and outside the final ranking.

## The next expensive move is a bridge

The preregistered Sol bridge uses ten fresh deals and full rotation against Luna, Muse and the bot: 40 final Sol games, with a disjoint preflight first. That pilot must measure real cost and quality before any expensive batch. Sol has not been called and has no measured price or rating here; the campaign ceiling remains $50. Publish this as an exploratory research alpha after release CI and a privacy review; a stronger ranking needs independent extension and a precision justification.

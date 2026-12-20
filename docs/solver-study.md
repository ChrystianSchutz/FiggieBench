# Figgie solver study

## Frozen design

The primary outcome is the change in mean net chips per game when a candidate
replaces the reference fundamentalist in a four-player market. The other three
players, cards, rotation and decision cadence are held fixed. Each field has
equal weight. A second experiment seats the two selected policies at the same
table with the reference fundamentalist and spread trader.

| Phase | First seed | Independent deals | Decisions per table | Use |
|---|---:|---:|---:|---|
| Screen | 761000 | 16 | 96 | Select one variant per new family by mean net profit over all four fields. Break exact ties by descending policy name. |
| Confirm | 871000 | 64 | 96 | Compare both frozen winners and the reference on the four original fields and in direct competition. |
| Stress | 981000 | 32 | Up to 240 | Change both the opponent pools and scheduler. Report separately. |

All phases use four cyclic rotations per deal, the production engine and the
standard four-player pot. The study runner supplies neutral seat aliases and a
constant game ID so each seat gets the same random stream across policies and
the observation omits policy names and the experiment's seed identifier.
Screening and confirmation use equal turns. The stress
test uses the engine's independent Poisson clocks. It tests transfer under a joint
change in opponents, trading horizon and schedule. Attribution to any one of the
three would require another experiment.

The round-robin scheduler shuffles the seat sequence once for each seed. Four
cyclic rotations balance the starting hands. They sample four of 24 assignments
of policy identities to that seat sequence. In particular, turn adjacency within
a given deal can be uneven. The direct-table estimates initially condition on
this rotation design. The native engine draws a new order each tick.

| Field | Fixed opponents |
|---|---|
| Retail | Noise, passive seller, longest-suit tilt |
| Liquidity | Spread trader, pickoff trader, passive seller |
| Informed | Reference fundamentalist, bottom feeder, hoarder |
| Momentum | Chartist, spread trader, reference fundamentalist |
| Pressure (stress) | Hoarder, tilt, reference fundamentalist |
| Informed market maker (stress) | Default adaptive maker, paper fundamentalist, spread trader |

The screen includes the reference and paper fundamentalists, spread and pickoff
controls, and the policy variants listed in the study runner. The paper baseline
implements the geometric valuation in DiSilvio, Luo and Ozerov. Our measurements
apply to the implementations and market rules in this repository.
[Original study](https://arxiv.org/abs/2110.00879)

### Analysis

For each seed, average over rotations and fields before taking a difference
between policies. Resample the paired seed differences 10,000 times. Report
simultaneous percentile intervals for the two primary confirmation contrasts
using Bonferroni (97.5% per contrast, nominal 95% family coverage). All other
intervals are descriptive, pointwise 95%. Report absolute performance, trading
cash flow, terminal payouts, trade counts, rejected decisions and final belief
Brier scores where available. A negative net result and a positive improvement
over a comparator can coexist.

The direct tables additionally compare the selected strategies head to head.
The subscription-model diagnostic has its own seeds, treatment and call ledger.
Use it to inspect decisions and reliability. A handful of LLM games cannot
establish a ranking.

### Reproduction

From the repository root, with its Python environment active, run:

```powershell
python -m scripts.solver_study screen --root results/my-solver-study
python -m scripts.solver_study confirm --root results/my-solver-study
python -m scripts.solver_study stress --root results/my-solver-study
python -m scripts.solver_report results/my-solver-study
```

Use a fresh path under `results`. Each algorithmic phase writes a frozen
standard benchmark configuration, a numbered private run note, per-table outcomes
and a manifest with source, configuration and result hashes. Each game ID and
seed also reconstruct the game on the regular engine. Confirmation and stress
derive their selection from the completed, hashed screen. Study runs require
only local CPU. Live subscription calls use the separate CLI harness.

### Matched execution follow-up

After the screen selected the pure taker, and before analyzing confirmation,
we fixed a 2 × 2 follow-up. All four variants take resting quotes and never
provide liquidity. Cross public inventory constraints and counterparty-specific
valuation (on/off together) with the majority-bonus term (on/off). Use all
four original fields, 48 fresh deals starting at 1051000, 96 decisions and four
rotations. Report both main effects averaged across the other factor and their
difference-in-differences interaction, with pointwise seed bootstrap intervals.
Run `python -m scripts.solver_study mechanism --root results/my-solver-study`.
The separate [independent challenge](solver-external-challenge.md) specifies the
external comparison.

### Second-generation execution policy

First-generation external results motivated a hybrid: the pure taker lost chips
in the SharkLive/pickoff/seller field while the fixed-price adaptive maker
profited. We use that result as development information. It cannot establish
that the new policy generalizes. The hybrid competes on separate seeds under a
new, frozen protocol.

1. Screen three policies: online maker gate with learned prices, fixed maker
   weight with learned prices, and online gate with fixed price priors. Include
   the original `taker` and `no_flow` finalists. The four equally weighted
   fields are retail, informed, Shark/fundamentalist/spread and SharkLive/pickoff/seller.
2. Use 16 deals starting at 1291000, all four cyclic rotations and 96 decisions
   across the full four-minute clock. Select the hybrid with highest pooled
   mean profit, breaking ties by descending name.
3. Freeze that hybrid. Play 48 new deals starting at 1391000 under the same
   design. The two primary contrasts are paired differences in pooled net chips
   against each original finalist, with nominal 97.5% intervals for the two
   comparisons. Also play a direct table of the selected hybrid, both original
   finalists and SharkLive. Publish the results regardless of sign.

Use the same study command with `hybrid_screen`, then `hybrid_confirm`.

# Which Figgie bot wins?

The ranking changed across the two trading environments. On FiggieBench's
96-decision tables, a bot that takes profitable resting orders earned 61.48
chips per game across four fixed opponent pools. It lost 14.15 in an independent
simulator against two Shark policies and an adaptive maker. Engine, turn order,
operation allowance, deal generator, tie settlement and opposition changed
together in this comparison.

## The first-generation field test

All numbers in the next table are mean net chips per game. Each substitution
replaces the focal player and holds the three opponents and four starting hands
fixed. The direct tables compare strategies within a single market.

| Held-out setting | Reference fundamentalist | Exact inventory taker | Adaptive maker with fixed price priors |
|---|---:|---:|---:|
| Four original fields, 64 deals | +16.73 | +61.48 | +56.55 |
| Poisson clock and two new fields, 32 deals | +3.88 | +41.11 | +34.61 |
| Two fields with external Shark opponents, 64 deals | +4.69 | +20.34 | +32.71 |
| SharkLive + pickoff + seller, same external deals | +3.89 | −7.04 | +27.54 |

The two prespecified primary improvements over the reference are **+44.75**
([38.34, 51.39]) and **+39.82** ([34.96, 44.55]). Each interval is a
97.5% percentile bootstrap interval across 64 independent deals. The two
intervals use a Bonferroni adjustment. On the direct confirmation table the
taker trails the adaptive maker by 6.38 chips, with a pointwise 95% interval
of [−17.46, 5.01]. The primary experiment uses four of the 24 possible assignments
of policies to hands. FiggieBench shuffles the move order once per deal and
retains that order within the game. The identities moving before and after a
policy can change across seeds. Relative order is only partially balanced
within any one rotation block.

## Where the edge comes from

An opponent's offer proves they can deliver a card. Combining that observation
with earlier purchases and sales sets a lower bound on what they held at the
deal. The inventory solver counts initial allocations consistent with all
these bounds and the fixed ten-card hand sizes. Under each feasible world it
computes how a one-card transfer with the actual counterparty changes settlement,
including the majority bonus and chip remainders on ties. This conditions on
public feasibility. A strategic player's choice to offer can carry further
information that the model omits.

On 48 fresh deals, four taker variants traded under exactly the same execution
rule. Including majority value added **10.80 chips** per game [6.55, 15.08],
averaged across the two information treatments. The public inventory and
named-counterparty treatment added **5.08** [2.90, 7.36]. Their interaction
was **+1.30** [−2.28, 5.03]. The joint treatment changes both belief and valuation,
so its effect cannot be assigned entirely to more accurate goal predictions.

The finite-horizon planner also competed. Its depth-two and depth-four variants
averaged +62.53 and +61.57 chips in screening, compared with +64.28 for the
taker. It estimates quote arrivals from recent public orders, then solves a
cash- and inventory-constrained per-suit decision problem. These estimates
freeze the other players' behavior. Screening did not select either depth for
confirmation.

## Independent market and opponents

The FiggieBench external direct table seated the taker, Shark, SharkLive and
the reference. The taker led Shark by 4.91 chips [−3.36, 13.39] and SharkLive
by 6.05 [−2.81, 15.09]. Each seat could submit one action at a time.

In the pinned upstream simulator, all four players operated under the native
240-tick clock and the native 20-operation allowance. Across 128 games (32
independent deals), SharkLive earned +36.30, Shark +34.67, the exact taker
−14.15 and the adaptive maker −56.82. The taker–SharkLive difference was
−50.45 [−64.85, −36.09]. This replication changes the engine, cadence and
fourth player together. It shows a ranking reversal across settings and does
not identify a single cause.

Settlement separates the native loss into two parts. SharkLive's trading
cash flow exceeded the taker's by **47.79 chips per game** (+34.50 versus
−13.29). The taker actually received slightly more majority payout, 28.44
versus 28.12. SharkLive earned 12.26 passive fills per game, while the taker
initiated all 11.86 of its fills. These observations locate most of the gap
in the prices and quantities traded.
[Upstream policy and compatibility](external-shark.md) · [Native protocol](native-shark-protocol.md)

## Can one policy handle both markets?

The second-generation hybrid compares a counterparty-specific immediate trade
with a resting quote. Its online gate updates from fills, displaced orders and
the frequency of profitable displayed trades. Screening selected fixed price
priors with that gate. On 48 fresh confirmation deals its pooled profit was
+51.74 chips, compared with +46.31 for the taker and +51.81 for the adaptive
maker. The two primary paired differences were **+5.43** [0.93, 9.75] and
**−0.06** [−2.65, 2.52]. That supports an improvement over pure taking for
this mixture. The additional complexity yielded no measurable pooled improvement
over the simpler adaptive maker.

On the direct table the hybrid earned +20.20, the adaptive maker +8.09,
SharkLive −10.81 and the taker −17.48. At the fixed SharkLive/pickoff/seller
table the hybrid recovered +44.01 chips relative to taking. It gave up 11.76
chips in the informed field and 9.95 in the Shark field. The native-engine comparison above was
registered for the two first-generation finalists.

## Codex and Claude played real decisions

The native subscription harness invoked GPT-6.2 Sol and Claude Opus 5.5 on
258 decisions across a route check and two rotated diagnostics. All 17 games
replayed. In the longer diagnostic, with twelve decisions per seat, Sol earned
+12.75 chips, Opus +9.125, the taker +1.25 and the reference
−23.125. Four rotations of each of two deals give eight games. A model skill
ranking would require more independent deals.
[Live configurations, action counts and billing evidence](solver-cli-pilot.md)

## Can tuning beat the upstream incumbent?

Eight configurations varied execution, information weighting and inventory
management in SharkLive's own code. On eight development deals the protected
maker configuration ranked first among the challengers. On 32 unseen deals it
trailed stock Shark by **2.44 chips** [−8.46, 3.73] and stock SharkLive by
**4.03 chips** [−9.69, 1.21]. In a separate direct table it finished **18.40
chips behind SharkLive** [−30.71, −6.00]. The stock SharkLive configuration
remains our choice on the tested native simulator. The regular FiggieBench
adapter exposes that preset for one-operation comparisons under its own rules.
[Frozen search grid and native reproduction commands](shark-parameter-search.md)

## Evidence checks

The seven FiggieBench CPU phases produced 16,704 complete tables and 1,732,608
decisions over 288 distinct deal seeds. The upstream replication adds 128 games
on 32 different deals. The native parameter search adds 1,536 games on 40 more
deals. Including 17 live CLI games, the study comprised **18,385 games before
review**. The seat-order and operation-cap controls bring the total to **22,033**.
All ten algorithmic phase manifests match their recorded Git package
and runner hashes, including the phases whose working-tree flags reported
local edits. A deterministic audit replayed all four rotations of one deal
in each field and treatment, 656 games in total, with exact agreement on
the stored per-player results. Replay games are excluded from the sample size.
The CLI pilot has its own documented working-tree snapshot.

## Reproduce the study

The named policies work with the regular FiggieBench registry. The local
example runs four of them together and has no provider dependency. To reproduce
the experiments and heatmap, follow the frozen phase commands and install the
independent opponent before its phases. Replaying one full rotation block in
every field verifies stored outcomes with
`python -m scripts.verify_solver_study results/my-solver-study`.
[Playable configuration](../configs/benchmark/solver-showcase.yaml) ·
[Frozen design and statistics](solver-study.md) · [Live CLI games](solver-cli-pilot.md)

## Sensitivity to seating, trading rules and field choice

**Seating.** We played the 20 missing assignments on each of 176 direct-table
deals. Across all 24 assignments the taker–SharkLive gap was +5.89 chips
[0.31, 11.38] at the external table. The adaptive maker beat the taker by
11.58 [7.14, 15.98] at the original finalists' table. At the hybrid table,
the hybrid led the taker by 33.21 [29.39, 36.97] and the adaptive maker by
8.11 [4.65, 11.77]. All 18 intervals for *the change from four to 24
assignments* included zero. Each interval is pointwise 95%. The post-review
analysis shares its deals with the original comparison.
[Full set of contrasts](solver-seating-sensitivity.md)

**Operation allowance.** In the original Shark simulator we changed just one
rule, limiting all four seats to one operation per turn. On the same deals
and native schedules, the taker's gap to SharkLive improved from −50.45 to
−30.70. The paired change was **+19.75 chips** [4.78, 35.48]. SharkLive's
remaining lead at the lower cap was 30.70 [17.16, 43.66]. This identifies a
contribution from the allowance in this lineup while holding the engine,
opponents, turn order and settlement fixed. We recomputed all 128 original
20-operation tables before accepting the comparisons.
The initial one-operation run overlapped local library edits. A second
execution from clean commit `338f1aa` reproduced the entire intervention
journal and summary byte for byte and rechecked all 128 archival games.
Both runner hashes and the package digest match that commit. The second
execution adds zero independent games.
[Paired control protocol](native-cap-control.md)

**Field choice.** In the first confirmation, the inventory taker outperformed
the reference on 63 of 64 deal averages. Omitting any single field leaves a
mean advantage between 37.82 and 50.70 chips. For the hybrid–taker contrast,
omitting one deal at a time leaves the mean between +4.97 and +6.22.
Omitting the entire SharkLive field changes the mean from **+5.43 to −7.42**.
The positive pooled result is robust to any one deal and depends on including
that class of counterparties. The fixed fields have no estimated population
frequencies, so the study does not estimate performance in an arbitrary
distribution of markets.

The two controls added 3,648 new games, for a final total of **22,033**.
The fully enumerated direct comparison reused 704 already-counted tables.
The 128 archival replays are also excluded from this total.

### Replication kit

`python -m scripts.solver_effects --root results/my-solver-study` exports
rotation means per field and deal, a PDF figure, six paired primary estimates,
and leave-one-field/deal-out diagnostics under `research/`. The ZIP includes
an independent CSV analysis command and a SHA-256 manifest. It can rebuild the
six primary comparisons without the FiggieBench package, raw play logs or
access to any model. [Using the Python library](solver-library.md)

The [companion manuscript](solver-paper.tex) describes the estimand, the
held-out comparisons, the native simulator control and the fresh counterparty
replication in four pages. To rebuild the PDF, first generate the replication
figure following the [fresh-deal protocol](solver-composition.md), then the primary
figure using the command above with `--root results/solver-study-20261122`,
then run the following command from the repository root.

```shell
tectonic --outdir results/solver-study-20261122/research docs/solver-paper.tex
```

### Fresh-deal replication

The follow-up added 3,072 games, bringing the combined total to **25,105**.
In the equal mixture the hybrid again beat the taker, now by 10.74 chips
[7.16, 14.30]. Its estimated gain over the simpler maker reached 4.20
[1.43, 6.96]. The latter interval exceeded the five-chip equivalence margin.
The previous negative estimate after removing the SharkLive lineup did not
replicate. For the new deals it was +1.49 with an interval spanning zero.
The earlier 48-deal holdout and the new 64-deal replication remain separate.
See the [protocol and detailed results](solver-composition.md).

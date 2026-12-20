# Exhaustive seating sensitivity

The original FiggieBench direct comparisons used four cyclic seat rotations.
Those rotations balance hands over policies but do not average all opponent
arrangements within a deal. This follow-up fixes every policy, seed, deal,
seat alias, random stream, clock and decision limit at the original setting.
The source ledgers and their published estimates stay intact.

| Original direct table | Base order of policies | Seeds, inclusive | Original games | Additional games |
|---|---|---|---:|---:|
| Confirmation | taker, no_flow, reference, spread | 871000–871063 | 256 | 1,280 |
| External | taker, shark, sharklive, reference | 1091000–1091063 | 256 | 1,280 |
| Hybrid confirmation | online_static_prices, taker, no_flow, sharklive | 1391000–1391047 | 192 | 960 |

**Protocol fixed before the additional games.** Reuse each occupied seat tuple
in the hash-verified direct ledger. Play the 20 missing permutations exactly
once on the same seed. Require all 24 distinct tuples for every seed, matching
policy names and seat indices, the original goal suit, and 96 decisions.
All six unordered policy pairs in each field are reported in base order.
For each deal and pair, average the within-table chip difference first over
four cyclic arrangements, then over the full 24. Estimate both means and
their paired change (full minus cyclic). Use 10,000 percentile bootstrap
draws of the whole deal, seed 74531, pointwise 95% intervals. The change
measures seating sensitivity on these same deals. This retrospective
extension supplies no new independent deals.

For each field and policy pair, count actual adjacent *decisions* both
directions. Reconstruct the production scheduler's seed-specific shuffled
cycle, repeat for the observed decision count, exclude the first decision
from predecessor counts and include transitions between cycles. Check the
per-seat decision counts against the archived rows. The fixed-seat clockwise
neighbor need not be the policy that actually moved immediately before a player.

```powershell
python -m scripts.solver_seating_sensitivity results/solver-study-20261122 --workers 12
```

The augmentation writes only to a fresh `seating` directory within the study
and its private operator note. Its ledger contains only the new tables.
`summary.json` combines the original and new evidence. The heatmap renders
all contrasts and the counts of directed predecessor transitions.

## Results

All 3,520 additional games completed, adding 337,920 decisions. Together with
704 archived games, the augmented sample contains 4,224 tables on 176 original
deals. Every deal has exactly one table for each of the 24 assignments.

| Field | First policy minus second | Four rotations | All permutations [95% interval] | Paired change [95% interval] |
|---|---|---:|---:|---:|
| Confirmation | Taker minus fixed-price maker | −6.38 | −11.58 [−15.98, −7.14] | −5.20 [−15.07, 4.98] |
| External | Taker minus Shark | 4.91 | 8.46 [2.77, 13.91] | 3.54 [−2.60, 9.76] |
| External | Taker minus SharkLive | 6.05 | 5.89 [0.31, 11.38] | −0.15 [−7.46, 6.83] |
| Hybrid confirmation | Hybrid minus taker | 37.68 | 33.21 [29.39, 36.97] | −4.47 [−11.11, 2.55] |
| Hybrid confirmation | Hybrid minus fixed-price maker | 12.10 | 8.11 [4.65, 11.77] | −3.99 [−12.26, 4.43] |
| Hybrid confirmation | Hybrid minus SharkLive | 31.01 | 25.07 [19.36, 30.61] | −5.93 [−14.14, 2.31] |

After averaging all seat assignments, the pure taker earned more than both
ported Shark policies in the external lineup. In the hybrid lineup, SharkLive
earned 8.13 more than the pure taker [3.93, 12.52]. These fields also use
different deal samples, so the reversal alone cannot isolate the effect of the
other two players. Every one of the 18 paired intervals for the
change from four to 24 arrangements contains zero. The full-design intervals
are often narrower because averaging removes within-deal seating variation.
All intervals here are pointwise.

With four rotations, realized transition counts across the 12 distinct
ordered policy pairs ranged from 1,855 to 2,181 in confirmation, 1,803 to
2,188 in the external field and 1,425 to 1,710 in hybrid confirmation. With
24 assignments every ordered pair appeared exactly 12,160 times in each
64-deal field and 9,120 times in the 48-deal field. A separate reconstruction
verified the assignments, all archived hashes, 96 decisions and chip conservation
for every table, and all 18 unrounded mean contrasts.

The new table ledger has SHA-256
`957e9ce2833e5c996a8ab9f92d0eed22e0e321f898c808f4130b4f3a5fa9407b`.

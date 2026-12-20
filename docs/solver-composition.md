# Prospective replication under changing counterparty frequencies

The first hybrid holdout showed a sign reversal after removing the SharkLive
field. Its outcomes informed this protocol. All estimates in this replication
use fresh deals. The four fields and three focal policies are frozen.

Run `python -m scripts.solver_study composition --root results/solver-composition --workers 8`.
Use seeds 2301000 through 2301063, the earlier 96-decision market, four cyclic
hand rotations and the original retail, informed, Shark and SharkLive lineups.
Each of the 64 deals contributes 48 tables. Each table has one substituted
focal player. Use all 3,072 new tables once; do not stop early or retune.

For each deal and field average each policy's four net profits. Vary the
frequency q of the **entire SharkLive/pickoff/seller lineup**, distributing
the remaining weight equally among the other three fields. This changes the
distribution over games, with fixed gameplay within a field. It does not
isolate the behavior of the individual SharkLive player.

Two primary questions use the equal-field mixture (q = 0.25). Does the hybrid
earn more than the taker? Is the hybrid practically interchangeable with the
adaptive maker within a preselected five-chip margin in mean focal profit?
Use two-sided 97.5% percentile intervals, 10,000 paired resamples of the 64
deal clusters, NumPy generator seed 623711. Require a strictly positive lower
bound for superiority and both endpoints strictly inside (-5, 5) for the
equivalence decision. The five chips are an operational tolerance chosen for
this comparison, equal to one fortieth of the standard 200-chip pot.

For the hybrid minus taker contrast report both endpoint effects q=0 and q=1,
any internal linear break-even weight, and gains at q=0.10, 0.25, 0.50. For
uncertainty over the whole curve construct paired 97.5% percentile intervals
at each endpoint and interpolate the bounds. By Bonferroni this gives a nominal
95% simultaneous envelope over all q, subject to bootstrap approximation.
Report where its sign identifies a preferred strategy; avoid a ratio interval
that silently drops bootstrap draws without a crossing. These analyses are
secondary. Keep earlier and new evidence separate. Report the share of deals
with positive gains and the minimum and maximum field means as descriptive
statistics. Do not interpret fixed fields as a random sample of human markets.

## Results from the frozen run

Protocol commit `cb8ca6e`, private RUN_0067. All 3,072 tables completed,
294,912 decisions, zero voids. The audit reconstructed the expected seats
and goal suit from every deal seed, reconciled profit for all 12,288 seat
outcomes and verified the journal, configuration, runner and package hashes.

| Hybrid minus comparator | Mean chips | Paired 97.5% interval | Positive deal means | Prespecified decision |
|---|---:|---:|---:|---|
| Inventory taker | +10.74 | +7.16 to +14.30 | 49/64 | Superiority established on the equal mixture |
| Adaptive maker | +4.20 | +1.43 to +6.96 | 41/64 | Equivalence within five chips not established |

| Opponent field | Inventory taker | Adaptive maker | Hybrid | Hybrid minus taker |
|---|---:|---:|---:|---:|
| Retail | 46.95 | 49.75 | 53.70 | +6.75 |
| Informed | 84.55 | 79.98 | 77.32 | −7.23 |
| Shark | 40.57 | 35.48 | 45.51 | +4.95 |
| SharkLive | 0.07 | 33.10 | 38.58 | +38.50 |

At frequencies of 10%, 25% and 50% for the SharkLive lineup, the estimated
hybrid gains against the taker are 5.19, 10.74 and 20.00 chips. At zero the
effect is +1.49 [−2.35, 5.33], at one it is +38.50 [31.50, 45.67].
The fitted line never crosses zero. The lower simultaneous bound crosses at
6.93%. This threshold applies to the stated weighting path. A market consisting
entirely of the informed field lies off that path.

## Reproduction

From the repository root after the simulation, run
`python -m scripts.solver_composition --tables results/solver-composition/composition --output results/solver-composition/analysis`.
The output contains a heatmap, a publication figure, the estimates and
a CSV with the four-rotation means for all three policies in each field and
deal. To recompute without reading the game journals, replace `--tables DIR`
with `--csv results/solver-composition/analysis/field-profits.csv` and use a
separate output directory. The standalone script uses Python 3.12+, NumPy
and Matplotlib for this CSV route.

The package `replication.zip` includes the standalone command and its data.
The table reader checks the archived journal fingerprint and the report
checks the numerical grid against its released fingerprint, even if the CSV
has been reordered. These two integrity checks were added after collection.

To add the verified results to the combined HTML report, include
`--composition-root results/solver-composition` when running `scripts.solver_report`.

## Independent checks of the solver's arithmetic

The settlement oracle covered 165 allocations of eight goal cards and 286
allocations of ten goal cards over four seats. These allow 4,080 directed
single-card transfers per payout schedule. For each transfer we compared the
changes in both the buyer's and seller's payouts with the cached marginal
values, including seat-order chip remainders. We also checked the standard
schedule against the engine separately from a second schedule with a 51-chip
ante and seven-chip card payout. A passing test establishes agreement with
the engine's settlement under these rules. It does not establish strategic
optimality or exact forecasting of future prices.

For the goal-suit posterior we enumerated all 286 possible ten-card private
hand histograms and all four offered suits. Given a candidate deck with m
unseen cards in the offered suit, the probability that two specified
opponents both hold at least one is
`[C(30,m) − 2 C(20,m) + C(10,m)] / C(30,m)`.
Multiplying this likelihood by each deck's hand likelihood provides an
independent oracle. Across all 1,144 cases the solver matched it within
absolute tolerance 1e−13 and relative tolerance 1e−12. This treats two
reveals as evidence of ownership and does not model the players' incentives
to post. Both oracles run in `tests/unit/test_solver_audit.py`.

## Where did the extra chips come from?

In an exploratory analysis after the prospective comparison, we kept all
four seats' cash flow and payouts in each matched substitution. A positive
number below means the same role earned more with a focal hybrid than with a
focal taker at the SharkLive/pickoff/seller table.

| Role | Change in net chips | Trading cash flow | Goal cards payout | Majority payout |
|---|---:|---:|---:|---:|
| Focal player | +38.50 | +12.79 | +7.03 | +18.69 |
| SharkLive | −22.49 | −20.69 | +2.66 | −4.46 |
| Pickoff trader | −8.00 | +10.59 | −5.59 | −13.00 |
| Passive seller | −8.02 | −2.69 | −4.10 | −1.22 |

The pickoff bot improved its trading cash flow and lost net chips after
settlement. The hybrid's largest component gain was the majority payout.
These differences compare two whole games; they cannot identify which
specific trades transferred money between a particular pair of players.
Each component sums to zero before rounding across the four roles in every
paired table. Run `python -m scripts.solver_incidence results/solver-composition/composition results/solver-composition/analysis`
for all 16 field/role estimates, descriptive pointwise intervals and the
1,024 underlying field/role/deal observations.

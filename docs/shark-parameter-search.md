# Native Shark parameter study

This is a parameter search over RasmusCodes' MIT-licensed Shark v13.3, pinned
to `b4750bca9c1dd00f0c8c1232652ce764aa3d1126`. The earlier native
comparison motivated this experiment. Every challenger starts from the original
`sharklive` policy. The deltas below fix its behavior before the search. The
result measures the value of these configurations on the specified opponents.
[Upstream trading policy and parameters](https://github.com/RasmusCodes/figgie-bot/blob/b4750bca9c1dd00f0c8c1232652ce764aa3d1126/figgie/shark.py).

| Treatment | Parameter overrides | Mechanism |
|---|---|---|
| tight_take | take_edge=0.5, take_frac=0.07 | Cross the spread on smaller estimated gains. |
| fast_quote | open_frac=0.65, open_markup=1, step_every=1 | Open closer to value and improve standing quotes each tick. |
| protected_maker | adverse=0.30, quote_frac=0.32, fill_lr_offer=5, fill_tau=100 | Demand more compensation when a resting quote fills. |
| soft_tape | smart_weight=0.35, smart_cap=4, smart_consensus=0.25, read_weight=0.25 | Reduce dependence on endogenous prices and correlated opponent quotes. |
| capped_votes | smart_player_cap=1.5, smart_total_cap=3, smart_confirm=3 | Cap signals per opponent and require longer confirmation. |
| early_corner | consolidate_at=0.35, max_pay=65, buy_halflife=4, alpha_start=4.5 | Price rival concentration sooner and pay up earlier for pivotal cards. |
| release_inventory | hold_dead=2, hold_goal=20, sticky_halflife=10, churn_guard=0.35 | Sell sooner after a suit loses support. |
| soft_fast | smart_weight=0.45, smart_consensus=0.30, buy_halflife=4, take_frac=0.10, open_frac=0.55, step_every=2 | Combine less reliance on extreme bids with faster execution. |

## Frozen comparison

- **Fields.** In `crowded` the focal seat faces Shark and two fresh SharkLive
  instances. In `counter` it faces Shark, SharkLive and the upstream
  CounterBot. Every seat is anonymous, starts fresh and sees its own cards and
  the public market. The upstream engine uses its standard 240 shuffled ticks,
  20 operations per seat per turn and fractional split of tied bonuses.
- **Development.** Evaluate all eight challengers and both stock controls on
  seeds 1691000–1691007. Four rotations in each field give 640 games. Choose
  the challenger with largest mean focal profit, weighting fields and deals
  equally. Break an exact tie by ascending treatment name. Stocks calibrate
  performance and are ineligible for selection.
- **Holdout.** Freeze the selected name and effective upstream parameters.
  Play the selected policy, stock Shark and stock SharkLive as paired focal
  substitutions on seeds 1791000–1791031 with both fields and four rotations.
  A separate direct table seats the selected policy, SharkLive, HandBot and
  NoiseBot on those same seeds and rotations. This phase has 896 games.
- **Inference.** Average rotations and fields within seed before subtracting
  either stock control. Bootstrap 32 paired seed clusters 10,000 times
  (NumPy seed 7253). The two primary contrasts use 97.5% percentile intervals
  each, targeting nominal 95% family coverage via Bonferroni. A claim of
  improvement over both stocks requires both lower bounds to exceed zero.
  Each field mean and the direct within-table gap to SharkLive use descriptive
  pointwise 95% intervals. The direct table also changes opponents and serves
  as a distinct transfer check.

## Reproduction and use

```sh
python -m scripts.fetch_external_shark
python -m scripts.shark_search dev --root results/my-solver-study --workers 8
python -m scripts.shark_search holdout --root results/my-solver-study --workers 8
```

The private directories are `shark-dev` and `shark-holdout`. The runner
verifies every substitution replayed the same dealt hands and native schedule,
and each policy occupied all four seats per cohort. The holdout verifies the
development table hash and recomputes the selection rule. Both manifests store
effective parameter values, frozen source and journal digests. The holdout's
`summary.json` contains `per_field_focal`, `primary_contrasts` and
`direct_gap_to_sharklive`.

To use a treatment in the FiggieBench one-operation market, import
`figgiebench.agents.algorithmic.external_shark` and set the registered
`external_shark` agent's `preset` parameter to the treatment name.
The native search uses the same parameter resolver. The one-operation
adapter and the native experiment have different execution schedules.

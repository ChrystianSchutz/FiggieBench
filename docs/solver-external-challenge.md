# Independent opponent challenge

Protocol fixed before the selection screen completed on November 22, 2026.
Run this transfer test after fixing both finalists on the 16 screening deals.
Use 64 fresh consecutive deals from 1091000 through 1091063, four cyclic
rotations and 96 decisions on the equal-turn schedule. Keep neutral seat IDs.

| Table | Seat under comparison | Other players |
|---|---|---|
| Shark | Each family finalist and the reference, separately | Upstream Shark, reference fundamentalist, spread |
| SharkLive | Each family finalist and the reference, separately | Upstream SharkLive, pickoff, passive seller |
| Direct | Highest screening mean among the two finalists | Upstream Shark, upstream SharkLive, reference fundamentalist |

In the direct table, use the same descending-name tie-break as in selection.
This design yields 1,792 tables. Report paired profit changes across the two
fixed fields and within-game gaps against each external preset at the direct
table. A pre-execution clock clarification sets the interval between decisions
to 2,500 ms so all 96 decisions span the four-minute round. This gives both
presets access to their late-game policies. An engine decision executes one
action for every seat. Cluster all uncertainty by the 64 deal seeds. All 95% intervals in this
additional experiment are descriptive. Both external presets come from one
independent implementation. They represent related policies.

Pin the upstream revision, verify file hashes and document every translation
between game interfaces. Reinitialize all policies at each table. Scores from
different engines or upstream matchmaking are outside this comparison.
[Upstream repository](https://github.com/RasmusCodes/figgie-bot/tree/b4750bca9c1dd00f0c8c1232652ce764aa3d1126)

Run the optional opponent installation and challenge from the repository root:

```powershell
python -m scripts.fetch_external_shark
python -m scripts.solver_study external --root results/my-solver-study
python -m scripts.solver_report results/my-solver-study
```

## Native-engine replication

Before examining any Shark challenge outcomes, specify a second, independent
implementation of the market. Use the pinned upstream engine for 32 fresh
deals (1191000–1191031), four cyclic seat rotations each, the native four-minute
schedule and its native allowance of up to 20 exchange operations per turn.
Seat the selected taker, the selected no-flow adaptive maker, Shark and SharkLive
together. Give both local policies the same operation allowance and reset every
policy between games. Check pot conservation, completed rotations and deal
identity. Report native final wealth minus starting cash, separate within-table
paired gaps to each preset and 95% seed-cluster intervals. Keep this table
separate from FiggieBench's one-operation market.

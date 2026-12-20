# The native Shark market

This replication uses the pinned RasmusCodes Python engine to deal, schedule,
execute and settle all four policies. Its table is the FiggieBench pure taker,
the fixed-distribution adaptive market maker, and upstream Shark and SharkLive.
The source and installation command for Shark are in the [opponent
notes](external-shark.md). The [preregistered challenge](solver-external-challenge.md)
defines the fresh deals.

## Decision opportunities

The native exchange shuffles the four players on each of its 240 ticks. Each
player gets one turn that tick and can submit up to 20 exchange operations.
Shark and SharkLive call their original trading routine. For a FiggieBench
finalist, a synchronous bridge asks its unchanged policy for an action, submits
it to the native exchange, and rebuilds the seat's observation from the updated
book. A pass, rejected order or exhausted allowance ends that turn. A rejected
order uses one operation. No seat reacts between turns. Both upstream policies
retain their native within-turn ordering of takes and quotes.

The maker's continuation estimate uses one remaining scheduled seat turn per
second. Multiple orders within a turn share the same simulated clock reading.
The bridge gives each policy its own hand and cash, seat aliases, the best
quotes, public card counts and public trade/quote events. Cancellations appear
through the current book snapshot. A trade clears the whole book. The native
exchange splits tied bonuses in fractional chips. Each deal starts all players
at 350 chips before the ante and resets every policy's memory.

## Matched tables and output

The same seed drives the native shuffle of the deck and of the players on each
tick in all four rotations. The game ID and player identifiers seen by
FiggieBench policies are constant across deals. The runner verifies each policy
occupies each seat once per seed and the four tables have identical hashes for
the dealt hands, deck composition and turn schedule. It checks zero-sum
settlement and operation caps. Each row records wealth change, cash from
trading, card and majority payouts, active and passive fills, exchange-order
counts and rejections. The trade hash is computed from the native tape in
chronological order.

The runner writes a numbered private note, frozen native configuration,
manifest, table journal and summary. The four local-versus-upstream contrasts
are paired differences within the same tables. The 95% intervals resample the 32
seed clusters 10,000 times after averaging rotations. They are pointwise
intervals. The native tables use a distinct deal generator and schedule and are
reported separately from the one-operation FiggieBench challenge.

```sh
python -m scripts.fetch_external_shark
python -m scripts.solver_native_challenge --root results/my-solver-study --workers 8
```

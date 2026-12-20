# Play for the majority with Contest

Contest runs entirely on CPU. It estimates the value of a transfer, charges
more to sell to a rival who has been accumulating the same suit and protects
the fourth and fifth cards when a sale could split the majority bonus.

## Run a local table

Run these commands from a checkout with the project environment installed.
Use a new private output directory each time. The experiment configs require
a clean Git revision. The following comparison runs entirely offline.

```sh
figgiebench run configs/benchmark/contest-signals.yaml -o results/signals-reproduction
```

In your own lineup, use this seat to play with the fitted policy.

```yaml
- id: local
  type: flow_contest
  params:
    fitted: true
    strength: 1.0
    bid_scale: 1.0
    sale_pressure: 0.25
    offer_weight: 1.25
```

## How it reads the table

The four-player solver enumerates the 286 possible ten-card hands for each
opponent. For each of twelve possible decks it chooses two hands and computes
the third by subtraction. Each legal allocation gets a weight proportional
to the product of the three multinomial coefficients. This accounts for how
many ordered deals produce those hands. The focal hand is fixed and all twelve
decks have the same suit sizes in different orders.

The solver tracks public transfers and discards impossible starting hands. An
ask or sale proves that the seller held a card. A high bid is weaker evidence.
It changes the weight of the hands that remain possible. Each opponent has
one replaceable signal per suit, evaluated before the transfer. Repeating the
same bid without a change in holdings cannot compound the signal.

With `fitted: false`, the policy favors bidders who have two to four cards
and hold several cards of the same colour in the other suit. With
`fitted: true`, it looks up a learned log likelihood ratio by action,
price band, current holding and same-colour partner holding. Only the
initiator contributes a new signal on a fill. Both players' holdings change.
The competition settings use a ten-chip payout and split prices below eight
from those at eight or above.

The probability calculation enumerates the feasible hands exactly. The
behavioral weights are estimates. Opponents may bluff, and a quiet market
can leave the prior largely unchanged.

The unit tests check every opening hand against every deck. Summing the
weights of all legal three-hand allocations must give the same count as
arranging the 30 unseen cards in a single sequence. This gives an
independent check on the packed hand indices.

## Reproduce the CPU selection

1. Run `contest-flow-dev.yaml` and `contest-fit.yaml` from
   `configs/benchmark/` into `results/contest-flow-dev` and
   `results/contest-fit`. The latter plays 24 variants across 32 training
   deals, with all four seat rotations.
2. Run `python -m scripts.contest_fit results/contest-fit`. The selector
   ranks by mean net chips and breaks ties by ID. The original run chose
   `f11`. Keep the original table schedule for reproduction.
3. Run `contest-holdout.yaml` into `results/contest-holdout`. This evaluates
   `f11` against the default flow model. Once these trajectories train the
   next version they no longer serve as a holdout for that version.
4. Run `python -m scripts.fit_order_signals results` to print the fitted
   coefficients. Compare them with
   [order_signals.py](../src/figgiebench/agents/algorithmic/order_signals.py).
   The trainer checks both config hashes, every seat and the end inventory.
   The two inputs contain 2,048 simulated games and no model calls.
5. Evaluate on `contest-signals.yaml`, with 192 fresh deals. The opponents
   and seat order stay fixed between paired tables. The policy with fitted
   weights also uses a different signal strength, so this measures the
   combined change.
6. Run `contest-execution.yaml` on 48 new training deals. Rank the 36
   fitted policies with the following command.

   ```sh
   python -m scripts.contest_fit results/contest-execution --grid configs/benchmark/contest-execution.yaml
   ```

7. Run `contest-execution-check.yaml` on 512 new deals. It pairs the
   winner (`e20`) with the previous policy (`e00`). The winner uses
   `strength: 1.45` and `offer_weight: 0.55`. The gain was +0.90 chips
   with a 95% deal bootstrap interval from −0.22 to +2.01. The positive
   mean qualified it for a match, though the interval includes zero.

| CPU comparison | Independent deals | Control | Candidate | Change in net chips per game |
|---|---:|---:|---:|---:|
| Default flow vs. Contest | 64 | −0.09 | +6.18 | +6.27 |
| Selected settings vs. default flow | 192 | +1.74 | +4.98 | +3.24 |
| Fitted signals vs. selected settings | 192 | +4.23 | +7.80 | +3.57 |
| Revised quotes vs. fitted signals | 512 | +9.10 | +10.00 | +0.90 |

Each row uses different deals. Compare within rows only. These opponents
were Consensus, a second Contest and Hybrid. Results against models require
separate games.

To reproduce a row, point the paired verifier at the completed directory
and its YAML file. For example, run

```sh
python -m scripts.contest_fit results/contest-signals --paired configs/benchmark/contest-signals.yaml
```

The command replays every settlement and checks both tables against the
planned cards and seats. Each metric lists the control mean, candidate
mean, difference and two endpoints of a 95% bootstrap interval. Each of
10,000 draws resamples whole deals after averaging the four rotations.
Lower Brier scores indicate better forecasts. Final Brier uses the last
decision of the focal player in each game.

## Audit an Astra match offline

The Astra configurations use the Codex subscription and require ChatGPT
login. Running them consumes subscription capacity. To check a finished match
without calling a model, pass the run directory and the original config.

```sh
python -m scripts.contest_match results/contest-v5-20261212 configs/benchmark/contest-v5-20261212.yaml
```

Add `--recompute-local` to run the original three CPU agents again with
only Astra's recorded actions. Use the same source revision as the match.
This also checks each observation digest, action, local forecast and the
entire public event stream. No model connection is needed. The six full
matches below reproduced all 5,952 CPU decisions across 248 games.

The verifier checks the game IDs, deal contents, seat rotations, call journal
and replayed settlement. Every response must match its original call,
attempt and recorded text. It checks the requested model ID through the
configuration and checks any resolved ID when available. It cannot verify
a server-side model revision that Codex never returns. A positive mean
Contest-minus-Astra difference wins that match. A match win alone cannot
establish which policy will perform better across other tables.

The `chips_per_game` breakdown settles each position at the actual goal
suit after every trade. A filled bid or offer counts for the player who
posted it. A buy or sell counts for the player who took that price. Both
include cash and the change in card and majority payouts. Trades between
opponents can also change a player's majority share. The verifier adds
those changes to the opening settlement and reconciles every seat to
its final profit. This breakdown uses hidden cards only after the game.

## What changed against Astra 6.3

The first winning version was v5, the fitted policy in the example above.
All matches used 32 decisions per game with Consensus and Hybrid as the
other two players. Each version faced new cards. A difference across rows
cannot isolate the effect of a policy change.

| Policy | Full games | Deals | Local | Astra 6.3 | Local minus Astra |
|---|---:|---:|---:|---:|---:|
| v1 | 24 | 6 | +2.42 | +3.29 | −0.88 |
| v2 | 24 | 6 | −2.29 | +2.50 | −4.79 |
| v3 | 15 of 48 | Incomplete | — | — | Interrupted |
| v4 | 64 | 16 | +1.38 | +3.14 | −1.77 |
| v5 | 64 | 16 | +7.58 | −5.34 | +12.92 |
| v6 | 48 | 12 | +3.38 | −1.90 | +5.27 |
| v5 repeat | 24 | 6 | −9.04 | −5.46 | −3.58 |

The v3 run exhausted disk space and left four unresolved call records.
Its partial results are excluded. Differences use unrounded scores.

V5 led on 12 of 16 deals. Its advantage stayed between +10.23 and +15.22
chips when omitting any one deal. It bought fewer cards (134 versus 178)
and collected a majority share in 31 games versus 29. Of the +12.92 gap,
+9.02 came from cash flow, +0.94 from card payouts and +2.97 from majority
shares, rounded separately. The exploratory deal bootstrap interval was
+3.91 to +22.36 before any adjustment for repeated attempts.

V6 won its separate match on 7 of 12 deals. The 95% deal interval ran
from −5.92 to +15.81. Its cards differed from v5's.

The independent v5 repeat used unchanged policy code, opponents and market
settings. It led on four deals but lost the other two by 18.75 and 36 chips.
Across the two v5 matches, the descriptive average gap was +8.42 chips per
game over 22 deals. The repeat alone failed to confirm a positive margin.
Keep the original and the repeat separate when assessing replication.

Pairing by seat and starting cards gives a second view. V5 finished ahead
on 44 hands, behind on 19 and tied once in the first match. In the repeat
those counts were 14, 9 and 1. Winning more hands can still cost chips if
the losses are large. The independent units remain the 22 deals.

## Which settings travel across tables?

Start with v5 for a mixed field. On 384 new deals, v5 averaged +28.67
chips and v6 averaged +27.29. The v6 change was −1.38 chips per game,
with a paired 95% deal interval of −2.16 to −0.57. V6 spent 2.86 more
chips on net purchases and recovered only 1.48 from extra payouts.

| Opponents | v6 minus v5 at 32 turns | v6 minus v5 at 48 turns |
|---|---:|---:|
| Noise, Seller, Tilt | −1.49 | −1.80 |
| Fundamentalist, Bottom Feeder, Hoarder | −3.02 | −3.80 |
| Counterparty, Consensus, Adaptive | +1.21 | +0.62 |

Both horizons and all three groups share the same 384 deals. The 18,432
games give each policy every starting hand. The overall estimate weights
all six settings equally within each deal before resampling. The breakdown
by group is descriptive.

To reproduce the comparison, run the two `contest-fields-*.yaml` CPU
configurations into directories named after each config. Then run

```sh
python -m scripts.contest_fit results/contest-fields-32 --fields results/contest-fields-48
```

The separate `contest-ablation-*.yaml` pair uses fresh cards. It compares
the original heuristic with v5's fitted signals at the same strength,
bid scale, sale pressure and offer weight. Verify these runs with

```sh
python -m scripts.contest_fit results/contest-ablation-32 --ablation results/contest-ablation-48
```

Changing only the signals reduced average Brier loss from 0.703 to 0.694.
It added +0.33 chips per game across 18,432 games, with a paired deal
interval from −0.60 to +1.26. The opponent mix mattered more than that
average suggests.

| Opponents | Fitted minus heuristic at 32 turns | Fitted minus heuristic at 48 turns |
|---|---:|---:|
| Noise, Seller, Tilt | −1.07 | −3.37 |
| Fundamentalist, Bottom Feeder, Hoarder | −1.22 | −1.22 |
| Counterparty, Consensus, Adaptive | +3.98 | +4.86 |

The fitted weights help most against market makers in these tests. For
experiments with other opponents, include a control with `fitted: false`
and keep all other parameters fixed. The two field studies use different
cards, so compare policies within each study.

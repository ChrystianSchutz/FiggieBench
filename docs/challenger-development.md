# Writing your own bot

FiggieBench runs each bot as one seat. Start with an existing policy, change one decision rule, and use the same deals and seat rotations to see what the change buys.

## Build and run a policy

For a first experiment, copy the short policy below into a new file under
`src/figgiebench/agents/algorithmic/`. Import its module in that package's
`__init__.py` so the CLI discovers it. The bot sells any card it holds into
a rival bid of 8 chips or higher, choosing the highest available price.

```python
from figgiebench.agents.base import BaseAgent, Decision
from figgiebench.agents.registry import register_agent
from figgiebench.engine.actions import NoOp, Sell
from figgiebench.engine.cards import Suit
from figgiebench.engine.state import Observation


@register_agent("threshold_seller")
class ThresholdSeller(BaseAgent):
    kind = "threshold_seller"

    async def act(self, observation: Observation) -> Decision:
        offers = []
        for suit in Suit:
            quote = observation.quote_view(suit)
            if (
                observation.hand[suit]
                and quote.bid is not None
                and quote.bid >= 8
                and quote.bid_owner != self.agent_id
            ):
                offers.append((quote.bid, suit))
        if not offers:
            return Decision(action=NoOp())
        _, suit = max(offers, key=lambda offer: offer[0])
        return Decision(action=Sell(suit))
```

Copy `configs/benchmark/challenger-field-test.yaml`, change the type of the
`counterparty` seat to `threshold_seller`, choose a fresh seed range and keep
the four rotations. Commit the policy and config, then run
`figgiebench run YOUR_CONFIG.yaml -o results/my-first-bot`. For the supplied
field design, `python -m scripts.challenger_report results/my-first-bot`
writes the HTML comparison next to the journals. The report labels the seat by
its config ID. Keep state on the bot instance, clear it in `reset`, and consume
public prints in `observe`. Only the seat's own cards are available in `act`.

## Development log

- **2026-11-28, baseline 2103f13.** Counterparty Maker learns which rival crosses a price. Consensus Trader counts one replaceable signal per rival and suit. Both reset between deals. The first CPU comparison uses 32 reserved deals, two opponent fields and a four-policy table.
- **Prospective development table.** One deal at seed 54112801, 16 decisions, with Astra, Counterparty Maker, Consensus Trader and Hybrid. Inspect public actions to identify one fix. Repeat on a fresh deal at 54112901 for a behavioral check. These short tables diagnose decisions. The held-out CPU comparison uses 53112900–53112931, full rotations, and the same opponent fields as the baseline. Record the source, intervention and observed outcome separately.
- **Changes selected before the holdout.** Astra posted a spade bid of 7 twice and Hybrid sold to it twice. Consensus processed both prints as seller signals only. On an executed trade, let the passive seat replace its posted signal at weight 0.75, between a quote (0.5) and an aggressive fill (1). Repeated prints from one rival still occupy one slot. Separately, review found that Counterparty subtracted the full bid price even in worlds where the seller held no card. Weight that cash leg by the seller's posterior delivery probability, including non-goal suits. Compare both revisions with the old code on identical fresh CPU seeds and report paired per-deal changes; retain unsuccessful variants as experiments.
- **Harness correction.** Four valid Astra calls triggered the global stop before settlement on the development table. Preserve the void attempt. Both short configs now allow the runner one slot of headroom above the four scheduled calls. Repeat the development table with the old bots, then check the revised bots on the fresh seed.
- **Rotated Astra check.** Freeze the revisions. Play both versions on seeds 54113001 and 54113002, four seats each. Compare per-policy net chips after averaging the four rotations within each seed. Two independent deals support a directional check only. Each batch is serial and schedules 32 Astra calls. A single seed seen during development will never become an Astra evaluation seed.

## Results against CPU opponents

Each version played 1,152 games on the same 32 previously unused deals. The
field mean weights the retail and informed tables equally. The intervals
resample whole deals and use the prespecified 97.5% confidence level.

| Policy | Original field mean | Revised field mean | Paired change | Interval |
|---|---:|---:|---:|---:|
| Counterparty Maker | +71.61 | +71.49 | −0.12 | −1.91 to +1.89 |
| Consensus Trader | +67.83 | +69.80 | +1.97 | −0.32 to +4.17 |
| Hybrid | +72.29 | +72.29 | 0.00 | |
| Adaptive Maker | +69.96 | +69.96 | 0.00 | |

Counterparty's revised bid calculation fixes a cash-flow error. Its observed
profit stayed close to the original. Consensus earned more chips on average
after incorporating the passive side of each fill. Either change could still
have a negative or positive field effect. Hybrid finished first on the field mean.

To reproduce the comparison, run the holdout YAML with the original policies
at `c4892b3` and the revisions at `be72d9d` in separate clean checkouts.
Run `python -m scripts.challenger_report REVISED_CPU --control ORIGINAL_CPU
--astra ORIGINAL_ASTRA REVISED_ASTRA` from the current checkout. This writes
`challengers.html` and prints the two paired changes by Astra deal.

## Results at the table with Astra

Two fresh deals, with every policy holding each hand once, produced eight
tables per version. Both challenger revisions played together. Astra made
fresh decisions for each table. Each game allowed 16 decisions in total.

| Policy | Original table | Revised table | Change in net chips per game |
|---|---:|---:|---:|
| Counterparty Maker | +3.000 | +3.000 | 0.000 |
| Consensus Trader | −6.625 | −2.875 | +3.750 |
| Hybrid | +4.250 | +2.125 | −2.125 |
| GPT-6.2 Astra | −0.625 | −2.250 | −1.625 |

Consensus gained 4.50 chips on the first deal and 3.00 on the second. Its mean
remained negative. Counterparty's changes were −1.00 and +1.00. The short
games and two independent deals leave long-game performance open. At a shared
table, the CPU substitution test gives the cleaner estimate of each individual
change because only one policy varies per CPU table.

The session used 76 valid subscription decisions, including four in one void
attempt.
All 3,456 CPU games and 18 completed Astra sparring games replayed successfully.
Keep both variants available by source revision. A future experiment should
reserve a new deal range and test the frozen policies with more turns before
using these results to select a production policy.

## Reservation Maker, 2026-12-09

**Idea.** Hybrid decides which suit and side to quote and prices its resting quotes
on a generic willingness ladder. Liquidating rivals sell into much lower bids than
that ladder assumes. The Reservation Maker keeps Hybrid's choice of action and only
reprices a resting quote. Every posted ask and every aggressive sale gives an upper
bound on that rival's selling price. Every posted bid and every lifted ask gives a
lower bound on its buying price. The bot picks the price that maximises the expected
surplus summed over the three rivals. A rival accepts with certainty at or beyond its
revealed bound and otherwise with the ladder probability. A bid never rises above
Hybrid's price and an offer never falls below it. All evidence is public and is
cleared at every deal. Source: `src/figgiebench/agents/algorithmic/reservation.py`,
tests in `tests/unit/test_reservation.py`.

**Design.** Each comparison seats the Reservation Maker and Hybrid in the same seat
against the same three opponents on the same deals, with four seat rotations. Per
deal, net chips are averaged over the rotations. The field mean weights the retail
and informed tables equally. The direct table puts each one against Counterparty
Maker, Consensus Trader and Adaptive Maker. Intervals resample whole deals 10,000
times at the prespecified 97.5% level.

**Development** (`configs/benchmark/reservation-dev.yaml`, seeds 71120000–71120063,
64 deals, 1,536 games):

| Table | Reservation | Hybrid | Paired change | 97.5% interval | Deals won / lost |
|---|---:|---:|---:|---:|---:|
| Retail | +60.00 | +56.09 | +3.91 | +0.46 to +7.36 | 52 / 12 |
| Informed | +83.19 | +80.60 | +2.59 | +1.30 to +3.96 | 58 / 5 |
| Direct | +1.51 | +2.73 | −1.23 | −3.43 to +0.95 | 25 / 35 |
| Field mean | +71.59 | +68.34 | +3.25 | +1.34 to +5.11 | 53 / 11 |

**Held-out evaluation** of the frozen source (SHA-256 of `reservation.py`
`3da485b2…de059`; `configs/benchmark/reservation-holdout.yaml`, seeds
72120000–72120127 reserved after development, 128 deals, 3,072 games, all complete):

| Table | Reservation | Hybrid | Paired change | 97.5% interval | Deals won / lost |
|---|---:|---:|---:|---:|---:|
| Retail | +62.12 | +56.25 | +5.87 | +3.83 to +7.99 | 109 / 19 |
| Informed | +83.22 | +81.28 | +1.94 | +0.90 to +2.78 | 120 / 5 |
| Direct | +2.66 | +3.06 | −0.40 | −1.88 to +0.99 | 70 / 49 |
| Field mean | +72.67 | +68.76 | +3.91 | +2.77 to +5.07 | 110 / 18 |

The gain against the retail and informed fields replicated on unseen deals. Against
the other challengers the difference is indistinguishable from zero. These are CPU
games only; no model played. Both runs used an uncommitted working tree
(`git_dirty: true`), so commit the policy before using it in any paid run.

To reproduce: `figgiebench run configs/benchmark/reservation-holdout.yaml -o RUN_DIR`,
then `python -m scripts.reservation_report RUN_DIR`.

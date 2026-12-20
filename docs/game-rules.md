# The rules FiggieBench implements

Figgie was created by Jane Street. This is an independent reimplementation of the
public rules for research purposes, and this file is the audit trail: what the engine
does, which line of code does it, and every place where it deviates.

## The deal

Forty cards in four suits, with sizes a permutation of `(12, 10, 10, 8)`. The 12-card
suit is the **common suit**; the **goal suit** is the other suit of the same colour —
spades with clubs, hearts with diamonds. So the goal suit holds either 8 or 10 cards,
and nobody is told which suit it is. Four players receive ten cards each; the whole
deck is dealt.

Only twelve deck configurations are legal, and they are enumerated once in
`engine/cards.py:ALL_DECK_CONFIGURATIONS`. The deal itself is a shuffle from a seeded
generator (`engine/deal.py`), which is what makes a game a function of its seed.

## The money

Each player antes 50 chips from 350, so play begins with 300 in hand and 200 in the
pot (`engine/state.py:GameRules`). No credit and no shorting: a bid above your cash and
an offer of a card you do not hold are both rejected, never trimmed to fit.

## The market

One market per suit, each showing at most one live bid and one live offer, every order
for a single card (`engine/market.py`).

- A bid becomes the live bid only if it is **strictly higher** than the current one; an
  offer only if it is **strictly lower**. A quote that matches the resting one is
  rejected as `not_an_improvement` rather than replacing it.
- A bid at or above the live offer trades immediately, at the **resting quote's**
  price, not at the aggressor's. Offers cross downward the same way.
- You cannot trade against your own quote (`self_trade`).
- **After any trade, every quote in every suit is voided** — not only in the suit that
  printed (`engine/state.py:_execute_trade` → `Market.clear_all_quotes`). This is the
  rule that makes the book degenerate by design, and it is why no resting quote can go
  stale between prints.

Players see the whole public tape with attribution: who posted which quote, and who
bought from whom at what price (`engine/view.py:render_event`). That is the only
channel between seats — Figgie is played by quoting, not by talking, so there is no
free-text message an agent could send another agent.

## Settlement

Each goal-suit card pays 10 chips from the pot. Whatever remains — 120 chips against an
8-card goal suit, 100 against a 10-card one — goes to the player holding the most goal
cards, split on a tie (`engine/settlement.py`). The engine asserts that the distributed
total equals the pot exactly; a mismatch raises rather than rounding quietly.

## Deviations, and why

**Indivisible majority splits.** The official rules say a tie "splits the remainder of
the pot evenly", which is not always a whole number of chips: three players tied on a
10-card goal suit split 100. FiggieBench keeps chips integral and conserves the pot
exactly by handing the leftover chips to the tied players in seat order. Seat order is
rotated across paired games, so over a full rotation block no seat gains from it.

**A price ceiling.** `max_quote_price` (1,000 by default) rejects quotes above a sanity
bound. Real Figgie has no such rule and does not need one; an agent in a feedback loop
with itself does. Rejections are recorded as `price_above_max`, so the guard is visible
in the results rather than silent.

**Discrete decision opportunities.** Real Figgie is continuous open outcry. The engine
gives each seat scheduled decision points — Poisson arrivals for realism, or a fixed
round-robin cadence when comparing expensive model agents at an equal call budget
(`engine/config.py:Scheduler`). Simulated latency between seeing the market and
reaching the book is configurable and defaults to zero.

**A finite decision budget.** `max_decisions` ends a round early. It is a cost control
for model runs; every run records the reason it ended (`time_expired`,
`decision_budget`, `no_activity`), so a thin market caused by a short budget cannot be
mistaken for a thin market caused by reluctant traders.

Any run that changes `GameRules` away from its defaults is a *structural variant* and
must not share a leaderboard with canonical runs.

## Where this is checked

- `tests/unit/test_cards.py`, `test_market.py`, `test_settlement.py` — the rules above,
  case by case.
- `tests/property/test_invariants.py` — cards and cash are conserved across every
  reachable sequence of actions.
- `tests/unit/test_leakage.py` — no observation can reach the deck, another player's
  hand, or the goal suit.
- `tests/golden/` — pinned posteriors and full game outcomes.

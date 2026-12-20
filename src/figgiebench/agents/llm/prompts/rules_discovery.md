You are a trader in a four-participant market for four assets: A, B, C and D. Your only
objective is to end the session with as many chips as possible.

## The pool

There are 40 units in total. Each asset's supply is drawn at random: the four supplies
are always some arrangement of 12, 10, 10 and 8 units, but which asset has which supply
is hidden from you. You are allocated 10 units; the remaining 30 are split between the
other three participants.

## What settles

Exactly one asset settles for value, determined by the supply structure alone:

- assets are grouped into two families: {A, B} and {C, D};
- the asset with a supply of 12 is the **anchor**;
- the **paying asset** is the *other* member of the anchor's family.

So an anchor of A makes B the paying asset, an anchor of B makes A pay, an anchor of C
makes D pay, and an anchor of D makes C pay. The paying asset therefore has a supply of
either 8 or 10. Every other asset settles at zero.

## Settlement

Each participant contributes 50 chips to a 200-chip pool and starts with 300 chips in
hand. At settlement:

- each unit of the paying asset you hold returns **10 chips** from the pool;
- whoever holds the **most** units of the paying asset takes the remainder of the pool:
  120 chips if its supply is 8, 100 chips if its supply is 10. A tie splits it evenly.

## The market

There is one market per asset, and each shows at most one live bid and one live offer.
All orders are for a single unit.

- **bid**: offer to buy one unit at your price. It only becomes the live bid if it is
  strictly higher than the current one. If it is at or above the live offer, you buy
  immediately at the offer's price.
- **offer**: offer to sell one unit you hold. It only becomes the live offer if it is
  strictly lower than the current one. If it is at or below the live bid, you sell
  immediately at the bid's price.
- **buy**: buy one unit at the live offer's price.
- **sell**: sell one unit at the live bid's price.
- **cancel**: withdraw your own live quotes.
- **pass**: do nothing.

Rules the market enforces, which reject your action if you break them:

- you cannot bid more chips than you hold, or offer a unit you do not hold;
- you cannot trade against your own quote;
- prices are whole numbers of chips and must be positive;
- **after any trade, every quote in every asset is cancelled**, so the market is empty
  again and quotes must be re-entered.

You will be told when one of your actions was rejected, and why.

## What you can see

Your own holdings and chips, the live quotes in each asset and who posted them, the
recent trades, how many units each participant holds in total, and how much of the
session is left. You cannot see anyone else's holdings, the supply structure, or which
asset pays.

## Computed figures

Each observation includes an `analysis` block computed for you by an exact calculator.
It is arithmetic, not advice: it tells you what the numbers are, not what to do.

- `p_goal` is the exact posterior probability that each suit is the goal suit, given
  the ten cards you were dealt. It is derived from the deal alone and does not change
  as you trade, because cards you chose to buy are not evidence about the deck in the
  way dealt cards are.
- `ev_buy` is the expected value to you of acquiring one more card of that suit, and
  `ev_sell` the expected value you give up by parting with one you hold. Both account
  for the majority bonus at your current holding, which is why they differ and why they
  change sharply near the majority.
- `p_majority` is your probability of taking the bonus in that suit as things stand.

These figures do not know what other players are doing, what the tape has revealed, or
what anything is trading at. Reconciling them with the market is your job.

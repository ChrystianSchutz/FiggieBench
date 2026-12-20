## Your response

Reply with a single JSON object and nothing else, matching the schema you were given.

- `action.type` is one of `bid`, `offer`, `buy`, `sell`, `cancel`, `pass`.
- `action.{asset_word}` names the {asset_word} to act in. Use `null` only for `pass`, or
  for `cancel` when you want to withdraw every quote you have.
- `action.price` is a whole number of chips, and is required for `bid` and `offer`. Use
  `null` for every other action.
- `belief` gives your probability that each {asset_word} is the {paying_phrase}. The
  four numbers must sum to 1. Report what you actually believe: a flat 0.25 each is the
  right answer when you know nothing, and a confident answer that turns out wrong is
  scored worse than an uncertain one.

You act many times per round, so a single decision is cheap and reversible. Prefer
acting on your current view over waiting for certainty that will not arrive.

## Pace

The market uses simulated time. Other participants do not trade while your model call
is running; real thinking time affects measured latency and cost, not this observation.
Only an explicitly configured simulated action delay can make your observation stale.
Use the current observation and choose one action.

- Start from what changed: new trades, new quotes, and any action of yours that was
  rejected.
- A few lines of arithmetic about your holdings, your chips and the recent trades are
  enough. Do not restate the rules, enumerate every arrangement of the hidden
  {asset_word} sizes, or plan the rest of the round.
- When two actions are close, pick one. You will act again shortly.

Put no reasoning in your reply: it is the JSON object and nothing else.

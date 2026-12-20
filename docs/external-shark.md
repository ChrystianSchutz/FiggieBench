# Independent Figgie opponent

The external challenge runs RasmusCodes' Shark v13.3 Python policy, frozen at
`b4750bca9c1dd00f0c8c1232652ce764aa3d1126`. The simulator preset, `shark`,
prices the majority race against individual counterparties, reads bids and accounts
for the value of waiting for information. The `sharklive` preset adds its live
market signals and resale learner. Both use the author's parameters. The source
and license identify RasmusCodes as the copyright holder. [Policy](https://github.com/RasmusCodes/figgie-bot/blob/b4750bca9c1dd00f0c8c1232652ce764aa3d1126/figgie/shark.py)
and [MIT license](https://github.com/RasmusCodes/figgie-bot/blob/b4750bca9c1dd00f0c8c1232652ce764aa3d1126/LICENSE).

## Reproduction

From the FiggieBench checkout, fetch the optional upstream source and run the
adapter tests.

```sh
python -m scripts.fetch_external_shark
python -m pytest tests/unit/test_external_shark.py
```

The downloader retrieves five Python modules and their license to
`results/external-shark/<commit>/`. It verifies the Git blob ID of every file.
The adapter repeats verification once per process before loading the policy.
No network connection is required during play. Importing
`figgiebench.agents.algorithmic.external_shark` registers `external_shark` with
the usual `build_agent` factory. Its `preset` parameter accepts `shark` or
`sharklive`.

## What the challenge measures

- **Information.** At reset Shark receives its starting hand, seat number,
  public player identifiers and rules. Its decisions receive its own current
  hand, cash, simulated time, public quotes and trade reports. Orders and fills
  go through the same FiggieBench engine as every other strategy. Both presets
  play from a fresh instance every round, so the live learner can use observations
  within that round. Previous rounds' goals, profits and learned parameters are
  unavailable to all seats.
- **Cadence.** The adapter maps elapsed simulated time to Shark's 240 ticks and
  stops its turn at the first submitted exchange operation. This preserves its
  priority for immediate trades and its native suit ordering for quotes. Its
  original simulator defaults to 20 operations per turn, allowing it to quote
  multiple suits at once. The single-operation test can favor the suits its
  quoting loop visits first. Budget-limited rounds may end before tick 239.
  FiggieBench supplies the same scheduler and opportunity cap to every seat.
- **Execution.** A cancel counts as one action. The engine delivers accepted
  quotes and trades to Shark. Its pending-bid logic sees withdrawals in the next
  book snapshot. Settlement uses FiggieBench's integer-chip tie division. The
  adapter is designed for canonical four-seat, zero-latency tables. [Upstream
  market contract](https://github.com/RasmusCodes/figgie-bot/blob/b4750bca9c1dd00f0c8c1232652ce764aa3d1126/figgie/engine.py).
- **Verification.** The differential fixture executes two independent engines
  with identical starting hands and public orders. For both presets and two
  seats it checks eight consecutive decisions against the first order from
  the upstream simulator with its operation budget set to one, and verifies the
  resulting hand and cash after each decision.

The author's published live rounds used the Figgie.com Hard bots and included
carryover between rounds. Those results provide provenance for the challenger.
The challenge in FiggieBench evaluates a distinct single-round treatment.
[Upstream results and experimental details](https://github.com/RasmusCodes/figgie-bot/blob/b4750bca9c1dd00f0c8c1232652ce764aa3d1126/README.md).

## Learned opponent search

Pranay Andra's Figgie Transformer is a separate published learned policy. Its
repository describes an ONNX runtime and reports win rates against scripted
opponents. The referenced revision keeps checkpoints outside Git, links no
trained-weight download, and offered no GitHub release asset when checked on
2026-11-22. Without the evaluated weights, a comparison with that trained policy
remains open. [Author's repository at the inspected revision](https://github.com/Pranay0302/figgie/tree/415c06b9c5570a01ade2a7d6e08b81f18d526513)
and [release index](https://github.com/Pranay0302/figgie/releases).

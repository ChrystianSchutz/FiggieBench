# Use a Figgie solver in Python

Build a local table, choose a policy and inspect each trade and final balance.
The bundled algorithmic solvers run on CPU and require no model credentials. The
package supports Python 3.12 and newer.

[Writing your own bot and the Astra sparring log](challenger-development.md)

[Run Contest with fitted trading signals](contest.md)

## Play against the bots

Open [the trading table](../table/index.html) in a browser from a local checkout.
The static JavaScript game runs offline. It deals 40 cards, gives each seat 24
turns, clears every order after each trade and settles the pot using benchmark
tie-breaking. Select a suit to post an order or take the displayed price.
You can choose your seat under **New deal**. The three opponents are ports of
Consensus Trader, Counterparty Maker and the online Hybrid with flow weight zero.
The browser shuffles its own deals and seats act clockwise. The Python harness
remains the source of benchmark results. The integration test replays its deals
against the browser implementations and allows equivalent floating-point ties.

The [interactive course](../table/learn.html) opens with a one-minute overview
of the objective, the hidden paying suit and the reason to trade. From there
you can take a seat, try a guided deal or read the full guide. The full course
ends with a six-question quiz after the independent bot round. Wrong answers
get specific feedback. Course progress is stored locally when
browser storage is available. A practice round in progress is kept separate
from the tutorial table. The original game's [rules](https://www.figgie.com/how-to-play)
describe its real-time format. Our practice table advances on turns.

Install the supplied wheel in a fresh virtual environment. Install its declared
dependencies with your usual package installer. For example, from a checkout
with the local delivery wheel available:

```shell
python -m pip install results/library-delivery/figgiebench-0.5.0-py3-none-any.whl
```

## Play a round

```python
import asyncio

from figgiebench.agents import build_agent
from figgiebench.engine import GameConfig, MarketConfig, Scheduler, run_game
from figgiebench.solver import create_solver

agents = [
    create_solver("maker"),
    create_solver("taker", "inventory_taker"),
    create_solver("hybrid", "hybrid_maker"),
    build_agent("reference", "fundamentalist"),
]
market = MarketConfig(scheduler=Scheduler.ROUND_ROBIN, max_decisions=96)
result = asyncio.run(
    run_game(game_id="example", seed=73, agents=agents, config=GameConfig(market=market))
)
for seat in result.outcomes:
    print(seat.player_id, seat.net_profit)
assert sum(seat.net_profit for seat in result.outcomes) == 0
```

In an application with an active asyncio loop, await `run_game(...)` directly.
`result.trades` contains executed transactions and `result.decisions` contains
requested actions, acceptance and rejection details. An individual game's profit
depends on the cards. Rotate the seats across many distinct deals to compare policies.

## Choose a preset

| Preset | Behavior and evidence |
|---|---|
| `adaptive_maker` (default) | Posts and takes one-card quotes with fixed price priors. The hybrid averaged 0.06 fewer chips on the initial holdout and 4.20 more on a fresh replication. The new interval exceeded the prespecified five-chip equivalence margin. |
| `inventory_taker` | Tracks public inventory constraints, estimates counterparty-specific transfer value including the majority bonus and takes profitable quotes. It requires opponents to supply liquidity. |
| `hybrid_maker` | Combines the inventory taker with the maker and adjusts the weight of resting quotes as it observes fills and taking opportunities. Field-specific results vary. |
| `counterparty_maker` | Quotes against recent aggressive fills. Each candidate price can attract different opponents, with different consequences for the majority bonus. |
| `consensus_trader` | Adjusts suit probabilities using one bounded signal per opponent and suit. Expensive bids and cheap offers shift the inventory solver's reservation prices. |
| `shark`, `sharklive` | Optional adapters for RasmusCodes' pinned policy. Each submits at most one action per FiggieBench opportunity. The original engine's 20-operation setting is a separate experiment. |

The `SolverPreset` type is exported from `figgiebench.solver`. Each factory call
returns a new instance of the engine's `Agent` protocol. For direct parameter
control, use the existing registry, for example
`build_agent("taker", "inventory_solver", {"quote_weight": 0.0})`.
[Evidence and operating conditions](solver-results.md)

## Connect your market

1. Create a separate agent for each active seat. At the start of a round call
   `await agent.reset(context)` with a `GameContext` containing the seat order,
   rules, market clock, that seat's initial hand, post-ante cash and an RNG seed.
2. Deliver visible events exactly once in engine order using
   `await agent.observe(event)`. Include accepted quotes, trades, cancellations
   and book clears, including the seat's own fills. A rejection is private to
   the seat that submitted it.
3. At each decision opportunity call `decision = await agent.act(observation)`.
   Supply the current `Observation` for that seat. Submit `decision.action` to
   the market for validation and execution. Feed back the resulting events.
   A forecast, when supplied, is in `decision.belief`.
4. Settle with the engine at round end. A subsequent `reset` starts a new
   round. Keep concurrent rounds on separate instances and serialize event
   delivery and decisions within each seat.

FiggieBench's engine implements this lifecycle. In a custom host, keep the
authoritative event state, execution and scoring in the caller. The API is
in-process Python. Deployment as a service and a cross-process wire protocol
are responsibilities of the host. Evaluate changes to the book or operation
budget under your own rules.

### Deployment decision

Use the wheel when the simulator or research notebook can call Python. A solver
instance owns one seat's private hand and event history. Hosting it in the same
process lets the caller preserve event order and replay the game using the same
inputs. The benchmark CLI already runs tournaments and records their evidence.

A service becomes worthwhile when a second, separately deployed application
needs the same managed policies, or when a non-Python trading engine needs a
wire protocol. At that point, specify ownership of round state, ordering of
events and retry semantics before exposing a decision endpoint. A repeated
fill delivered twice changes the agent's inventory estimate.

## Optional upstream source

The wheel includes the adapter and a downloader for the upstream MIT-licensed
source. To opt in, choose a directory for the pinned source files and set the
same location in the process that plays. For example, on PowerShell:

```powershell
$env:FIGGIEBENCH_SHARK_DIR = Join-Path $PWD "shark-b4750bca"
python -m figgiebench.shark_source --directory "$env:FIGGIEBENCH_SHARK_DIR"
```

On any platform, `--directory` takes precedence over `FIGGIEBENCH_SHARK_DIR`
for the fetch. The environment variable selects the runtime cache. Without
either setting, both operations use the research path
`results/external-shark/b4750bca9c1dd00f0c8c1232652ce764aa3d1126/` relative
to the working directory. The selected directory contains `LICENSE` and the
`figgie/` modules directly. During the first reset in each process the adapter
verifies all six files and loads the checked source bytes. Use
`create_solver("opponent", "sharklive")` to select the stock live-market preset.
The default bundled solver and Shark construction make no network calls.
[Source and compatibility](external-shark.md)

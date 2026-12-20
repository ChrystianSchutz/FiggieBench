# Figgie LLM Benchmark — Requirements & Research Specification

> Working title: **FiggieBench**
>
> This is an aspirational research specification, not a list of shipped features.
> Current implementation status and verified evidence: [../RESEARCH.md](../RESEARCH.md)
> and [the documentation](../README.md).
>
> Goal: build a reproducible, statistically defensible benchmark for evaluating general-purpose LLM agents in Jane Street's Figgie market game against algorithmic trading baselines.
>
> Primary audience: AI/LLM research engineers, quantitative developers, benchmark authors, recruiters reviewing a public technical portfolio.
>
> Status: requirements / implementation specification.
>
> Non-goal: clone the Figgie website UI or build a toy chatbot that “plays cards”.

---

## 1. Why this project exists

Most LLM benchmarks test static question answering, coding tasks, or deterministic games. Figgie is useful because it combines:

- partial observability,
- private information,
- Bayesian inference,
- adversarial and cooperative incentives,
- price discovery,
- continuous belief updates,
- market making,
- inventory/risk management,
- strategic interaction with heterogeneous agents,
- decision-making under time and token budgets,
- non-stationarity caused by other agents adapting their quotes.

A useful Figgie benchmark must answer more than:

> Which model ended with the most chips?

It should answer:

1. Can a general-purpose LLM infer the latent deck structure from a private hand and public order flow?
2. Can it convert beliefs into economically coherent prices?
3. Can it distinguish **information edge** from **spread capture**?
4. Can it manage inventory and majority optionality rather than merely chase the most likely goal suit?
5. Does additional inference compute improve expected P&L?
6. Does memory of prior market events improve calibrated beliefs?
7. Is an expensive frontier model better than a simple Bayesian/fundamentalist algorithm?
8. Which models create useful liquidity versus merely consume it?
9. How exploitable is each model by deterministic opponents?
10. How stable are rankings across opponent populations?

The benchmark should explicitly separate:

- **reasoning quality**,
- **market skill**,
- **inference/calibration quality**,
- **execution quality**,
- **economic efficiency**,
- **API/token cost**.

---

## 2. Prior art and novelty boundary

Do **not** claim that AI agents have never played Figgie.

Existing relevant work includes:

### Official Jane Street Figgie

Official rules define:

- 4 or 5 players,
- $350 starting bankroll,
- $200 pot each round,
- 40 cards,
- suit counts `12 / 10 / 10 / 8`,
- one hidden goal suit,
- goal suit is the same color as the 12-card common suit,
- goal suit contains either 8 or 10 cards,
- every goal card pays $10,
- the remaining pot goes to the player(s) holding the most goal cards,
- simultaneous/open-outcry style trading,
- quotes are cleared after every trade.

Official rules:
https://www.figgie.com/how-to-play.html

### DiSilvio, Luo, Ozerov — *Traders in a Strange Land* (2021)

This is mandatory prior art.

The paper builds an agent-based discrete-event Figgie simulation and evaluates:

- noise traders,
- fundamentalist agents,
- bottom-feeder/social agents,
- chartist agents,
- market latency,
- order books,
- strategy-level statistical comparison.

Important result: their **fundamentalist** strategy is on average the strongest strategy among the tested combinations. Their **bottom-feeder** estimates other agents' valuations from recent orders and can limit the fundamentalist's advantage. Their tested chartist strategies become unstable in the small Figgie market.

Paper:
https://arxiv.org/abs/2110.00879

### `0xDub/figgie-auto`

Rust sandbox implementing strategy archetypes:

- `TiltInventory`
- `Spread`
- `Seller`
- `Noisy`
- `PickOff`
- `TheHoarder`
- `PrayingMantis`

Repository:
https://github.com/0xDub/figgie-auto

### `CodeClash-ai/Figgie`

Python turn-based engine exposing a simple bot interface. Useful reference implementation, but its turn-based protocol is not identical to official simultaneous Figgie.

Repository:
https://github.com/CodeClash-ai/Figgie

### `figgiebot`

Python/Selenium integration with the official Figgie client. Useful for understanding events and actual game semantics, but unsuitable as the benchmark core due to browser nondeterminism and external-service dependence.

Repository:
https://github.com/CodingYuno/figgiebot

### `cardquant`

Contains Figgie probability utilities. Useful only as reference for validation/testing of probability calculations.

Repository:
https://github.com/evansemet/cardquant

### Novelty target

The contribution of FiggieBench should be:

> **A reproducible benchmark of general-purpose LLM agents in a partially observable market environment, evaluated against established algorithmic Figgie strategies with paired seeds, belief calibration metrics, execution metrics, token/cost accounting, and heterogeneous opponent populations.**

The novelty is **not** "AI playing Figgie".

The novelty should be the evaluation methodology.

---

## 3. Technology requirements

### Language

Use **Python 3.12+**.

Reason:

- strongest LLM/evaluation ecosystem,
- NumPy/SciPy/Polars/Pandas,
- native statistics tooling,
- asyncio support,
- Pydantic,
- easy integration with OpenAI/Anthropic/Gemini/OpenRouter/local inference,
- research-community familiarity,
- lower friction for notebooks and publication artifacts.

Do not use Java for the core benchmark.

A Rust engine may be added later only if profiling demonstrates that Python simulation throughput is an actual bottleneck.

### Recommended toolchain

Required or strongly preferred:

- `uv` — dependency/environment management
- `pydantic >= 2`
- `numpy`
- `scipy`
- `polars` or `pandas`
- `pyarrow`
- `httpx`
- `tenacity`
- `orjson`
- `typer`
- `rich`
- `pytest`
- `pytest-asyncio`
- `hypothesis`
- `ruff`
- `mypy` or `pyright`
- `pre-commit`

Optional:

- `litellm` for provider normalization
- provider-native SDKs for features LiteLLM cannot expose cleanly
- `duckdb`
- `plotly` for interactive result exploration
- `matplotlib` for publication/static plots
- `mlflow` / `wandb` only if experiment tracking becomes large enough to justify them

### Local model support

Must support at least one OpenAI-compatible local endpoint so models served through:

- vLLM,
- llama.cpp server,
- LM Studio,
- Ollama-compatible gateway,

can participate without benchmark-specific integration.

---

## 4. Repository quality requirements

The repository must look like research/production infrastructure rather than a weekend script.

Suggested layout:

```text
figgie-bench/
├── pyproject.toml
├── uv.lock
├── README.md
├── LICENSE
├── CITATION.cff
├── CHANGELOG.md
├── Makefile
├── configs/
│   ├── benchmark/
│   ├── agents/
│   └── models/
├── docs/
│   ├── methodology.md
│   ├── game-rules.md
│   ├── strategies.md
│   ├── reproducibility.md
│   └── limitations.md
├── src/figgiebench/
│   ├── engine/
│   ├── market/
│   ├── agents/
│   │   ├── algorithmic/
│   │   └── llm/
│   ├── inference/
│   ├── runner/
│   ├── evaluation/
│   ├── telemetry/
│   └── cli/
├── tests/
│   ├── unit/
│   ├── property/
│   ├── integration/
│   └── golden/
├── notebooks/
│   └── exploratory/
├── scripts/
└── results/
```

Rules:

- no business logic in notebooks,
- no provider-specific code in the engine,
- no benchmark result that cannot be reproduced from config + seed + git commit,
- no hidden mutable global state,
- no `random.random()` without an injected RNG,
- no secrets committed,
- no benchmark prompt silently changed between model runs.

---

## 5. Canonical game model

### 5.1 Players

MVP benchmark:

- exactly **4 players**.

Five-player support is desirable but should not block v1.

Each player begins with:

```text
$350
```

Each contributes:

```text
$50
```

to a fixed:

```text
$200 pot
```

Each receives:

```text
10 cards
```

### 5.2 Deck

Exactly 40 cards.

Suit counts are a permutation of:

```text
[12, 10, 10, 8]
```

There are exactly 12 legal deck configurations.

No ranks exist; only suit identity matters.

### 5.3 Common suit

The suit containing 12 cards.

### 5.4 Goal suit

The goal suit:

- has the same color as the 12-card common suit,
- is the *other* suit of that color,
- therefore has either 8 or 10 cards.

Examples:

```text
Spades = 12  => Clubs is goal.
Clubs  = 12  => Spades is goal.
Hearts = 12  => Diamonds is goal.
Diamonds = 12 => Hearts is goal.
```

### 5.5 Settlement

For every goal-suit card held:

```text
+$10
```

The remaining pot goes to the player with the largest number of goal-suit cards.

Therefore:

- goal size 8 => per-card payout consumes $80; majority bonus pool = $120.
- goal size 10 => per-card payout consumes $100; majority bonus pool = $100.

Majority threshold:

```text
8-card goal  => 5 cards guarantees strict majority.
10-card goal => 6 cards guarantees strict majority.
```

Tie handling must exactly match documented Figgie rules.

### 5.6 Conservation

The simulation is a closed economy.

For every completed game:

```text
sum(final_player_wealth) == sum(initial_player_wealth)
```

subject only to exact tie/settlement arithmetic.

This must be a property-based invariant.

---

## 6. Market semantics

This is a critical design decision.

The official game is **not turn-based**. Participants may bid, offer, buy, or sell concurrently.

The benchmark should eventually support two modes.

### Mode A — deterministic event-driven market

Required for v1.

Use a logical simulation clock and deterministic event queue.

Actions:

```python
Bid(suit, price)
Offer(suit, price)
Buy(suit)
Sell(suit)
Cancel(suit | all)
NoOp()
```

All actions produce typed market events.

Orders are one-card orders.

On a completed transaction:

> all outstanding quotes in all suits are canceled.

This behavior is part of official Figgie semantics and must be tested.

### Mode B — real-time/asynchronous market

Post-v1 extension.

Use model latency as simulated market latency.

This enables research on:

- fast weak model vs slow smart model,
- adverse selection,
- stale quotes,
- latency arbitrage,
- inference-time economics.

Do **not** mix Mode A and Mode B results on one leaderboard.

---

## 7. Order book

Maintain one market per suit.

At minimum:

```text
best bid
best ask
bid owner
ask owner
quote timestamp
```

Recommended internally:

- full order/event history,
- current best quote,
- quote owner,
- cancellation events,
- trade tape.

Execution rules must be deterministic.

Reject:

- crossed invalid quotes,
- bids above available cash,
- offers without inventory,
- self-trades unless explicitly defined,
- negative prices,
- malformed actions,
- buying missing offers,
- selling missing bids.

Do not silently turn illegal LLM actions into valid actions without recording them.

Store:

```text
requested_action
normalized_action
execution_result
validation_error
```

The leaderboard should expose illegal-action rate.

---

## 8. Private information boundary

The engine must make information leakage structurally difficult.

Never pass the internal game state directly to an agent.

Use separate models:

```python
@dataclass(frozen=True)
class InternalGameState:
    deck_configuration: ...
    all_hands: ...
    true_goal_suit: ...
    accounts: ...
    event_queue: ...
```

and:

```python
@dataclass(frozen=True)
class Observation:
    player_id: ...
    own_hand: ...
    own_cash: ...
    public_order_book: ...
    public_trade_history: ...
    public_quote_events: ...
    time_remaining: ...
```

The following must **never** be visible to a normal agent:

- opponent inventories,
- exact deck configuration,
- goal suit,
- cards remaining outside its hand,
- another agent's private beliefs,
- another LLM's hidden reasoning.

Add explicit leakage tests.

---

## 9. Determinism and paired evaluation

Every game has a reproducible seed.

The seed determines:

- deck configuration,
- shuffle,
- seat assignment,
- stochastic baseline actions,
- stochastic event timing where applicable.

Store:

```text
benchmark_version
git_sha
config_hash
seed
model identifier
provider
prompt version
temperature
sampling parameters
```

### Paired seat rotation

Raw random games are insufficient.

For each underlying deal, rotate agent identities across hands.

Example:

```text
deal seed 1042

Game A:
Sol      <- hand 0
Claude   <- hand 1
Gemini   <- hand 2
Baseline <- hand 3

Game B:
Claude   <- hand 0
Gemini   <- hand 1
Baseline <- hand 2
Sol      <- hand 3

Game C:
Gemini   <- hand 0
Baseline <- hand 1
Sol      <- hand 2
Claude   <- hand 3

Game D:
Baseline <- hand 0
Sol      <- hand 1
Claude   <- hand 2
Gemini   <- hand 3
```

This is mandatory for serious results.

---

## 10. Agent interface

All agents implement the same interface.

```python
class Agent(Protocol):
    async def reset(self, context: GameContext) -> None: ...

    async def act(self, observation: Observation) -> Decision: ...

    async def observe(self, event: PublicEvent) -> None: ...
```

Optional:

```python
async def belief(self) -> BeliefState: ...
```

The engine must not know whether an agent is:

- deterministic,
- Bayesian,
- heuristic,
- remote LLM,
- local LLM,
- learned policy.

---

## 11. Mandatory algorithmic baselines

Do not publish an LLM benchmark against only random bots.

At minimum implement these agents.

### 11.1 Random / Noise

Purpose:

- sanity check,
- lower bound,
- market-liquidity source.

Variants:

- uniformly random valid action,
- price-noise trader around observed market prices.

### 11.2 Passive Seller

Strategy:

- monetize inventory,
- prefer selling at positive prices,
- avoid accumulating cards,
- attempt to recover ante through sales.

Purpose:

- tests whether models irrationally overpay,
- provides exploitable liquidity.

### 11.3 Spread Market Maker

Strategy:

- quote both sides,
- maintain a configurable spread,
- inventory-skew quotes,
- cancel/update stale quotes.

Purpose:

- baseline for pure spread capture,
- goal-suit inference not required.

### 11.4 Pick-Off / Opportunistic Trader

Strategy:

- consume obviously cheap asks,
- hit obviously rich bids,
- estimate resale/reference value from recent market.

Purpose:

- punish stale or incoherent quotes.

### 11.5 TiltInventory heuristic

Inspired by `figgie-auto`.

Starting-hand heuristic:

1. identify the largest suit in own hand,
2. treat it as candidate common suit,
3. infer same-color counterpart as likely goal,
4. accumulate candidate goal,
5. liquidate unrelated inventory.

This is intentionally naive and useful as a simple structural baseline.

### 11.6 Fundamentalist Bayesian agent — REQUIRED

This is the most important baseline.

Maintain posterior probability over all 12 possible deck configurations.

Initial prior:

```text
P(deck_i) = 1/12
```

Update using own hand and subsequently observed distinct cards/trades.

Use hypergeometric/combinatorial likelihood:

```text
P(deck | observed cards)
    ∝ P(observed cards | deck) P(deck)
```

From posterior compute:

```text
P(suit is goal | information)
```

Then calculate card value from:

1. per-card $10 terminal payout,
2. marginal effect on majority bonus,
3. current inventory,
4. probability distribution over deck states.

Crucially:

```text
buy value != sell value
```

because the marginal value of acquiring another card differs from the opportunity cost of selling a currently-held card.

The 2021 Figgie paper explicitly models separate buy and sell expected values for this reason.

The implementation should be validated against:

- brute-force enumeration on small states,
- Monte Carlo estimation,
- known edge cases.

### 11.7 Bottom-Feeder / Social-Value Agent — REQUIRED

Based on the 2021 paper.

Estimate counterparties' valuations from their recent orders.

For each opponent/suit:

- track recent bids,
- track recent offers,
- infer a latent reservation/reference value,
- aggregate values across selected "prey" agents.

Configurable window:

```text
k = 4
```

as a literature baseline, plus parameter sweeps.

Purpose:

- tests information extraction from public behavior,
- creates an order-flow-based baseline analogous to what an LLM might implicitly attempt.

### 11.8 Hoarder

Accumulate enough cards to guarantee majority where feasible.

This strategy is intentionally risk-heavy.

Purpose:

- expose majority-option dynamics,
- reveal whether opponents correctly reprice scarce inventory,
- stress-test inventory valuation.

### 11.9 Chartist — negative/control baseline

At least one price-trend strategy should exist because prior work found feedback-loop instability.

Purpose is not to make it strong.

Purpose:

- reproduce prior qualitative finding,
- demonstrate benchmark sensitivity to endogenous price feedback,
- serve as an example of a strategy that works poorly in a tiny reflexive market.

---

## 12. Better fundamental valuation

The benchmark should expose a reusable valuation module.

For every suit `s`, compute at minimum:

```text
P_goal(s)
EV_terminal_card(s)
EV_buy_next_card(s)
EV_sell_current_card(s)
P_majority(s | inventory)
marginal_majority_EV(s)
```

Conceptually:

```text
EV(card) =
    P(goal suit) *
    (
        $10
        + marginal expected majority bonus
    )
```

But do not assume independence or fixed majority value.

Majority value changes nonlinearly with inventory.

For example:

- the first goal card has mostly $10 expected terminal value,
- the card taking inventory from 4 -> 5 in an 8-card goal configuration can be much more valuable,
- once strict majority is mathematically secured, extra majority optionality collapses,
- selling a pivotal card can destroy a majority and therefore be vastly more expensive than its $10 face payout.

This nonlinear inventory-dependent valuation is essential.

---

## 13. Belief model

Every belief-capable agent should expose:

```python
class BeliefState(BaseModel):
    p_goal_spades: float
    p_goal_clubs: float
    p_goal_hearts: float
    p_goal_diamonds: float
```

Invariant:

```text
sum(probabilities) == 1
```

Optional full posterior:

```text
P(deck_configuration_0 ... deck_configuration_11)
```

For LLM agents, request belief estimates periodically, not necessarily on every market event, to reduce cost.

Suggested checkpoints:

```text
t = 0%
t = 25%
t = 50%
t = 75%
t = 95%
```

or after fixed numbers of market events/trades.

---

## 14. LLM agent protocol

LLMs must not emit free-form market commands.

Use structured output.

Example:

```json
{
  "action": "bid",
  "suit": "hearts",
  "price": 14
}
```

For benchmark variants collecting beliefs:

```json
{
  "action": {
    "type": "bid",
    "suit": "hearts",
    "price": 14
  },
  "belief": {
    "spades": 0.04,
    "clubs": 0.11,
    "hearts": 0.76,
    "diamonds": 0.09
  }
}
```

Use provider-native JSON/schema output where available.

Parser fallback must be deterministic.

Never manually repair responses differently for different models.

---

## 15. LLM observation design

Default observation should include only information available to a human player:

- own hand,
- own cash,
- current market quotes,
- recent public trades,
- public bids/offers/cancellations,
- elapsed/remaining simulated time,
- own previous actions.

Do not inject computed strategy advice into the base benchmark.

The benchmark should have separate tracks.

### Track A — Rules only

Model receives:

- Figgie rules,
- market state,
- no strategic hints.

This measures whether the model can discover strategy from general reasoning.

### Track B — Strategy-aware

Model receives:

- rules,
- basic official strategy advice.

This measures execution given domain knowledge.

### Track C — Tool-assisted

Model can call deterministic tools:

```text
calculate_deck_posterior
calculate_card_EV
query_trade_history
calculate_inventory_exposure
```

This evaluates agent orchestration rather than raw arithmetic.

### Track D — Memory

Model maintains compact private state across events.

### Track E — No reasoning / low budget

Minimal token budget.

### Track F — High reasoning budget

Higher test-time compute.

Do not combine tracks on the same primary leaderboard.

---

## 16. LLM state compression

Do not resend the complete event history on every decision.

Maintain structured external state.

Possible model input:

```json
{
  "phase": "midgame",
  "cash": 287,
  "hand": {
    "spades": 1,
    "clubs": 4,
    "hearts": 3,
    "diamonds": 2
  },
  "market": {
    "spades": {"bid": 3, "ask": 6},
    "clubs": {"bid": 11, "ask": 15},
    "hearts": {"bid": 8, "ask": 10},
    "diamonds": {"bid": 2, "ask": 5}
  },
  "recent_events": [...],
  "own_summary": {...}
}
```

Reason:

- lowers API cost,
- reduces context pollution,
- makes token usage comparable,
- avoids models receiving different effective context lengths after varying market activity.

Keep raw event logs externally for analysis.

---

## 17. Prompt versioning

Prompts are part of the benchmark.

Every run records:

```text
system_prompt_sha256
observation_schema_version
response_schema_version
strategy_track
```

Prompt files must live in Git.

No model-specific prompt engineering in the primary leaderboard unless explicitly reported as a separate track.

A fair primary comparison should use the same semantic instructions.

Provider syntax differences are permitted only where required for structured-output APIs.

---

## 18. Model configuration

For every model record:

```text
provider
model exact identifier/version
date tested
temperature
top_p
max_output_tokens
reasoning_effort
context mode
cache enabled/disabled
tool availability
API region if relevant
```

Do not publish names such as merely:

```text
GPT
Claude
Gemini
Qwen
```

Use exact model IDs.

---

## 19. Timeout and failure policy

LLM APIs fail.

Define benchmark-wide behavior before running.

Record separately:

- timeout,
- rate limit,
- provider error,
- malformed JSON,
- invalid action,
- unavailable model,
- truncated response.

Do not rerun only losing decisions.

A retry policy must be deterministic, e.g.:

```text
2 transport retries
exponential backoff
same observation
same sampling parameters
```

Semantic retries after a valid but bad decision are forbidden.

If the model repeatedly fails, convert to `NoOp` and record the failure.

---

## 20. Main evaluation metrics

### 20.1 Wealth / P&L

Primary metric:

```text
net_profit = final_wealth - starting_wealth
```

Report:

- mean profit/game,
- median profit/game,
- standard deviation,
- quantiles,
- paired bootstrap confidence interval.

Because Figgie is zero-sum, raw average across homogeneous agents is insufficient.

### 20.2 Seat-adjusted paired P&L

Primary leaderboard statistic should exploit paired/rotated deals.

Compute model performance relative to opponents on identical underlying deals.

### 20.3 Win/rank statistics

Secondary only:

- first-place rate,
- mean rank,
- pairwise finish probability.

Do not use win rate alone.

### 20.4 Profit decomposition

Where possible:

```text
trading_cash_PnL
goal_card_payout
majority_bonus
terminal_inventory_value
```

This helps distinguish:

- market maker,
- directional trader,
- lucky majority winner.

---

## 21. Belief-quality metrics

If agents expose probabilities, measure them properly.

### Brier score

For goal-suit prediction.

### Log loss

Stronger penalty for confident incorrect beliefs.

### Calibration error

Bin predictions and compare confidence to empirical truth.

### Goal identification accuracy

At each checkpoint.

### Time-to-confidence

Example:

```text
first event where P(true goal) >= 0.75
```

### Belief regret

Compare posterior to a mathematically correct posterior given the same information set where definable.

This is one of the strongest parts of the benchmark because it separates:

> model made money

from:

> model correctly understood the latent market state.

---

## 22. Pricing-quality metrics

For every quote or market-taking decision, estimate:

```text
agent implied fair value
reference Bayesian fair value
execution price
```

Measure:

### Quote error

```text
abs(agent_mid - reference_EV)
```

### Adverse selection

Subsequent/terminal value minus execution price.

### Spread capture

For matched buy/sell inventory cycles.

### Overpayment

Amount paid above estimated terminal/marginal EV.

### Underpricing

Amount sold below estimated opportunity cost.

### Stale quote loss

Loss caused by leaving quotes active after the information state changed.

---

## 23. Inventory metrics

Track:

```text
inventory by suit over time
inventory concentration
goal-suit inventory
non-goal inventory
cash utilization
```

Derived metrics:

- inventory turnover,
- maximum exposure,
- end-of-game dead inventory,
- majority acquisition efficiency,
- dollars spent per terminal-value dollar,
- liquidation quality.

---

## 24. Market-quality metrics

Because the benchmark is also a market simulation, measure properties of the market itself.

Per suit:

```text
bid-ask spread
trade volume
quote volume
trade frequency
price volatility
time-to-price-discovery
```

Across games:

- liquidity,
- depth proxy,
- price efficiency,
- convergence toward fundamental value,
- frequency of runaway feedback loops,
- effect of agent composition.

Interesting research question:

> Does adding stronger LLM agents make the market more informationally efficient?

---

## 25. Economic efficiency of inference

Every LLM call records:

```text
input_tokens
cached_input_tokens
output_tokens
reasoning_tokens if exposed
latency_ms
provider_cost_usd
```

Aggregate:

```text
tokens / action
tokens / game
USD / game
USD / +$1 simulated PnL
latency / action
```

Core graph:

```text
performance vs inference cost
```

This is more useful than ranking models only by P&L.

Calculate a Pareto frontier:

```text
x = real API cost
y = paired P&L / game
```

---

## 26. Latency experiment

Post-MVP but high-value.

Figgie rewards quick "good enough" decisions in its real open-outcry format.

Simulate:

```text
model response latency -> market event latency
```

Compare:

```text
fast cheap model
slow frontier reasoning model
deterministic microsecond bot
```

Measure whether higher reasoning quality offsets:

- stale information,
- missed fills,
- adverse selection,
- lower quote update frequency.

This can become a distinctive contribution because many LLM benchmarks effectively assume inference latency is free.

---

## 27. Opponent populations

Do not evaluate models against one fixed opponent.

Use several populations.

### Population 1 — naive

```text
Noise
Seller
TiltInventory
LLM
```

Tests exploitative ability.

### Population 2 — liquidity

```text
Spread
Spread
PickOff
LLM
```

Tests trading against a more coherent market.

### Population 3 — fundamental

```text
Fundamentalist
Fundamentalist
BottomFeeder
LLM
```

Tests against strong algorithmic opponents.

### Population 4 — mixed frontier

```text
LLM A
LLM B
LLM C
Fundamentalist
```

### Population 5 — homogeneous

```text
AAAA
BBBB
CCCC
```

Useful for market dynamics, but not enough for model ranking.

### Population 6 — predator/prey

Construct opponent distributions designed to exploit a model's known behavior.

Useful for robustness.

---

## 28. Non-transitivity

Assume from the beginning that:

```text
A > B
B > C
C > A
```

is possible.

Therefore store complete pairwise/population results.

Do not reduce everything to one Elo number.

Possible reporting:

- pairwise payoff matrix,
- Nash averaging,
- AlphaRank,
- bootstrap ranking probabilities,
- population-weighted score.

A single leaderboard can be presented for convenience, but raw payoff matrices must be published.

---

## 29. Minimum statistically meaningful benchmark

### Development run

Purpose: debug only.

```text
10–20 paired deals
```

Never publish as a model-performance claim.

### Pilot benchmark

```text
50 paired deals per key matchup
```

Use to estimate variance and cost.

### Minimum publishable benchmark

Target:

```text
>= 200 paired underlying deals per major comparison
```

with seat rotation.

Final number should be determined from measured variance and confidence-interval width, not chosen aesthetically.

### Sequential stopping

Allowed if preregistered.

Example:

continue sampling until:

```text
95% CI half-width < predefined PnL threshold
```

with maximum budget.

Do not stop because the desired model is currently winning.

---

## 30. Statistical methodology

Mandatory:

### Paired bootstrap

Resample at the **deal/seed block** level, not individual actions.

### Confidence intervals

Report 95% CI for main differences.

### Effect sizes

Report dollar/chip difference per game, not just p-values.

### Multiple comparisons

If comparing many models:

- Holm correction,
- or clearly label exploratory pairwise tests.

### Distribution plots

Show:

- ECDF,
- violin/box distributions,
- paired difference distribution.

### Zero-sum dependency

Do not treat player outcomes from the same game as independent observations.

The 2021 Figgie paper explicitly developed bootstrap comparison methods because of the zero-sum setting; FiggieBench should respect the same statistical issue.

---

## 31. Benchmark contamination

Models may already know Figgie.

Therefore benchmark tracks should distinguish:

### Rules-provided

Normal benchmark.

### Strategy-provided

Explicitly gives known basic strategies.

### Discovery track

Rename suits/assets and describe only mechanics.

Example:

```text
assets: A/B/C/D
families: {A,B}, {C,D}
distribution: 12/10/10/8
```

Avoid the words:

```text
Figgie
Jane Street
goal suit
common suit
```

where possible.

This does not guarantee decontamination but makes memorized strategy retrieval less useful.

### Structural variants

Optional stronger test:

- permuted labels,
- changed pot scale,
- changed starting cash,
- analogous hidden-state markets with different cardinalities.

Do not call a model generally intelligent merely because it memorized a Figgie blog post.

---

## 32. Strategic behaviors to analyze

The benchmark should explicitly annotate or infer these behaviors.

### 32.1 Common-suit inference

A high count of one suit in the starting hand increases probability that it is the 12-card common suit.

But the inference must be probabilistic.

Do not hardcode:

```text
largest hand suit == common suit
```

as truth.

### 32.2 Goal-suit inference

Once a candidate common suit is inferred:

```text
goal = same-color counterpart
```

Again, represent uncertainty.

### 32.3 Market-information inference

Orders reveal private information.

Examples:

- aggressive repeated buying may signal belief or inventory need,
- persistent high bids may indicate high reservation value,
- aggressive selling may reveal low goal probability or cash need,
- absence of trading is also information.

But beware reflexivity:

> order flow is generated by strategic agents, not by an oracle.

### 32.4 Signaling and bluffing

An agent may place quotes partly to affect others' beliefs.

Benchmark optional metrics:

- misleading quote frequency,
- profitable bluff outcome,
- cost of signaling,
- opponent belief response.

Do not implement explicit deception in the primary agent unless model instructions permit strategic signaling. Keep it as an experimental track.

### 32.5 Market making

An agent can profit without identifying the goal suit by buying below and selling above a reference price.

Important behaviors:

- spread selection,
- inventory skew,
- quote refresh,
- avoiding toxic flow,
- deciding when not to quote.

### 32.6 Information-sensitive market making

Strong strategy:

```text
market making + Bayesian valuation
```

rather than either alone.

Quotes should move as:

- posterior changes,
- inventory changes,
- majority optionality changes,
- counterparties reveal information.

### 32.7 Majority optionality

The majority bonus creates convex/nonlinear card value.

A card near majority threshold can be worth far more than $10.

Models should be tested for recognizing this.

### 32.8 Blocking / scarcity

Holding cards changes what opponents can obtain.

A card can have strategic value because selling it enables another player's majority.

Therefore:

```text
private value != isolated terminal payout
```

### 32.9 Defensive selling

Selling an apparently non-goal suit can:

- generate cash,
- reduce dead inventory,
- reveal information,
- accidentally help another trader's inference.

### 32.10 Endgame liquidation

As settlement approaches:

- dead inventory should be liquidated when possible,
- probability thresholds change,
- majority fights become more important,
- stale speculative positions should be unwound.

### 32.11 Pick-off

Attack quotes that are clearly inconsistent with updated information.

Useful specifically against slow LLMs.

### 32.12 Information cascade / reflexivity

If agents infer value from each other's prices, false beliefs can reinforce themselves.

This is particularly important because the prior Figgie paper observed unstable chartist feedback loops.

### 32.13 Adversarial exploitation

Detect repeated LLM mistakes such as:

- paying > plausible maximum marginal EV,
- refusing profitable spreads,
- anchoring to first inferred goal suit,
- not revising beliefs,
- holding dead inventory,
- chasing majority too late,
- revealing private information with extreme quotes,
- repeated invalid actions.

---

## 33. LLM-specific failure taxonomy

Classify failures separately from P&L.

### Arithmetic failure

Incorrect cash/inventory/value calculation.

### State-tracking failure

Forgets:

- own inventory,
- latest trade,
- quote cancellation,
- remaining cash.

### Rule failure

Attempts illegal trade.

### Bayesian failure

Fails to update probability after new evidence.

### Anchoring

Maintains early goal guess despite contradictory evidence.

### Narrative overfitting

Invents opponent intent unsupported by observable behavior.

### Reflexivity failure

Treats market prices as independent ground truth despite knowing opponents derive beliefs from the same prices.

### Majority-value failure

Prices every likely goal card around $10 and ignores majority convexity.

### Opportunity-cost failure

Treats buy EV and sell EV as symmetric.

### Latency failure

Makes decisions based on stale state.

### Token inefficiency

Uses very high reasoning budget without measurable economic gain.

These categories should appear in qualitative analysis.

---

## 34. Tool-use experiment

Tool-enabled LLM should have narrowly scoped deterministic functions.

Example:

```python
@tool
def deck_posterior(hand, observed_cards) -> DeckPosterior: ...


@tool
def marginal_card_values(posterior, inventory) -> CardValues: ...


@tool
def recent_order_flow(suit, window) -> list[MarketEvent]: ...
```

The LLM remains responsible for strategy.

This allows a useful comparison:

```text
raw LLM
vs
LLM + calculator
vs
fundamentalist algorithm
```

Question:

> Is the remaining gap mostly arithmetic/state tracking, or actual strategic reasoning?

---

## 35. Memory experiment

Compare:

### Stateless

Current observation only.

### Structured state

Harness supplies summarized private memory.

### Self-managed memory

LLM can write a bounded private notebook.

### Full transcript

Control condition; likely expensive/noisy.

Measure:

- P&L,
- calibration,
- token cost,
- consistency.

---

## 36. Reasoning-budget experiment

For the same model evaluate multiple inference budgets.

Example:

```text
minimal
low
medium
high
```

or provider-native reasoning settings.

Main graph:

```text
incremental P&L
vs
incremental inference cost
```

Report diminishing returns.

Do not compare models at wildly different reasoning budgets without documenting it.

---

## 37. Model lineup for v1

Do not benchmark 20 models.

Minimum useful set:

1. one frontier OpenAI model,
2. one frontier Anthropic model,
3. one strong Google model,
4. one cheap/fast API model,
5. one local open-weight model,
6. fundamentalist Bayesian baseline,
7. bottom-feeder baseline,
8. market-maker baseline.

If budget is constrained, drop API models before dropping algorithmic baselines.

The baseline is what makes the result meaningful.

---

## 38. API cost controls

Before each run calculate projected cost.

CLI example:

```bash
figgiebench estimate configs/benchmark/frontier.yaml
```

Output:

```text
expected calls
expected input tokens
expected output tokens
estimated provider spend
worst-case spend
```

Benchmark runner must support:

```text
--max-cost-usd
--max-calls
--max-games
```

Hard-stop when budget is exceeded.

Cache only calls that are semantically identical.

Do not reuse stochastic model outputs across distinct benchmark games unless explicitly running deterministic replay.

---

## 39. Event log schema

All important events should use append-only structured logs.

Suggested format:

```json
{
  "benchmark_version": "0.1.0",
  "game_id": "...",
  "seed": 1042,
  "sim_time_ms": 18331,
  "event_index": 82,
  "event_type": "trade",
  "actor": "agent_1",
  "suit": "hearts",
  "price": 14,
  "buyer": "agent_1",
  "seller": "agent_3"
}
```

LLM decision event:

```json
{
  "event_type": "agent_decision",
  "agent": "sol",
  "model": "...",
  "observation_hash": "...",
  "action": {...},
  "belief": {...},
  "latency_ms": 812,
  "input_tokens": 603,
  "output_tokens": 84,
  "cost_usd": 0.00142
}
```

Prefer JSONL/Parquet.

---

## 40. Replays

Every game must be replayable without calling an LLM again.

Persist:

- initial seed/deal,
- actions,
- timings,
- market events,
- settlement.

Command:

```bash
figgiebench replay results/run-001/game-0042.jsonl
```

Replay must reproduce final balances exactly.

This is both useful engineering and strong portfolio signal.

---

## 41. Tests

### Unit tests

Cover:

- all 12 deck types,
- goal suit mapping,
- settlement,
- ties,
- order validation,
- quote priority,
- cancellation after trade,
- cash transfer,
- inventory transfer.

### Property-based tests

Use Hypothesis.

Properties:

```text
total card count == 40
no negative inventory
no card creation/destruction
cash conservation
total wealth conservation
goal probabilities sum to 1
same seed => same initial game
legal replay => same final state
```

### Golden tests

Store known scenarios.

Example:

- specific hand,
- known posterior,
- expected goal probabilities,
- expected marginal values.

### Differential tests

Where practical, compare probability calculations against:

- brute-force enumeration,
- Monte Carlo approximation,
- independent/reference implementation.

---

## 42. CI/CD

GitHub Actions required.

Pipeline:

```text
ruff
type-check
unit tests
property tests
integration tests
small deterministic tournament
```

Do not call paid LLM APIs in normal pull-request CI.

Optional scheduled smoke test can call cheap models if secrets exist.

Release artifacts should include benchmark schema/version.

---

## 43. Configuration

Experiments should be declarative.

Example:

```yaml
benchmark:
  name: frontier-v1
  seed_start: 10000
  deals: 200
  seat_rotation: true

market:
  mode: deterministic
  duration_events: 120

agents:
  - id: sol
    type: llm
    model: ...
    track: rules-only

  - id: fundamentalist
    type: fundamentalist

  - id: bottom_feeder
    type: bottom_feeder

  - id: spread
    type: market_maker

evaluation:
  bootstrap_samples: 10000
  confidence_level: 0.95
```

Hash config and store hash with outputs.

---

## 44. CLI

Required commands:

```bash
figgiebench run CONFIG
figgiebench estimate CONFIG
figgiebench validate CONFIG
figgiebench replay GAME_LOG
figgiebench analyze RUN_DIR
figgiebench leaderboard RUN_DIR
```

Useful:

```bash
figgiebench inspect-game GAME_ID
figgiebench compare MODEL_A MODEL_B
```

---

## 45. Result artifact

Every benchmark run should generate:

```text
manifest.json
games.parquet
decisions.parquet
events.parquet
summary.json
leaderboard.csv
report.md
```

Optional:

```text
plots/
```

`manifest.json` must contain enough information to recreate the experiment.

---

## 46. Leaderboard

Primary table:

| Model/Agent | Paired P&L | 95% CI | Goal Brier ↓ | Illegal % ↓ | $/game ↓ | latency ↓ |
|---|---:|---:|---:|---:|---:|---:|

Additional views:

### Economic

```text
PnL
```

### Inference

```text
belief calibration
```

### Efficiency

```text
PnL per API dollar
```

### Robustness

```text
worst opponent-population result
```

Never hide baseline performance.

---

## 47. Visualizations

Required for public results.

1. **P&L distribution**
2. **paired P&L difference**
3. **P(goal suit) over time**
4. **market prices over time**
5. **inventory trajectories**
6. **P&L vs model cost**
7. **P&L vs latency**
8. **pairwise payoff heatmap**
9. **goal-belief calibration plot**
10. **strategy performance by opponent composition**

A single screenshot of terminal output is not enough.

---

## 48. Benchmark integrity

### Frozen benchmark version

Published results must identify:

```text
FiggieBench vX.Y
```

Changing:

- rules,
- prompts,
- market timing,
- baseline behavior,
- observation schema,

requires a benchmark-version bump.

### Blind test seeds

For serious external submissions, keep a private seed set.

Public development seeds may otherwise encourage tuning to benchmark trajectories.

### Agent isolation

Agents cannot:

- access environment internals,
- inspect other process memory,
- read hidden result files,
- use external web search in primary track,
- call a Figgie solver unless tool-assisted track explicitly allows it.

---

## 49. Security / sandboxing

Third-party agent submissions should eventually run in isolated processes/containers.

Apply:

- CPU limit,
- memory limit,
- wall-clock limit,
- no filesystem access beyond scratch area,
- disabled network except explicitly permitted provider gateway,
- output-size limit.

This is not mandatory for the first private prototype, but architecture should not prevent it.

---

## 50. Benchmark versions

### v0.1 — engine

Deliver:

- correct 4-player game,
- deterministic event system,
- settlement,
- replay,
- Random/Seller/Spread agents,
- tests.

### v0.2 — quantitative baselines

Deliver:

- exact deck posterior,
- fundamentalist,
- bottom-feeder,
- PickOff,
- strategy analysis,
- bootstrap evaluation.

### v0.3 — LLM harness

Deliver:

- provider abstraction,
- structured responses,
- token/cost telemetry,
- retries/failure handling,
- local OpenAI-compatible model support.

### v0.4 — benchmark methodology

Deliver:

- paired seat rotations,
- multiple opponent populations,
- belief checkpoints,
- calibration metrics,
- reproducible reports.

### v1.0 — public benchmark

Deliver:

- preregistered model lineup,
- sufficient N,
- confidence intervals,
- complete configs,
- full results,
- methodology article,
- public leaderboard snapshot.

---

## 51. MVP scope — what to actually build first

Do not implement everything above immediately.

The first credible version should contain:

### Engine

- 4 players,
- all 12 deck configurations,
- event-driven deterministic market,
- bid/offer/buy/sell/cancel/pass,
- settlement,
- seeded replay.

### Baselines

- Noise,
- Seller,
- Spread,
- TiltInventory,
- Bayesian Fundamentalist,
- BottomFeeder.

### LLM

- one common adapter interface,
- OpenAI-compatible API adapter,
- one additional provider adapter,
- local endpoint support.

### Eval

- paired seed rotation,
- P&L,
- 95% bootstrap CI,
- goal-suit Brier score,
- invalid action rate,
- tokens,
- cost,
- latency.

### Runs

Pilot:

```text
50 paired deals
```

Final initial publication:

```text
>= 200 paired deals per main comparison
```

after variance estimation.

Anything less is a demo, not a benchmark result.

---

## 52. Explicit non-goals for v1

Do not waste time on:

- React frontend,
- polished multiplayer UI,
- mobile client,
- authentication,
- database server,
- Kubernetes,
- microservices,
- Kafka,
- distributed simulation,
- RL training,
- fine-tuning,
- blockchain,
- live-money trading,
- Selenium automation against Jane Street's public game.

For CV value, methodological quality beats infrastructure cosplay.

---

## 53. CV/recruiter-facing quality bar

A public repo should make these capabilities obvious without reading every file:

### AI engineering

- multi-provider LLM integration,
- structured outputs,
- local model support,
- reasoning-budget experiments,
- token/cost observability,
- failure handling.

### Quant/research

- Bayesian posterior inference,
- expected-value modeling,
- market making,
- order-flow inference,
- zero-sum evaluation,
- bootstrapped uncertainty,
- calibration.

### Software engineering

- typed architecture,
- deterministic simulation,
- event sourcing,
- property-based testing,
- CI,
- reproducibility,
- configuration-driven experiments.

### Research judgment

- strong non-LLM baselines,
- prior-art comparison,
- contamination discussion,
- non-transitive evaluation,
- cost/performance Pareto analysis,
- limitations stated explicitly.

This matters more than the number of lines of code.

---

## 54. README opening target

The final README should be able to say something close to:

> **FiggieBench evaluates LLM agents in a partially observable zero-sum market based on Jane Street's Figgie. Models trade against Bayesian, order-flow, market-making, and heuristic agents under identical paired deals. The benchmark measures not only P&L but belief calibration, price discovery, inventory behavior, latency, token usage, and inference cost.**

Then immediately show:

```text
pip/uv install
one benchmark command
one leaderboard
one P&L-vs-cost plot
```

No long marketing preamble.

---

## 55. Research questions worth publishing

The initial article/report should center on 3–5 questions, not 30.

Best candidates:

### RQ1

**Can general-purpose frontier LLMs outperform an explicit Bayesian Figgie agent?**

### RQ2

**Does test-time reasoning compute buy measurable market performance?**

### RQ3

**Are LLM profits explained by correct latent-state inference, or by exploiting weak counterparties?**

### RQ4

**How much performance disappears when latency has economic consequences?**

### RQ5

**Do LLM rankings remain stable across opponent populations?**

These questions make the project substantially stronger than:

> I made GPT play a Jane Street game.

---

## 56. Expected hypotheses

Pre-register before final benchmark if publishing formally.

Plausible hypotheses:

```text
H1: Bayesian fundamentalist > raw cheap LLM on goal-state calibration.
H2: frontier LLM improves on cheap LLM in heterogeneous-agent exploitation.
H3: tool-assisted LLM closes most of the arithmetic/calibration gap.
H4: higher reasoning budgets show diminishing P&L returns per dollar.
H5: model rankings are not invariant across opponent populations.
H6: adding realistic latency reduces the relative advantage of slow reasoning models.
```

Publishing hypotheses before final runs limits result-chasing.

---

## 57. Important implementation edge cases

Must explicitly test:

- one player holds all/most cards of a suit,
- two players tie for majority,
- 8-card vs 10-card goal payout,
- model becomes cash-constrained,
- model attempts to offer card it does not own,
- stale quote after another trade,
- same agent owns best bid and best offer,
- equal-price quote priority,
- zero/negative price,
- model response after simulated deadline,
- provider timeout during market-moving event,
- belief probabilities do not sum to one,
- malformed suit name,
- model emits `$14` instead of integer `14`,
- duplicate/replayed provider response,
- deterministic agent receives identical seed twice,
- all agents refuse to trade,
- pathological feedback loop creates extreme prices,
- majority already guaranteed,
- majority no longer mathematically reachable.

---

## 58. Performance requirements

For algorithm-only simulation:

Target:

```text
>= 10,000 games/minute
```

is desirable but not a v1 blocker.

The meaningful optimization target for LLM runs is:

- minimizing unnecessary calls,
- batching where semantics permit,
- efficient state serialization,
- caching static prompt prefixes,
- bounded event summaries.

Profile before rewriting the engine in Rust.

---

## 59. Reproducibility checklist

A third party must be able to:

1. clone repo,
2. `uv sync`,
3. run unit tests,
4. reproduce an algorithm-only tournament,
5. supply API key,
6. run an LLM pilot,
7. obtain the same deterministic deals,
8. regenerate plots/tables from stored result data.

Research output must include:

```text
code commit
benchmark version
model versions
run date
configs
seeds
raw game data
analysis code
```

---

## 60. Licensing / naming

Do not imply endorsement by Jane Street.

README should state clearly:

> Figgie is a game created by Jane Street. FiggieBench is an independent open-source evaluation project and is not affiliated with or endorsed by Jane Street.

Before choosing a project name/logo, verify trademark/licensing constraints.

Do not copy Jane Street's UI/assets.

Implement game mechanics independently or comply with licenses of reused code.

---

## 61. Definition of Done — v1

v1 is done only if all are true:

- [ ] 4-player Figgie mechanics are validated against official rules.
- [ ] All 12 deck configurations are supported.
- [ ] Market state cannot leak hidden deck/opponent hand information.
- [ ] Every run is seeded and replayable.
- [ ] Wealth/card conservation invariants pass property tests.
- [ ] Quotes cancel correctly after trades.
- [ ] Bayesian posterior is independently validated.
- [ ] Fundamentalist baseline exists.
- [ ] Bottom-feeder/order-flow baseline exists.
- [ ] Market-maker baseline exists.
- [ ] At least 3 general-purpose LLM families can run.
- [ ] Local OpenAI-compatible model can run.
- [ ] Structured LLM action schema is enforced.
- [ ] Every LLM call logs tokens/cost/latency/errors.
- [ ] Paired seat-rotation benchmark exists.
- [ ] P&L confidence intervals exist.
- [ ] Goal-belief calibration is measured.
- [ ] Opponent-population payoff matrix exists.
- [ ] At least one algorithmic baseline beats random by a statistically meaningful margin.
- [ ] Full benchmark can be recreated from committed config + seeds.
- [ ] README includes architecture, methodology, quickstart and initial results.
- [ ] Limitations/prior-art section explicitly cites the 2021 Figgie simulation paper and existing public bots.

---

## 62. Sources / required reading

1. Jane Street / Figgie — official rules
   https://www.figgie.com/how-to-play.html

2. Jane Street / Figgie — official site
   https://www.figgie.com/

3. DiSilvio, Luo, Ozerov — *Traders in a Strange Land: Agent-based discrete-event market simulation of the Figgie card game*
   https://arxiv.org/abs/2110.00879

4. `0xDub/figgie-auto` — algorithmic Figgie sandbox and strategy archetypes
   https://github.com/0xDub/figgie-auto

5. `CodeClash-ai/Figgie` — simple Python engine/reference bot protocol
   https://github.com/CodeClash-ai/Figgie

6. `CodingYuno/figgiebot` — event-driven interface to public Figgie client
   https://github.com/CodingYuno/figgiebot

7. `evansemet/cardquant` — Figgie probability utilities
   https://github.com/evansemet/cardquant

8. Logan Seaburg — *Understanding Figgie* project notes
   https://www.loganseaburg.com/blog/figgie-1-background

---

## 63. One-line product decision

Build **a deterministic Python market simulator + Bayesian/order-flow baselines + multi-provider LLM harness + paired statistical evaluation**.

Do not build a Figgie website clone.

Do not benchmark only LLM-vs-LLM.

Do not ship a leaderboard without confidence intervals.

Do not call it an AI trading benchmark unless the market microstructure, information boundary, and algorithmic baselines are correct.

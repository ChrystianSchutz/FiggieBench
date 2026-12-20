# Figgie with live subscription players

## Protocol

GPT-6.2 Sol and Claude Opus 5.5 play one position per invocation with medium reasoning.
Each sees its own hand, the public market and the assisted track's computed hand posterior
and marginal values. The vendors control sampling and output length. The experiment requests
beliefs on every turn. Time advances by simulated decision slots, independently of CLI latency.
Codex receives the output schema. Claude receives the same schema in the prompt; both responses
pass through the same decision parser and market validator.

Every CLI decision starts a new process with a recent-event window of 12. The
solver carries signed transfers and public inventory evidence across the entire
round. These are comparisons of the deployed player systems, including this
difference in memory. CLI wall latencies include process start and waiting for
the shared provider concurrency slot. The standard CLI runner exposes the
opponent identifiers in public card counts and quotes, including `solver` and
`fundamentalist`. The CPU replacement study uses anonymous seat identifiers.

| Phase | First seed | Deals × rotations | Decisions per seat per game | Algorithmic seats | Scheduled CLI calls |
|---|---:|---:|---:|---|---:|
| Route check | 58112200 | 1 × 1 | 1 | Reference fundamentalist, spread | 2 |
| Pilot | 58112300 | 2 × 4 | 4 | Default inventory solver, reference fundamentalist | 64 |
| Longer games | 58112400 | 2 × 4 | 12 | Screen-selected policy, reference fundamentalist | 192 |

The longer-game design was recorded while the pilot was running, before opening its
profit results. Select the new policy with the highest equal-field screening mean from
the algorithmic study. Break exact ties by descending policy name. Select solely on
the offline screen. Run after the pilot completes all eight tables with at least 95%
usable calls per model and the subscription windows admit the next phase. Keep all
legal and rejected actions in the report. Stop on a provider transport failure; record
in-flight calls and completed games. Each phase uses a disjoint pair of seeds or a
single route seed. Each full rotation puts every player in every dealt seat once.

The two independent deals per matchup support a description of behavior. The design
changes the cards, trading horizon and candidate between phases. A difference across
phases cannot isolate the effect of extending the horizon.

## Pilot results

Both CLIs returned a usable, legal move on all 32 opportunities. All eight games
settled, with 33 trades. Replaying the stored moves reproduced final hands, cash
and wealth in all eight games and in the separate two-call route check.

| Player | Seed 58112300, chips/game | Seed 58112301, chips/game | Mean net chips/game | Posted quotes filled | Trades initiated |
|---|---:|---:|---:|---:|---:|
| Inventory solver | +15.25 | +4.00 | +9.625 | 12 | 10 |
| GPT-6.2 Sol | +10.25 | −1.50 | +4.375 | 10 | 8 |
| Reference fundamentalist | −6.25 | −2.75 | −4.500 | 2 | 5 |
| Claude Opus 5.5 | −19.25 | +0.25 | −9.500 | 9 | 10 |

The solver participated in 22 of the 33 trades. Its average cash flow from
trading was +3.375 chips. Goal cards returned 25 and the majority bonus returned
31.25 per game, against a 50-chip ante. The reference made more from trading
cash flow (+6.75), then collected 20 from cards and 18.75 from the bonus.
Both language models collected 27.5 from cards. Their average bonuses differed
by 12.5 chips (Sol 31.25, Opus 18.75).

Settling the original hands before trading gives a matched baseline for each
seat. Averaged across the rotations, the default solver gained 6.25 chips from
changes in majority shares, 0 from changes in per-card payouts and 3.375 from
trading cash. Only two of the 33 trades changed who would receive the majority
payout if trading stopped immediately after that trade.

| Player | Bid | Offer | Buy | Sell | Pass | Mean multiclass Brier | Median CLI latency | p95 CLI latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Inventory solver | 18 | 4 | 3 | 7 | 0 | 0.7061 | — | — |
| GPT-6.2 Sol | 20 | 4 | 3 | 5 | 0 | 0.6988 | 8.45 s | 12.85 s |
| Reference fundamentalist | 12 | 10 | 0 | 5 | 5 | 0.7666 | — | — |
| Claude Opus 5.5 | 16 | 5 | 5 | 5 | 1 | 0.6890 | 5.79 s | 7.55 s |

The mean Brier score of the initial-hand posterior over the same seat-turns was
0.6950. Relative to that provided posterior, Sol shifted an average of 5.03%
of probability mass and Opus shifted 1.90%. Each prediction in this calculation
shares its game and underlying deal with other predictions.

| CLI | Uncached input | Cached input | Cache writes | Output | Included reasoning |
|---|---:|---:|---:|---:|---:|
| GPT-6.2 Sol | 600,350 | 127,488 | 0 | 5,755 | 3,507 |
| Claude Opus 5.5 | 64 | 78,976 | 413,991 | 6,100 | 3,898 |

All 64 journal entries have unknown per-call USD price. Claude reported $3.449979
as an API-equivalent estimate. The run used native CLI subscriptions. Both the
route check and pilot ran from a working tree with edits. The pilot manifest
records source SHA-256 `3c2df2857bdc51b201456462245d10e94ebfce6b65a3bc67152ba82836ac89c7`
and config SHA-256 `1e45b7210637e721bc2570a6f78a0d75a96511e56f5c88998dbaaee4d1d7aa51`.
The table reports the measured default solver snapshot.

## Longer matchup

The offline screen selected the inventory solver with `quote_weight: 0.0`
after 3,840 CPU tables. The CLI matchup used the same source as the screen,
clean commit `7aae9d31def9eca9ffdef7cd1fab4a01f8d46975`. All 192 CLI
positions produced legal actions. All eight tables settled and replayed, with
87 trades in 384 decisions. Each entry below averages all four rotations on
the indicated deal.

| Player | Seed 58112400, chips/game | Seed 58112401, chips/game | Mean net chips/game | Posted quotes filled | Trades initiated |
|---|---:|---:|---:|---:|---:|
| GPT-6.2 Sol | −20.50 | +46.00 | +12.750 | 15 | 28 |
| Claude Opus 5.5 | +19.75 | −1.50 | +9.125 | 45 | 15 |
| Selected inventory solver | +8.50 | −6.00 | +1.250 | 0 | 42 |
| Reference fundamentalist | −7.75 | −38.50 | −23.125 | 27 | 2 |

The seat-averaged Sol–Opus difference reversed sign across the two deals,
from −40.25 to +47.50. The overall mean difference of +3.625 chips carries
little information about their relative strength on future deals.

| Player | Trading cash flow | Change in card payout | Change in majority share | Net chips/game |
|---|---:|---:|---:|---:|
| GPT-6.2 Sol | +7.750 | 0.000 | +5.000 | +12.750 |
| Claude Opus 5.5 | −22.125 | +10.000 | +21.250 | +9.125 |
| Selected inventory solver | +22.500 | −8.750 | −12.500 | +1.250 |
| Reference fundamentalist | −8.125 | −1.250 | −13.750 | −23.125 |

The baseline for each payout change is the settlement each seat would have
received from its dealt hand with no trades by anyone. Averaging complete
rotations makes the net value of that baseline zero for every player. The
selected solver initiated all 42 of its trades. Its 14 buys and 28 sells
increased cash, while the reduced terminal payouts offset most of that gain.
Opus provided passive liquidity on 45 of its 60 trades and finished with
higher card and majority payouts. Across all seats, seven trades changed the
allocation of the majority payout at the instant of execution.

| CLI | Usable and legal | Median / p95 decision latency | Input / cached / write tokens | Output (included reasoning) | Mean Brier |
|---|---:|---:|---:|---:|---:|
| GPT-6.2 Sol | 96/96 | 8.67 / 15.85 s | 1,370,980 / 847,104 / 0 | 17,579 (10,931) | 0.6865 |
| Claude Opus 5.5 | 96/96 | 8.51 / 13.95 s | 192 / 236,928 / 1,249,611 | 24,595 (17,960) | 0.6911 |

The initial-hand posterior scored 0.7089 over the 96 positions per model.
Claude's notional API-equivalent estimate for the longer phase was $10.536942.
The journal covers 192 unpriced subscription calls with zero unresolved
admissions. The clean-source quality check passed both models at 96 calls,
95% minimum usable and a 120-second maximum p95. Across the route check
and both matchups, the two CLIs supplied 258 legal moves in 17 replayed games.

## Reproduction

The route, pilot and longer matchup use `solver-cli-smoke.yaml`,
`solver-cli-pilot.yaml` and `solver-cli-long.yaml` in `configs/benchmark`.
Use a fresh output root and invoke the note writer before and after each phase.
This PowerShell example reproduces the longer configuration on logged-in CLI
subscriptions. It consumes up to 96 decisions from each subscription.

```powershell
$env:PYTHON_DOTENV_DISABLED = "1"
$config = "configs/benchmark/solver-cli-long.yaml"
$output = "results/my-cli-study/long"
python scripts/write_run_note.py $output --config $config --purpose "Subscription replication"
figgiebench run $config -o $output -q
python scripts/write_run_note.py $output --config $config
```

Use an authenticated ChatGPT Codex CLI and Claude Code with its first-party
subscription login. The measured client versions were 0.170.0 and 2.1.330.
With the private journals already present, this command rebuilds the combined
CPU and CLI heatmap offline:

```powershell
python -m scripts.solver_report results/solver-study-20261122 --cli-root results/solver-cli-20261122
```

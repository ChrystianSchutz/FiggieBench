# A first connected league without spending the whole campaign budget

This is the archived initial registration and route history. The completed replacement league is documented in [the current assisted study](assisted-league.md) and [its report](blog/assisted-league.html).

The registered first league is [`configs/production/cheap-league.yaml`](../configs/production/cheap-league.yaml).
The campaign ceiling remains **$50**, including prior spend; $100 is not authorized.
The first-league allowance is **$10 including all attempts**. The current execution cap is **$9.30**, with at most **$3.00 preflight** included; $0.70 is reserved for preceding route diagnostics and conservative unknown-charge allowances.
Account-specific funding snapshots stay in private run notes.
Funding is checked again at launch. Account identifiers and credentials stay private.

| Agent | OpenRouter model | Pinned route | Input / output USD per million |
|---|---|---|---:|
| Luna | `openai/gpt-6-luna` | `openai` | 0.10 / 0.50 |
| Mercury | `inception/mercury-2.5` | `inception` | 0.04 / 0.15 |
| Muse Contributor | `meta/muse-spark-1.3-contributor` | `meta` | 0.10 / 0.20 |
| DeepSeek | `deepseek/deepseek-v4.1-flash` | `decart/fp4` | 0.09 / 0.18 |
| GLM | `z-ai/glm-5.3-flash` | `z-ai/fp8` | 0.15 / 0.50 |
| MiMo | `xiaomi/mimo-v2.6-flash` | `xiaomi/fp8` | 0.14 / 0.28 |

These are live route prices checked on 2026-10-03, not estimates of the final bill.
Mercury currently has promotional prices; JSON-schema support and
provider quantization differ. The treatment is **model + provider + quantization +
prompt + reasoning settings**, not model architecture alone. Provider fallback is
disabled and routing price ceilings prevent a switch to a more expensive endpoint.
Muse's Contributor route explicitly permits provider data collection; only synthetic
game observations are sent. Raw thinking is not requested in the public report.

Sources: [Luna](https://openrouter.ai/openai/gpt-6-luna),
[Mercury](https://openrouter.ai/inception/mercury-2.5),
[Muse](https://openrouter.ai/meta/muse-spark-1.3-contributor),
[DeepSeek endpoints](https://openrouter.ai/api/v1/models/deepseek/deepseek-v4.1-flash/endpoints),
[GLM endpoints](https://openrouter.ai/api/v1/models/z-ai/glm-5.3-flash/endpoints),
[MiMo endpoints](https://openrouter.ai/api/v1/models/xiaomi/mimo-v2.6-flash/endpoints).

## Design frozen before paid calls

There are **20 independent deal seeds**, and two tables for each seed. Each table
contains three models and the same Bayesian `fundamentalist` anchor. Both tables
play all four seat rotations. The schedule uses all ten complementary splits of
six models into triples, with two deals per split.

- 160 table games total, 80 seat games per model, 160 games for the free bot.
- Every model holds each seat 20 times and plays every one of the 20 deal seeds.
- Every model pair shares exactly 8 independent deals: 32 actual games.
- 48 round-robin decisions/table game, 12 model calls/seat game: 960 calls/model.
- All models use identical `rules_only` observations; belief queries at 0 and 50%.
- Primary outcome: mean net profit over complete seat rotations, with pairwise
  profit differences and Holm-adjusted tests. Profit is measured in game chips.
- Secondary outcome: order-independent Bradley–Terry ratings on within-game
  profit ordering, shown on the Elo scale with the Bayesian anchor fixed at 1,000.
  Ties count as half a win; one virtual draw per observed pair regularizes perfect
  records. No artificial edges connect models that have not played each other.
- Bootstrap resamples whole deal seeds, preserving rotations, multiplayer
  comparisons and both tables. Ratings and their intervals are exploratory and
  conditional on this schedule; opponent effects can be nontransitive.

The three **separate** preflight seeds run the first complementary pair of tables,
24 games total and 144 calls per model. They are excluded from league statistics
and included in cost accounting. Admission requires at least 95% usable calls,
zero truncation, known charges, p95 latency <=180 seconds and clean Git provenance.
These checks validate an observed sample, not future API reliability.

Thinking is enabled with each model's default reasoning behavior except GLM, which uses explicit `high`, matching the successful older routed pilot; the current catalog default is `max`. There is **no
separate reasoning-token budget**. The 32,768-token total output allowance includes
reasoning where providers count it that way; it is a finite safety ceiling.
Output allowance is not an instruction to generate that many tokens.
See [OpenRouter reasoning billing](https://openrouter.ai/docs/guides/best-practices/reasoning-tokens).

Before the full league, actual preflight cost/call is multiplied by planned calls
for each model. The gate adds **50% margin** to that final estimate, plus the full
preflight spend, and requires a guarded total <=**$9**. The independent $9.30 execution hard
budget reserves cost before requests and includes retries. Unknown billing halts
new calls. A failed gate is diagnostic evidence; it does not trigger automatic
paid retries, larger allowances or removal of the weakest model from the ranking.

## Run and extend

```powershell
.venv\Scripts\figgiebench.exe validate configs/production/cheap-league.yaml
.venv\Scripts\figgiebench.exe estimate configs/production/cheap-league.yaml
.venv\Scripts\figgiebench.exe run configs/production/cheap-league.yaml -o results/cheap-league-six-80 -q
.venv\Scripts\figgiebench.exe ratings results/cheap-league-six-80
```

The run freezes a clean source commit, config/prompt hashes and live endpoints.
Calls are journaled durably before parsing; raw responses and private billing
receipts remain in ignored results. Regenerate the exact profile offline with
`python scripts/build_cheap_league.py`. It reproduces the declared schedule, not
future provider prices or stochastic answers.

To add Sol later, keep the prompts, market, anchor and at least two cheap models.
Play Sol directly against those bridge models across a new preregistered seed set
and all four seats; **10–15 independent deals (40–60 Sol seat games)** is an
exploratory first bridge, not a publication guarantee. Choose bridge models from
the first league by a declared cost/reliability rule; preregister the choice before
collecting the next phase. A near tie needs more independent deals and money only
when answering it matters. A complete connected rating graph then permits a joint
fit, but cannot establish an unplayed head-to-head matchup or eliminate opponent
effects. Compare direct profits too. Keep each phase's source, cost and settings
visible; never combine the dirty historical pilot into the new league.

Do not launch the legacy 200-deal high-end profile to obtain this bridge. An
expensive extension needs its own frozen small config, measured preflight and
remaining campaign allowance. Sol's cost is unknown until measured in this task.


## Route diagnostics retained, not ranked

The first attempt exposed a missing API base URL; 19 definitive 401 refusals cost $0. This is fixed in the profile and in the OpenRouter adapter default, with a regression test. The next preflight stopped on three upstream GLM/DeepInfra 429 refusals; all 55 returned calls had known costs, totaling **$0.049230043**. No final league games started. A four-game routing smoke then produced 4/4 usable responses for each of Luna, DeepSeek/Decart and GLM/Friendli, totaling **$0.027533415**. Combined route-diagnostic spend is **$0.076763458**, below the reserved $0.10.

Friendli GLM averaged $0.00436856/call and roughly $0.05242275 for a 12-call seat-game equivalent (four initial calls, not a representative full-game price); its default reasoning averaged 6,494 reported tokens and latency reached 180s. This is substantially above the older routed GLM mean. The final profile therefore uses the previously successful Z.AI JSON-object route, while the other providers advertise JSON-schema output. Action parsing and prompts remain uniform; output adapters are part of the disclosed treatment. DeepSeek/Decart uses FP4 and the initial 4-call smoke averaged $0.00151205/call; DeepInfra FP8 averaged $0.00402547/call in the interrupted preflight (also four calls, different cards). These are diagnostic observations, not causal quality/quantization comparisons. All thinking stays enabled at defaults.


## Budget-preserving revision after the second provider stop

The subsequent default-thinking preflight stopped with 99 calls, no scorable games, and a **$0.073549249 known subtotal**. Four Mercury HTTP-200 replies lacked choices and usage; one GLM call reached the 240s deadline. Authenticated generation lookup verified **$0 for the GLM timeout**, which is explicitly reconciled in the journal. Mercury generation lookups returned 404: that is not evidence of four individual zero charges. Those four charges remain unknown, even though aggregate key usage currently matches recorded subtotals within ledger rounding. A **$0.40 worst-case reserve** (four earlier $0.10 call admissions) remains inside the $10 first-league allowance. Known charges across prior attempts are $0.150313.

To preserve money and enable every direct pair, the updated first sample is **80 rather than 100 seat games/model**, with exactly eight independent shared deals for every pair. The registered target changed only after cost/transport diagnostics, before any final league games; no profits informed this change. The current execution allowance is $9.30, and the guarded forecast still must fit $9. Model reasoning-token budgets are absent; GLM uses the previously successful explicit high effort with a 32,768-token total output allowance. Mercury request concurrency is reduced to four; preflight uses sixteen concurrent games and the final uses twenty-four. If the remaining provider gate fails, do not keep paying for blind identical repetitions.

The default `production` command now points to [the small Sol bridge](../configs/production/bridge-sol.yaml): ten new independent deals, 40 Sol seat-games, 480 final Sol calls plus 144 preflight Sol calls. It requires an explicit execution budget; no Sol run is authorized by the cheap league. Luna and Muse are declared bridges. At the current standard Sol rates, 624 calls with 2,000 input tokens and 1,000 output tokens average **$8.74 for Sol alone**; with 2,000 output tokens, **$14.98**; with 4,000 input and output, **$29.95**. These are arithmetic scenarios, not measurements, and exclude cheap seats. Actual preflight decides affordability inside the remaining $50 campaign allowance and funded credit balance. Source: [official Sol pricing](https://developers.openai.com/api/docs/models/gpt-6-sol).


## Archived execution checkpoint

The revised preflight also stopped (16 calls, zero scorable games): one Meta/Muse upstream model-not-found refusal and one Mercury gateway timeout with unknown billing. No final league games started. Five Mercury receipts now remain unknown across attempts, so **$0.50** is conservatively reserved; earlier known response charges total **$0.165507**. The current future execution cap is **$9.30**, keeping worst-case earlier costs plus new execution below $10. Private aggregate reconciliation matched known charges within rounding after settlement, but aggregate agreement does not verify each missing charge. Every positive-cost call in the last attempt matched an authenticated generation receipt.

Paid repetitions stop here until billing/route health is resolved. [The visual report](blog/league.html) exposes all retained attempts and standardized costs, but **does not contain a final Elo leaderboard**. The target schedule is runnable; it is not a completed 80-game/model experiment. Future production needs the small bridge profile, a fresh funding check and an explicit budget within the remaining campaign ceiling.

# First assisted league: registered before final games

## Current six-model Solar registration and completed outcome

Completed: 80/80 tables, 40 games per model, 2880/2880 usable calls, no final
truncation or unknown charges, all 80 games replayed and zero-sum. Final
$1.539679317; first-stage $3.7801252638 known plus $0.95 older reserve.
[Results and visual article](blog/assisted-league.html) are exploratory.

Registered before inspecting final profits: replace MiMo with Solar Decide after
MiMo's first attempted league stopped on a thinking-only response. This failed
651-call phase cost $0.489060909; all of it carries once into the unchanged cap.
The response reported 14881 output tokens (14880 reasoning), finish `stop`, despite
max_output=131072: the configured token allowance was not exhausted. No rerun of
the same failing treatment; preserve the exact MiMo config in
`configs/archive/cheap-league-six-assisted-mimo.yaml` and its private RUN_0046.

Current six models: Luna, Muse Contributor, DeepSeek V4.1 Flash, GLM 5.3 Flash,
Solar Decide and Jev 1.13. Solar uses the native Decisions API with the same legal
`market_grid_v2` menu as Jev; its exact 144-call / three-fresh-deal qualification
passed with 144/144 usable decisions, $0.0269738, and all 12 tables replayed.
All other treatments stay identical. New final seeds
20371040..20371049 do not overlap previous qualification or failed-final phases.
The ten complementary splits preserve 80 tables, 40 games per model, four direct
independent seeds per model pair and ten against the common Bayesian bot.
Every previous pipeline phase remains billed, including excluded MiMo qualification
and the failed final attempt. Quality thresholds and the $8.40 pipeline cap remain
unchanged; no Sol or Claude generation is authorized for this first league.

## Superseded six-model MiMo registration

The seven-model launch below was blocked before any inference: the shared key's
daily free-model quota was exhausted. The user authorized removing Mercury when
troublesome. The archived `cheap-league-six-assisted-mimo.yaml` registered Luna, Muse Contributor,
DeepSeek V4.1 Flash, GLM 5.3 Flash, MiMo V2.6 Flash and paid Jev 1.13.
All selected treatments keep their exact qualified settings.

All ten complementary three/three splits use one new independent deal each.
Both tables include the same Bayesian bot, and all four seats are rotated:
**10 independent deals, 80 tables, 40 seat games and 480 calls per model**.
Every model pair shares four seeds (16 games); each model meets the bot on ten
seeds (40 games). Profit remains primary and whole-deal bootstrap spans both tables.
This balanced initial batch can be extended with ten new seeds if useful.
The dollar cap remains $8.40 including every qualifying and excluded failed phase;
the first-stage allowance remains $10 including older unknown reserves.

## Earlier seven-model registration, unplayed

Its exact config is preserved in `configs/archive/cheap-league-seven-assisted-free-mercury.yaml`.

The previous six-model rules-only registration was never played to completion.
Its archived replacement is `configs/archive/cheap-league-seven-assisted-free-mercury.yaml`: five generative
models plus Jev 1.13 and Mercury Decide (free). Jev was selected before
looking at qualification profits; admission depends on correct decisions, known
charges and at least 95% useful calls, followed by the same league preflight.

All agents receive the same calculator computed from their own hand and public
market. Both decision agents receive the versioned finite legal menu `market_grid_v2`.
The menu holds at most 26 options, including available trades and cancellations,
then quotes near fixed prices 9, 3 and 20 distributed across assets and sides.
No posterior enters menu construction. This limit was discovered during the first
Solar diagnostic; its rejected requests and Jev's rounded probability outputs are
retained. Decimal rounding drift is bounded by its precision, normalized for
belief scoring, and recorded alongside the unmodified native response.
The experiment measures these model-and-scaffold treatments, including pinned
provider routes and quantization; it does not isolate base-model intelligence.
All generative models retain enabled reasoning without a numeric thinking cap.

Seven translated Fano-plane triples and their complementary quadruples give 14
independent deal seeds, 112 tables and 56 seat games per model. Each pair meets
on six independent seeds with all four seat rotations. Each model also meets
the free Bayesian bot on six seeds. Profit is primary; Elo-scaled Bradley–Terry
is secondary. Confidence intervals resample whole deal seeds, across both tables.
Fourteen independent deals remain an exploratory sample, not a precise ranking.

The separate preflight uses three unused deal seeds: 24 tables and 144 calls per
model. It checks at least 95% useful responses, zero truncation or unknown charges,
and p95 latency at most 900 seconds. Most chat deadlines are 600 seconds; DeepSeek
and MiMo have 2400-second deadlines and their pinned routes' published maximum
output allowances (262144 and 131072 tokens). No numeric reasoning budget is set.
Wall latency is measured separately from virtual market time. Preflight outcomes do not enter
league ratings. Its measured per-call charges forecast the final run with a 1.5
safety factor. Rejection stops before any final games.

The first seven-model preflight exhausted the old 32768-token output allowance
once for DeepSeek and four times for MiMo. Those paid failures remain in the audit.
`scripts/run_admitted_league.py` reuses only exact treatments whose entire planned
sample completed. Luna and Mercury Decide completed their separate population;
GLM, Muse and Jev must repeat their sample because MiMo interrupted their tables.
DeepSeek and MiMo require replacement qualifications against three fixed free bots.
It checks source, dependencies, prompts, rules, market and every selected model's
settings, while preserving the original failed all-model quality report. All calls
and charges, including unselected failed treatments, carry into the $8.40 limit.
An ambiguous charge in an excluded treatment carries its full conservative reserve;
it remains unknown, and its original run stays stopped. Selected treatments and
every final request must have known charges; unresolved in-flight calls reject admission.
No qualification profit affects selection. A watchdog stops new requests at the
first final truncation and drains active calls so their bills are retained.
The staged command performs an offline admission check unless `--execute` is supplied.
Excluded closed phases may be supplied as `--qualification RUN_DIR=-` solely to
carry their calls and charges; they qualify no model. Up to two resumptions after
ambiguous transport billing require authenticated single-attempt generation receipts,
fresh route/funds checks, identical provenance and sufficient call/free-request quota.
Receipt polling makes no model calls. The 10000-call ceiling accommodates replayed
tables; the dollar cap remains $8.40. Archived failed calls stay in the denominator.

Mercury 2.5 was removed with the user's approval after upstream timeouts persisted
with streaming and JSON-object modes. Its failed seven-model preflight cost
$0.030602787, with three unknown calls reserved at $0.10 each. No final games began.
The original registration remains in `configs/archive/cheap-league-assisted-mercury-2.5.yaml`;
failed observations are diagnostics, excluded from the final ranking.
Mercury Decide is a separate treatment, not a renamed version of Mercury 2.5.
Its free requests are paced 3.1 seconds apart; qualification, preflight and final
games plan 912 requests in total, so daily limits constrain any additional attempt.

Execution, including preflight, is now capped at $8.40. Earlier known $0.1655065078,
$0.50 reserved for five unresolved calls, and at most $0.50 for the new diagnostics
plus $0.030602787 and $0.30 for the failed assisted preflight bring the conservative
first-stage total below $10. Unknown costs halt execution;
an authenticated receipt lookup returning 404 does not establish a zero charge.

Future Sol games use the same Luna and Muse treatments in `bridge-sol.yaml`.
No expensive-model rating exists before those bridge games. Every real phase has
a private numbered run note, frozen configuration, clean commit and raw journal.


## Funded frontier bridge registration, 2026-10-04

After closing the cheap league, the user funded a new $10 stage. Before Sol calls,
register its OpenAI Flex route with fallback disabled, medium reasoning and the
published 128000-token output allowance; Luna/Muse settings remain identical.
The intended final schedule stays ten fresh deals /40 tables /40 Sol games.
A routing smoke is capped at $0.50 and does not qualify final settings; fresh exact
three-deal qualification is capped at $4.50. Carry every phase bill into the same
$10 final allowance and require the measured 50% forecast margin to fit before
launch. Sol has no result yet; a failed gate must not create a larger allowance.
The earlier proposed $15 was a planning option, not the current funded cap.

Operational revision before final outcomes: qualification retains two concurrent tables; final execution may use four. Agent/rules/market/seed treatments are unchanged. Tighten the final guarded forecast ceiling to USD5.50: this plus four USD1.10 call reservations is USD9.90, below the unchanged hard USD10 stage cap. Require the stricter gate; do not enlarge the budget if it fails.

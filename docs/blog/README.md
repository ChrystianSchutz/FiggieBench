# FiggieBench blog draft

The completed six-model article is `assisted-league.html`, with its draft in
`assisted-league.md` and curated evidence in `assisted-data.json`. Its admitted
final sample has 80 tables / ten independent deals and 14 standalone illustrations.

The new funded Sol bridge has a separate renderer. After a complete final phase,
passed quality gate, full replay audit and checked ratings, generate its article
without making API calls:

```powershell
.venv\Scripts\python.exe -m scripts.build_sol_bridge_report results/_sol-bridge-20261004 results/_sol-bridge-20261004/main --output docs/blog/sol-bridge
```

It refuses unadmitted samples. The output separates bridge profits and game prices
from connected ratings; qualification is billed but never promoted into a ranking.
`sol-bridge/index.html`, `article.md`, `data.json` and six SVG/PNG figure pairs are
generated only after admission. Earlier articles below retain historical context.

`figgiebench.html` is the standalone interactive edition: embedded data, no CDN,
responsive layout, dark theme, keyboard controls and static fallbacks. Open it directly
in a browser or serve the repository locally:

```powershell
.venv\Scripts\python.exe -m http.server 8766 --bind 127.0.0.1 --directory .
```

Then open `http://127.0.0.1:8766/docs/blog/figgiebench.html`.

`figgiebench.md` is the editorial draft with frontmatter. `data.json` is the curated
chart dataset. `assets/` contains twelve main-report figures and two league-report
figures in SVG and PNG, plus a 1200×675 cover.
The ignored benchmark directories retain raw calls and exact replay logs; private
key/account details and local paths are not exported into the blog.

Rebuild after both registered conditions finish:

```powershell
uv sync --all-extras --dev --frozen
.venv\Scripts\python.exe scripts/build_research_blog.py `
  results/_quality-20261003/luna-rules-replication `
  results/_quality-20261003/luna-assisted
```

To rebuild the presentation from the included dataset alone, without private logs or
any model/API calls:

```powershell
.venv\Scripts\python.exe scripts/build_research_blog.py --from-data docs/blog/data.json
```

This re-renders the recorded evidence; it does not reanalyse games or update billing.

The October 4 price section separates USD per recorded call, all spend per usable
answer, a standardized 12-call single-model seat-game and 100 such games. The new
cost-unit chart and static table include explicitly labelled dirty historical
diagnostics; they do not establish cheap-versus-frontier price rankings.

To refresh only these aggregate cost observations from the two retained legacy
studies (`openrouter-official-40` and `openrouter-muse-strategies-192`):

```powershell
.venv\Scripts\python.exe scripts/build_research_blog.py `
  --from-data docs/blog/data.json --cost-history results
```

Raw-run rebuilds also require those historical folders by default. Included aggregate
data records source hashes, requested model, route, reasoning settings, call counts
and outcome denominators. An unknown charge cannot become a complete mean: later
Qwen 3.8 has four unpriced calls and is excluded from the price table. The original
Luna interruption remains separately visible in campaign accounting.

The generator rejects incomplete/dirty experiments, mismatched source identities,
unmatched seeds and unknown billing. Reliability still includes all recorded calls;
it does not select successful model decisions for the denominator.

Twelve figures include an explicit panel for the original incomplete rules attempt.
Rebuild also requires the retained `luna-rules`, `luna-hardened-smoke`, `luna-deadline-smoke` and the final
private ledger snapshot in that date directory. The exported campaign fields distinguish
confirmed call charges from aggregate key usage; they do not invent individual timeout costs.
The operational replication changes concurrency from two to eight. Both complete comparison
conditions retain the same generation source, model settings, populations and final seeds.

The Gandhi post was used as a visual reference. The separate Astro repository was
read only. This draft has not been imported, deployed or marked for public release.
For Astro integration, retain the draft flag during editorial work, copy the static
assets to an appropriate public directory and adapt their paths. The standalone HTML
can be hosted as its own static research page; it should not be pasted wholesale into
an Astro Markdown body because its global page styling belongs to that document.

Ten final independent seeds are an exploratory diagnostic. The production sample and
its precision require separate planning. Consult [RESEARCH.md](../../RESEARCH.md)
and [the methodology](../methodology.md) before writing a performance headline.


The separate `league.html` report records the six-model league route diagnostics, per-call and per-seat-game costs, planned pair coverage and eventual admitted ratings. `league.md` and `league-data.json` are its export and curated dataset. Rebuild it from ignored local campaign logs with `python scripts/build_league_report.py results/_league-20261004 FINAL_RUN_DIRECTORY`; it makes no API calls. Failed preflights never generate a final skill ranking.

"""Export a private-log-free league report, including failed routing expenditure."""

import argparse
import hashlib
import html
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import orjson

from figgiebench.runner.artifacts import load_call_records
from figgiebench.runner.config import load_config
from figgiebench.runner.tournament import BenchmarkRunner

LABELS = {
    "luna": "GPT-6 Luna",
    "mercury": "Mercury 2.5",
    "muse": "Muse Contributor",
    "deepseek": "DeepSeek V4.1 Flash",
    "glm": "GLM 5.3 Flash",
    "mimo": "MiMo 2.6 Flash",
    "fundamentalist": "Bayesian bot",
}


def collect(root: Path, final: Path):
    config = load_config("configs/production/cheap-league.yaml")
    experiments = []
    for manifest_path in sorted(
        [*root.glob("*/manifest.json"), *root.glob("*/preflight/manifest.json")]
    ):
        manifest = orjson.loads(manifest_path.read_bytes())
        agents = {a["id"]: a for a in manifest["config"]["agents"] if a["type"] == "llm"}
        if not agents:
            continue
        directory = manifest_path.parent
        rows = load_call_records(directory)
        models = []
        for agent, spec in agents.items():
            calls = [r for r in rows if r["player_id"] == agent]
            if not calls:
                continue
            known = sum(r["cost_usd"] or 0 for r in calls)
            unknown = sum(r["cost_usd"] is None for r in calls)
            mean = known / len(calls) if not unknown else None
            models.append(
                {
                    "agent_id": agent,
                    "label": LABELS[agent],
                    "model": spec["params"]["provider"]["model"],
                    "route": spec["params"]["provider"]["extra_body"]["provider"]["only"],
                    "calls": len(calls),
                    "usable": sum(r["call_outcome"] == "ok" for r in calls),
                    "known_cost_usd": known,
                    "unknown_cost_calls": unknown,
                    "usd_per_call": mean,
                    "usd_per_12_call_seat_game": None if mean is None else mean * 12,
                    "mean_output_tokens": np.mean([r["output_tokens"] for r in calls]),
                    "mean_reasoning_tokens": np.mean([r["reasoning_tokens"] for r in calls]),
                    "p95_seconds": float(
                        np.quantile([r["wall_latency_ms"] / 1000 for r in calls], 0.95)
                    ),
                    "outcomes": dict(Counter(r["call_outcome"] for r in calls)),
                }
            )
        experiments.append(
            {
                "name": manifest["config"]["name"],
                "id": directory.parent.name + "/" + directory.name,
                "is_final": directory.resolve() == final.resolve(),
                "status": manifest["status"],
                "source_commit": manifest["git_sha"],
                "git_dirty": manifest["git_dirty"],
                "config_hash": manifest["config_hash"],
                "models": models,
                "journal_sha256": hashlib.sha256(
                    (directory / "calls.jsonl").read_bytes()
                ).hexdigest(),
                "void_games": manifest.get("void_games", 0),
                "completed_games": manifest["completed_games"],
                "call_reservation_usd": manifest["budget"]["limits"]["max_call_cost_usd"],
            }
        )
    plans = BenchmarkRunner(config).plan()
    names = [agent.id for agent in config.agents if agent.type == "llm"]
    coverage = [
        [
            len({p.deal_seed for p in plans if {left, right} <= set(p.seating)})
            if left != right
            else config.deals
            for right in names
        ]
        for left in names
    ]
    data = {
        "names": names,
        "coverage": coverage,
        "experiments": experiments,
        "coverage_is_planned": True,
        "budget_allowance_usd": 10,
        "known_call_cost_usd": sum(m["known_cost_usd"] for e in experiments for m in e["models"]),
        "unknown_cost_calls": sum(
            m["unknown_cost_calls"] for e in experiments for m in e["models"]
        ),
        "unknown_cost_reserved_usd": sum(
            m["unknown_cost_calls"] * e["call_reservation_usd"]
            for e in experiments
            for m in e["models"]
        ),
        "primary_metric": "seat-rotated mean chip profit; ratings secondary",
        "design": {
            "independent_deals": config.deals,
            "table_games": config.total_games,
            "seat_games_per_model": config.deals * 4,
            "final_calls": config.total_games * 36,
        },
        "source_config_hash": config.config_hash(),
    }
    quality = final / "quality.json"
    admitted = quality.exists() and orjson.loads(quality.read_bytes())["passed"]
    data["quality_passed"] = admitted
    data["quality"] = orjson.loads(quality.read_bytes()) if quality.exists() else None
    for source, name in [("summary.json", "summary"), ("ratings.json", "ratings")]:
        path = final / source
        data[name] = orjson.loads(path.read_bytes()) if admitted and path.exists() else None
    return data


def export_figures(data, output: Path):
    plt.rcParams.update(
        {
            "figure.facecolor": "#0d1628",
            "axes.facecolor": "#0d1628",
            "text.color": "#f1f5fa",
            "axes.labelcolor": "#c3d2e7",
            "xtick.color": "#c3d2e7",
            "ytick.color": "#c3d2e7",
            "axes.edgecolor": "#34415a",
            "font.size": 10,
        }
    )
    figure, axis = plt.subplots(figsize=(9, 6))
    matrix = np.array(data["coverage"])
    axis.imshow(matrix, cmap="Blues", vmin=0, vmax=25)
    labels = [LABELS[name].replace(" Flash", "") for name in data["names"]]
    axis.set_xticks(range(len(labels)), labels, rotation=30, ha="right")
    axis.set_yticks(range(len(labels)), labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            axis.text(
                j,
                i,
                str(matrix[i, j]),
                ha="center",
                va="center",
                color="white" if i == j else "#14243b",
                weight="bold",
            )
    axis.set_title("Planned shared independent deals — full rotations remain dependent", pad=16)
    figure.tight_layout()
    figure.savefig(output / "league-coverage.svg")
    figure.savefig(output / "league-coverage.png", dpi=180)
    plt.close(figure)

    observed = [
        m for e in data["experiments"] for m in e["models"] if m["usd_per_call"] and m["calls"] >= 4
    ]
    figure, axis = plt.subplots(figsize=(10, max(4, len(observed) * 0.3)))
    labels = [f"{m['label']} · {','.join(m['route'])} · n={m['calls']}" for m in observed]
    values = [m["usd_per_12_call_seat_game"] for m in observed]
    axis.barh(range(len(values)), values, color="#82baff")
    axis.set_yticks(range(len(labels)), labels)
    axis.invert_yaxis()
    axis.set_xlabel("USD per standardized 12-call model seat-game")
    axis.set_title("What calls cost — smoke/preflight are diagnostics, not model rankings")
    for i, value in enumerate(values):
        axis.text(value, i, f"  ${value:.4f}", va="center")
    axis.set_xlim(0, max(values, default=0.01) * 1.3)
    figure.tight_layout()
    figure.savefig(output / "league-cost.svg")
    figure.savefig(output / "league-cost.png", dpi=180)
    plt.close(figure)


def table(data):
    rows = []
    for experiment in data["experiments"]:
        for m in experiment["models"]:
            if not m["calls"]:
                continue
            unit = m["usd_per_call"]
            price = "unknown" if unit is None else f"${unit:.6f}"
            game = "unknown" if unit is None else f"${unit * 12:.6f}"
            usable_price = (
                m["known_cost_usd"] / m["usable"] if m["usable"] and unit is not None else None
            )
            usable = "unknown/n.a." if usable_price is None else f"${usable_price:.6f}"
            values = [
                m["label"],
                ", ".join(m["route"]),
                "Final league" if experiment["is_final"] else experiment["id"],
                f"{m['usable']}/{m['calls']}",
                price,
                usable,
                game,
                f"{m['p95_seconds']:.1f}s",
            ]
            rows.append("<tr>" + "".join(f"<td>{html.escape(v)}</td>" for v in values) + "</tr>")
    return "".join(rows)


def write_report(data, output: Path):
    output.mkdir(parents=True, exist_ok=True)
    assets = output / "assets"
    assets.mkdir(exist_ok=True)
    export_figures(data, assets)
    for path in assets.glob("league-*.svg"):
        path.write_text(
            "\n".join(line.rstrip() for line in path.read_text(encoding="utf-8").splitlines())
            + "\n",
            encoding="utf-8",
        )
    text = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
    (output / "league-data.json").write_text(text + "\n", encoding="utf-8")
    status = (
        "Complete quality-passed league"
        if data["quality_passed"]
        else "Route and quality diagnostics"
    )
    rating_rows = ""
    if data["ratings"]:
        for row in data["ratings"]["ratings"]:
            rating_rows += (
                f"<tr><td>{html.escape(LABELS[row['agent_id']])}</td>"
                f"<td>{row['rating']:.0f}</td><td>[{row['low']:.0f}, "
                f"{row['high']:.0f}]</td><td>{row['games']}</td></tr>"
            )
    ratings = (
        "<h2>Measured Elo-scale ratings</h2><table><thead><tr><th>Agent</th>"
        "<th>Rating</th><th>95% deal-cluster interval</th><th>Games</th></tr></thead>"
        f"<tbody>{rating_rows}</tbody></table>"
        if rating_rows
        else "<p class='notice'>No admitted final ranking is available. Diagnostic costs "
        "do not establish model skill. An unplayed Sol has no measured rating.</p>"
    )
    unknown = data["unknown_cost_calls"]
    accounting = (
        f"{unknown} calls still have unknown charges; this is a known subtotal."
        if unknown
        else "All returned calls in this snapshot have known charges."
    )
    ledger_note = (
        "Measured charges come from saved experiment calls; unknown bills remain reserved."
    )
    style = (
        Path("docs/blog/template.html")
        .read_text(encoding="utf-8")
        .split("<style>", 1)[1]
        .split("</style>", 1)[0]
    )
    document = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Six cheap models, one honest budget · FiggieBench</title><style>{style}
.league{{max-width:1100px;margin:0 auto;padding:40px 20px}}h1{{font-size:clamp(36px,6vw,72px)}}
.notice{{padding:18px;border-left:3px solid var(--coral);background:var(--panel)}}
table{{border-collapse:collapse;width:100%;font-size:13px}}th,td{{padding:12px;text-align:left;
border-bottom:1px solid var(--line)}}figure img{{width:100%;height:auto}}
</style><body><main class="league"><p class="eyebrow">FIGGIEBENCH / {status}</p>
<h1>Six cheap models.<br>One honest budget.</h1>
<p>Model price lists quote tokens. This experiment measures playable decisions, game
profit and the total cost of reaching a trustworthy comparison.</p>
<p><a href="figgiebench.html">← Earlier Luna field report</a> ·
<a href="../cheap-league.md">Registered league design</a> ·
<a href="league-data.json">Curated evidence</a></p>
<div class="notice"><strong>Recorded call charges: ${data["known_call_cost_usd"]:.6f}.</strong>
First-league allowance: $10 including route diagnostics. {accounting}
Conservative unknown-charge reserve: ${data["unknown_cost_reserved_usd"]:.2f}.<br>
{ledger_note}</div>
<h2>The schedule buys comparisons, not just games</h2>
<p>The registered target is {data["design"]["seat_games_per_model"]} seat games/model,
across {data["design"]["independent_deals"]} independently
dealt seeds. Two tables per seed contain three models and one Bayesian bot; four rotations
put each model in each hand. Every pair shares eight seeds.
This is {data["design"]["table_games"]} table games and
{data["design"]["final_calls"]:,} final calls. Preflight is separate and still costs money.</p>
<figure class="panel"><img src="assets/league-coverage.svg" alt="Planned pairwise independent
deal coverage heatmap"><figcaption>Planned coverage, not completed matches. Four rotations
do not create four independent deals.
Diagonal: {data["design"]["independent_deals"]} seeds/model.</figcaption></figure>
{ratings}
<h2>What did a decision and a game actually cost?</h2>
<p>One 12-call seat-game means one model's contribution. A three-model table costs the
sum of its three seats. The rows retain refusals, failed preflights and smoke tests:
four starting-position calls are a route check, not a representative league mean.</p>
<p>Zero-cost refusals generated no playable answer. Costs from incomplete experiments
are standardized equivalents, not bills for completed full games. Unknown charges
prevent complete mean prices. Per usable answer divides all charges by usable decisions.</p>
<div class="seg" role="group" aria-label="Cost unit"><button data-unit="1"
aria-pressed="true">One call</button>
<button data-unit="12" aria-pressed="false">12-call game</button>
<button data-unit="1200" aria-pressed="false">100 games</button></div>
<div id="cost-chart" class="chart"></div>
<figure class="panel"><img src="assets/league-cost.svg" alt="Observed standardized
seat-game prices with provider routes and sample sizes"><figcaption>Measured means at
the listed sample sizes; future games can reason longer. Thinking is billed as output,
including when its text is excluded.</figcaption></figure>
<div class="table-wrap"><table><thead><tr><th>Model</th><th>Pinned route</th><th>Sample</th>
<th>Usable / calls</th><th>USD/call</th><th>USD/usable answer</th>
<th>USD/12-call equivalent</th><th>p95</th></tr></thead>
<tbody>{table(data)}</tbody></table></div>
<h2>Thinking and transport are part of the treatment</h2>
<p>The final attempted preflight also stopped: Meta returned model_not_found for one
Muse request and Mercury returned a 504 gateway error with no verified charge.
Five Mercury receipt lookups returned 404. A missing receipt is not a zero-cost proof.
No final league games started, so this report shows diagnostics and planned coverage,
not an Elo leaderboard. Paid repetitions stop until the route/billing issues are resolved.</p>
<p>A useful cost safeguard is OpenRouter's automatic
<a href="https://openrouter.ai/docs/guides/features/zero-completion-insurance">Zero Completion
Insurance</a>.
Its documented conditions include zero completion tokens with a blank finish reason,
or an error finish reason; qualifying inference token charges are waived.
Auxiliary services can still cost money. This benchmark uses none of those services.
The policy does not prove that an individual missing receipt qualified:
we retain unknown charges until an authenticated receipt or activity record confirms them.</p>
<p>The initial GLM DeepInfra route refused requests upstream. The tiny Friendli test
worked but thought longer and cost more than the earlier routed GLM pilot.
The default GLM catalog effort is max, unlike the older successful high-effort pilot;
the revised profile explicitly uses high with a large output allowance.
DeepSeek V4.1 also incurred much more reasoning than the older Together route that
reported zero reasoning tokens. Neither old prices nor zero-reasoning telemetry can
be transferred to a new model version or provider. These different samples cannot
isolate a causal effect of quantization or reasoning.</p>
<h2>Why an Elo number needs opponents and uncertainty</h2>
<p>Our secondary rating fits Bradley-Terry to within-game profit ordering, uses the
400-point Elo scale and fixes the free Bayesian bot at 1,000. Shared deal seeds are
bootstrapped together. We keep direct profit comparisons and pair coverage because
multiplayer strategy can be nontransitive: A can beat B, B beat C, and C beat A.</p>
<p>That limitation is a research topic, not an excuse to spend more. Microsoft's
<a href="https://www.microsoft.com/en-us/research/project/trueskill-ranking-system/">TrueSkill</a>
explicitly models multiplayer results and skill uncertainty.
<a href="https://arxiv.org/abs/1903.01373">Alpha-Rank</a> addresses multi-agent ranking
with nontransitive interactions. We do not implement either as a substitute for
missing games. A scalar Elo-style league is an exploratory view of this schedule.</p>
<h2>A small bridge to expensive models</h2>
<p>Add Sol at the same market settings against the bot and two declared cheap bridge
models. Ten to fifteen new independent deals, fully rotated, give 40-60 Sol games
before deciding whether a larger comparison is worth its price. Preflight measures
Sol's bill first; existing cheap games remain usable as their own phase. No indirect
rating can establish an unplayed direct match. The campaign ceiling stays $50;
$100 requires a separate decision after a meaningful result.</p>
<p>Raw answers, prompts, local paths and account identifiers are excluded from this
public snapshot. Source commits, config hashes, call counts and journal hashes retain
the evidence trail. <a href="../../RESEARCH.md">Study overview</a>.</p>
</main><script id="league-evidence" type="application/json">{text.replace("<", "\\u003c")}</script>
<script>
const D=JSON.parse(document.getElementById('league-evidence').textContent);
const entities={{'&':'&amp;','<':'&lt;','>':'&gt;','\"':'&quot;'}};
const esc=s=>String(s).replace(/[&<>\"]/g,c=>entities[c]);
const rows=D.experiments.flatMap(e=>e.models.map(m=>({{...m,sample:e.id}})))
 .filter(m=>m.usd_per_call!==null&&m.calls>=4&&m.usd_per_call>0);
function draw(unit){{const max=Math.max(.000001,...rows.map(m=>m.usd_per_call*unit));
 document.getElementById('cost-chart').innerHTML='<svg viewBox="0 0 900 '+(rows.length*48+30)+
 '" role="img" aria-label="Cost per selected unit">'+rows.map((m,i)=>
 '<text x="0" y="'+(i*48+25)+'" fill="#c3d2e7" font-size="12">'+esc(m.label+' · '+m.route+
 ' · n='+m.calls)+'</text><rect x="320" y="'+(i*48+9)+'" height="24" width="'+
 (m.usd_per_call*unit/max*410)+'" rx="4" fill="#82baff"/><text x="'+
 (330+m.usd_per_call*unit/max*410)+'" y="'+(i*48+26)+'" fill="#f1f5fa" font-size="13">$'+
 (m.usd_per_call*unit).toFixed(6)+'</text>').join('')+'</svg>';}}
document.querySelectorAll('[data-unit]').forEach(b=>b.addEventListener('click',()=>{{
document.querySelectorAll('[data-unit]').forEach(x=>x.setAttribute('aria-pressed',String(x===b)));
draw(Number(b.dataset.unit));}}));draw(1);
</script></body></html>"""
    (output / "league.html").write_text(document, encoding="utf-8")
    markdown = (
        f"# Six cheap models, one honest budget\n\nStatus: **{status}**.\n\n"
        "Recorded known charges across all retained attempts: "
        f"**${data['known_call_cost_usd']:.6f}**. "
        f"{accounting}\n\n{ledger_note}\n\n"
        "![Planned pair coverage](assets/league-coverage.png)\n\n"
        "![Observed route costs](assets/league-cost.png)\n\n"
        "[Interactive report with complete cost table](league.html) · "
        "[Curated evidence](league-data.json) · "
        "[Preregistered design](../cheap-league.md)\n\n"
        "Costs from smoke/preflight samples do not establish model skill or "
        "representative final-game prices. Profit is primary; Elo-scale ratings "
        "need complete rotated games and deal-seed uncertainty. Sol needs actual "
        "bridge matches. Thinking text exclusion does not remove its bill.\n"
    )
    (output / "league.md").write_text(markdown, encoding="utf-8")
    print(
        f"Built {output / 'league.html'}: {status}; "
        f"known charges ${data['known_call_cost_usd']:.6f}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("final", type=Path)
    parser.add_argument("--output", type=Path, default=Path("docs/blog"))
    args = parser.parse_args()
    write_report(collect(args.campaign, args.final), args.output)

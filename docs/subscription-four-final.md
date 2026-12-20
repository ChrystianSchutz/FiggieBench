# Four-model Figgie final

Ten new deals (seeds 62113120 through 62113129) were each played in four seat rotations. The four models shared one market. Each model had 12 opportunities per game and received the same calculator. Net chips relative to the 350-chip starting stack determine the ranking.

| Model | Total net chips | Chips/game | Median game |
|---|---:|---:|---:|
| GPT-6.2 Astra | +157 | +3.925 | −6 |
| Claude Fable 5.2 | +112 | +2.800 | +4.5 |
| GPT-6.2 Sol | +100 | +2.500 | −7.5 |
| Claude Opus 5.5 | −369 | −9.225 | −21 |

After 36 games Fable led on 109, followed by Sol on 100 and Astra on 97. In the final four rotations Astra gained 60, Fable gained 3, Sol broke even and Opus lost 63. Independent repetitions are counted by deal. The four rotations of each deal share the same starting hands.

The [campaign configuration](../configs/benchmark/subscription-four-20261128.yaml) defines the four players and the assisted treatment. Codex and Claude Code ran at medium reasoning effort against subscriptions. The separate qualification supplied 576 decisions in 12 games. The final contained 1,920 verified decisions in 40 replayed games. Interrupted games were excluded and their positions replayed. The operator extended CLI timeouts for Astra and Sol during recovery. The trading clock and opportunity counts stayed fixed. Incremental API spend was $0.

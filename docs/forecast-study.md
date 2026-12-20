# Reading the table: predictive models in Figgie

## Frozen protocol

Predict the hidden goal suit on four-player, 96-opportunity round-robin tables
with one simulated second between turns. At 0, 32, 64 and 96 seconds use
only the observer's initial hand and public quotes and prints to date. The
opening forecast sees no events. Score each observer seat on the same tape.
Exclude the terminal event and the hidden goal from all features.

Compare a uniform prior, the exact private-hand Bayesian posterior, a
conditional logistic model trained on the public tape, and the same model
with the log private-hand posterior as a fixed offset. Suit coefficients are
shared; the feature map includes both the candidate and its same-color partner.
Fit on 256 deals starting at 3100000 and choose ridge strength from 0.001,
0.01 and 0.1 on 64 deals starting at 3200000 by mean log loss at the three
non-opening horizons. Training and validation use two lineups. Freeze the
coefficients before evaluating 128 deals starting at 3300000 on those lineups
and on a third, previously unseen lineup. The main comparison is terminal
Brier score of the combined model minus the hand posterior on the two familiar
lineups. Equal-weight seats and fields within deal, then bootstrap whole deals
10,000 times for a pointwise 95% interval. Report log loss, fractional accuracy
on tied maxima and horizon scores as diagnostics. First held-out deal, first
lineup and first seat is the illustrative forecast trajectory.

In a separate play phase, give each of the four models 64 fresh deals starting
at 3400000, with four hand rotations against the same fundamentalist, spread
trader and seller. The focal policy takes the single largest positive edge at
a reservation price of 20 chips times its goal probability. It never posts.
The primary play contrast is combined minus hand net chips, paired by deal.
This policy tests how forecasts translate into one simple trading decision.
Opening hands, rather than final hands, supply the private signal throughout.
No provider calls are needed.

## Reproduce

Run `python -m scripts.forecast_study fit`, then `test` and `play` with the
same `--root results/forecast-study`. Each phase starts a private numbered
note. Repeating a phase requires a fresh output directory.

## Results

On the two familiar lineups the combined model had a closing Brier score of
0.6641 versus 0.7076 from the hand alone. The paired difference was −0.0435
[−0.0641, −0.0226]. On the previously unseen lineup the combined model
scored 0.7203 at 32 seconds, worse than the hand's 0.7076, and finished at
0.6888. All three test lineups share the same 128 underlying deals.

In the separate 1,024-game trading experiment the mean profit was 52.73
chips for the combined model, 48.40 for the hand, 47.88 for the tape and
44.20 for uniform probabilities. The combined-minus-hand difference was
+4.34 [−2.68, 11.28]. The passive forecasts and active trades use different
deals and market interventions. The trading result applies to one lineup
and the shared 20-chip valuation rule.

Export the verified public data with
`python -m scripts.export_forecast_story results/forecast-study forecast-results.json`.
The Astro presentation uses these aggregates and the preregistered example.
The distinct phases comprised 640 training/validation tables, 384 observer
tables and 1,024 trading tables. Their private records are RUN_0068–0070.

### Cover artwork

The built-in ImageGen tool generated the presentation cover with this prompt:

> Landscape 3:2 editorial still-life photograph for a sophisticated quantitative card-market journal. On a very dark petrol green felt table, a small fan of three ivory playing cards with simple red diamond and black spade pips, a tight low stack of unmarked faded vermilion and bone-white chips, with hard afternoon window light casting an elongated shadow. Objects arranged diagonally in the center-right of frame. Tactile linen, print grain, sculptural negative space. Close overhead oblique view, restrained analog medium-format photography. No words, no logos, no people, no gold, no decorative overlays.

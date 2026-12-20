# Within-native operation-cap control

Protocol registered after inspection of the original native challenge and before collecting the one-operation outcomes. The original 32 deals are deliberately reused to isolate a rule change on those deals. This control does not supply fresh out-of-sample validation.

Run `python -m scripts.native_cap_control --root results/solver-study-20261122 --workers 8` on a checkout with the pinned upstream sources installed. The program makes no provider calls. It creates `native-cap1/` under the study directory and records a numbered private note before simulation.

For an independent rerun, copy the archived `native/` directory to a fresh results root. Pass that root to the same command and compare the new `table_sha256` and `summary_sha256` with the first run. The runner refuses to overwrite an existing control directory.

The report verifies the simulator and study runner against their Git blobs. If
the initial control started with a dirty working tree, use `release-replay/`
inside the study directory as the fresh results root and execute it from a
clean checkout. The report checks both the replayed journal and summary.

Hold the original four policies, parameters, native engine, seed, cards, seat rotation, shuffled move order, 240 ticks, settlement and observation bridge fixed. Change the native `max_ops_per_turn` from 20 to 1 for all seats. Use the consecutive seeds 1191000 through 1191031, each with four cyclic seat assignments. Every table is paired with the corresponding 20-operation table from RUN_0059. Verify the archived manifest and journal hashes and reproduce all 128 original table records byte for byte on the control checkout. Replays are verification work. The 128 new one-operation tables constitute the intervention.

The primary contrast is the change in the taker minus SharkLive net-profit gap (one operation minus twenty). Also report each policy's change in mean net chips and the three remaining local-versus-native gap changes. For each measure, average matched rotations within seed, then report the equal-seed mean change and a paired, pointwise 95% percentile interval over 10,000 bootstrap resamples of 32 whole seeds (NumPy default RNG seed 101). Preserve correlation across policies, both caps and rotations. Invalidate the comparison on any baseline replay mismatch, missing table, seat mismatch, deal mismatch or schedule mismatch. Journal both the control tables and the amount of baseline verification. The intervention affects all four policies simultaneously and estimates the total effect for this lineup.

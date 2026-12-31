# archB: slow memory and early warning on top of architecture A's trunk (Phase II)

One self-contained Colab notebook (`VAW_archB.ipynb`), built from **archA's cells S0-S17 plus archB's cells B1-B6** (`python archB/tools/build_notebook.py`). A's own run cells (S18-S20) are not included; B has its own (B5, B6). Read `archA/README.md` first: B reuses A's perception, tokens, centring, predictor, sparse dictionary, discovery protocol and `Run` driver, and changes none of them. Design: `docs/PHASE2_SPEC.md`; decisions: `docs/DECISIONS.md`.

**Nothing in it is a result until it has been run on the real data.** The self-tests use synthetic worlds with planted answers (an episode-level cycle for the slow memory, a rotating pair state, a camera regime shift, a 20 s slow precursor for the early-warning score).

## B's additions (cells in `archB/cells/`)
| cell | content |
|---|---|
| b00 | intro (what B is, what it may claim) |
| b01 | `MEMORY`, `EARLY` config, wider Lead-Time grid (0-30 s), smoke sizes, validator extension |
| b02 | `SlowMemory` (episode token 4 s, long token 16 s, 2-layer transformer over 15 episodes + 3 fast states), label-free forecasting vs copy-last, `PairMemory` (GRU 128, per track-id pair, reset after gaps), camera baseline (PCA + running Mahalanobis) |
| b03 | `EarlyWarning` (additive), multiple-instance pre-onset ranking, sustained 8 s ALERT / WATCH, supported-lead table, per-lead recall |
| b04 | `RunB(Run)`: `stage_memory`, `stage_slow_sae` (+ discovery with the shuffled-onset control), `stage_early`, `stage_threshold_b`, `stage_test_b` (once), `stage_explain_b` |
| b05 | the real run cell by cell (B5) and hyperparameter search (B6) |

## Commands
```
python archB/tools/build_notebook.py
VAW_SMOKE=1 python archB/tests/run_nb.py archB/VAW_archB.ipynb    # every self-test of A and B (~15-25 min CPU)
python archB/tests/run_b.py                                       # only B's self-tests (~1 min); add s17 to also run A's S17 chain
```
Branch `archB` (created from `archA`); the user pushes manually (Claude Code never pushes it).

## What B may claim
- Only leads supported by enough clips: `EARLY.supported_min_clips` positives with at least L seconds before the onset (default 10). ExtrAnom clips are short (median 9.4 s on the sample): 30-60 s leads may be unsupported, and the report says so instead of showing a number.
- Alerts need the score above the threshold for 8 s in a row (Lead-Time AUC is computed on that sustained series, K = N = 1, 30 s cooldown); the threshold comes from the false-alarm budget (`ALERT.FAR_PER_HOUR_BUDGET`, no default).
- B is compared, under the same protocol, with style-only, length-only, camera-only, Algorithm 1, the hand-feature GBM and A's readout; ablations (no slow features / no pair memory / no camera) with `RUN.ablations`.
- No extra-GPU cell in B. LoRA is an encoder decision made in A (S20); B uses whichever encoder A's run adopted.

## Results and report
Same report engine as A (`archA/cells/s17b_report.py`, included in the B notebook), written to `<DRIVE_ROOT>/<RESULTS_DIR>/archB/<RUN_NAME>/` (`overall/`, `per_video/`, `stages/`): see `archA/README.md` for the layout and the metric definitions. B's `RunB.stage_report()` (B5.7) adds the supported-lead table, per-lead recall for supported leads, the ablations and per-video series with the 0 / 1 / 2 normal-watch-alert state. `compare_runs(path_A, path_B)` puts the two architectures' `metrics.json` side by side.

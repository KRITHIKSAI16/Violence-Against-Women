# archA: label-free latent learning and 2 / 5 / 10 s forecasting (Phase II)

One self-contained Colab notebook, in the style of `colabfullpipeline/`: every tunable is in the `CONFIG` cell (S1), every section has a self-test on a synthetic world with a known answer, every stage caches to Drive and resumes. Design source: *VAW Phase II latent-discovery architecture* (Dec 28 2026), condensed in `docs/PHASE2_SPEC.md`. Decisions taken with the team: `docs/DECISIONS.md`.

**Nothing in it is a result until it has been run on the real data.** The self-tests prove the code does what it says on worlds where the answer is known (a planted precursor, a planted style shortcut); they say nothing about whether the real footage contains a precursor.

## Files
```
archA/cells/s00..s18_*.py      the notebook source (percent format). Edit these, not the .ipynb
archA/VAW_archA.ipynb          generated notebook (committed with outputs cleared)
archA/tools/build_notebook.py  cells -> notebook
archA/tests/run_nb.py          run every cell of a notebook (VAW_SMOKE=1: tiny sizes, CPU, synthetic worlds)
archA/tests/run_sel.py N ...   run the notebook with only the self-tests of sections N ... (faster to debug)
archA/tests/smoke_test.py      nbconvert smoke test
```
```
python archA/tools/build_notebook.py
VAW_SMOKE=1 python archA/tests/run_nb.py archA/VAW_archA.ipynb     # all self-tests, about 10-15 min on a laptop CPU
python archA/tests/run_sel.py 17                                  # only the S17 end-to-end chain (about 30 s)
```
Branch `archA`; the user pushes manually (Claude Code never pushes it).

## Sections
| S | content | needs |
|---|---|---|
| S0-S1 | setup, `CONFIG` (flat, uppercase), validation, smoke sizes, config hash | |
| S2 | synthetic worlds with a planted precursor and a planted style shortcut | |
| S3-S4 | manifest, splits, the only label reader, audit (what leads the data supports), step grid, horizon targets | Drive |
| S5 | tracking (YOLOv8n-pose + ByteTrack), step tables, identity stitching, the tiny gate | T4 |
| S6-S7 | frozen encoder (InternVideo2-1B, V-JEPA 2, X-CLIP fallback), window tokens, causal centring, style probe | T4 |
| S8-S9 | entity-relation encoder, future-latent predictor, top-k sparse autoencoder; additive readout, GRU, guard, alert policy | |
| S10 | Lead-Time AUC, calibration, bootstrap, baselines | |
| S11-S12 | training loop (resumable), stages 1-2, gate distillation | |
| S13 | offline discovery with the shuffled-onset control, motifs, concept probes, naming sheet | |
| S14 | readout training, calibration, false-alarm-budget threshold, `RiskPipeline` | |
| S15 | explanation cards and the six tests | |
| S16 | hyperparameter search, one-day encoder test, LoRA machinery, the four-condition rule | |
| S17 | `Run`: one method per stage, Drive caching, test-once guard | |
| S18-S20 | the real run cell by cell, HPO, encoder tests and **LoRA (extra GPU, marked in bold)** | |

## Results, report and where everything is stored
Everything lands on Drive under `<DRIVE_ROOT>/<RESULTS_DIR>/archA/<RUN_NAME>/` (architecture B uses `.../archB/<RUN_NAME>/`; the two never share a folder):
```
stages/<stage>.json        output of every stage (audit, stage 1, SAE health, gate, discovery, readout, threshold, test, faithfulness)
report.json, histories.json, manifest.csv, naming_sheet.csv, cards.json, human_check.csv, config.json
tokens/, centred_g*/, *.pt    per-video token caches and checkpoints (resumable)
per_video/<video_id>/      result.json (outcome, alerts, lead, cards), series.csv (R2/R5/R10, alert series, surprise, speed, guard), timeline.png
overall/                   report.html (single file, images embedded), metrics.json, tables/*.csv|.tex|.md, figures/*.png|.pdf, captions.md, per_video_summary.csv
```
`Run.stage_report()` (S18.9) builds `overall/` and `per_video/` from the single test pass and shows the tables and figures in the notebook. It reports, on the same clips and protocol for the model and every baseline: clip-level **ROC AUC, PR AUC, Lead-Time AUC** (with bootstrap 95% intervals), **precision, recall, F1, accuracy, balanced accuracy, false alarms per hour, mean lead** at the false-alarm-budget threshold (plus the validation-F1-optimal threshold as a supplementary row), step-level metrics and calibration for the 2 / 5 / 10 s horizons, per-category and women-focused slices, the discovery funnel and feature heatmap, explanation cards, the faithfulness tests, training curves, the data audit and the full configuration. The report states on its first line when it was produced on synthetic data.

## Things to know before the first real run
- `ALERT.FAR_PER_HOUR_BUDGET` is empty on purpose; `stage_threshold` refuses to run without it.
- `holdout_clips.txt` (ExtrAnom test clips): if missing, `stage_audit` writes a seeded 15% list and warns. Replace it with the team's list before training.
- ExtrAnom clips are short. The audit prints the supported leads; centring leans on the train-mean prior for clips shorter than `CENTRING.baseline_s`; leads that few clips support are not claimed.
- Normal footage: if the audit says it is thin, turn on `DATASETS["virat"]` (third source: the style probe and cross-source test are then mandatory).
- The gate is about 57 k parameters here (the design says about 100 k). It cannot compute pairwise relations (pooled embeddings); the pair head carries that part.
- Discovery p-values are analytic (stratified Mann-Whitney); bootstrap only gives intervals. Controls taken from positive clips' own earlier part make the test conservative.
- Real-model code (YOLO, InternVideo2 patch-grid extraction, LoRA on the real tower) is not unit-tested; the logic around it is, with fakes.
- Gender is never a model input. Women-focused slices are crime categories (ExtrAnom: Stalking, Harassment, Chain_Snatching, Kidnapping; UCF: Assault, Abuse, Robbery).

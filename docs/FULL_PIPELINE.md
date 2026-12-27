# Full pipeline (Phase II): `colabfullpipeline/`

One self-contained notebook, `colabfullpipeline/VAW_full_pipeline.ipynb`, built from `colabfullpipeline/cells/s*.py` (`tools/build_notebook.py`). Spec: `colabfullpipeline/SPEC.md`. How to run and what fits on Colab: `colabfullpipeline/README.md`.
**Status: one real run (2026-12-21) got through preprocessing and part of tracking; nothing has been trained or evaluated on real data. See `docs/STATUS_REPORT.md` section 11.**

## Architecture (spec module map to notebook sections)
| Spec | Section | What it does |
|---|---|---|
| setup, config | S0, S1 | pinned installs, seeds, version log; one `CONFIG` with validation and a hash |
| M1 | S2 | manifests for ExtrAnom / XD-Violence / UCF-Crime, audit table, missing-Normal warning |
| M2 | S3 | 30 fps, longest side 640, even sizes, 16 kHz audio; corrupt files recorded, not fatal |
| M3 | S4 | label tiers (A human/dataset, B signal+VLM agreement), horizon targets with masking and censoring |
| M8a/b, M9 | S5 | YOLO pose + ByteTrack/BoT-SORT + stitching + shot cuts, Algorithm 1 as the screening gate, objects, weapons (tiled + wrist crops), SegFormer, depth, audio, video-window encoders |
| M4 | S6 | causal step tensors: geometry, ground plane (metres), camera, pose relations, following, 13 signal blocks with availability masks, Algorithm 2 (depth-aware distance) |
| M5-M7 | S7, S8 | EDA with shortcut probes; baselines (style-only, length-only, Algorithm 1, rule gate, window GBM, per-block) |
| M10 | S9 | graph encoder (5 kinds), fusion with modality dropout, STRD memory (4 attention kinds), monotone horizon heads, aux 3-state head |
| M12 | S10 | 5 counterfactual generators, plausibility / repetition / attention losses, style adversary |
| M11 | S11 | training, early stopping, checkpoints, Optuna (TPE + median pruner, SQLite) |
| M13 | S12 | AUC / PR-AUC, **Lead-Time AUC**, mTTA, FA per hour, calibration (temperature, Platt, isotonic), gate recall, latency, cluster bootstrap, paired bootstrap, Holm |
| extra | S13-S16 | ablations, fairness slices, gender mask/flip, robustness, prior sensitivity, cross-dataset, shortcut verdict, streaming (Algorithm 3), alert video that ends before the act, export + model card, resumable driver |

## How to read results
* Headline = **LT-AUC** with a cluster-bootstrap CI, next to `AUC_0/2/5/10`. Chance level of LT-AUC is **not 0.5** when negatives are longer than the scored part of positives (S12 prints an example: random scores gave 0.35 to 0.39); compare against the baselines under the same protocol.
* Always read the baselines table first: `style_only`, `length_only`, `alg1_score`, `m9_rule_gate`, `window_gbm`. The verdict says "behaviour" only if the model beats `style_only` and `length_only` on the same-resolution subset with a paired-bootstrap CI above 0.
* Also printed: all-positive F1 (what "call everything violent" scores), balanced accuracy, false alarms per hour at the threshold chosen on **validation** for a false-alarm budget, ECE / Brier per horizon.
* Tier B (pseudo) onsets are train-only; test metrics use Tier A only. Best-of-HPO numbers are optimistic: the final numbers come from the refit and a single look at the test sets.

## Safeguards (spec section 12; conditions for lifting the old rules inside this folder)
1. No identity: no face recognition, no re-identification across cameras, no stored crops; track ids are per-clip integers.
2. `gender_dyad` is off by default; it is a body-level visible-presentation estimate (F-M / M-M / F-F / unknown below `conf_min`) and is never the only trigger. It stays in the final model only if it improves LT-AUC with a CI above 0, passes the subgroup audit and the mask / flip test (`gender_mask_flip_test`); otherwise the paper reports a negative result.
3. Emotion: posture / motion arousal descriptors only. `face_expr` is an ablation named "facial configuration" (facial movements do not reliably signal emotion).
4. Language models: Tier B onset proposals and an ablation caption block only; captions are scrubbed of violence / category / appearance / gender / age words.
5. Crime statistics: a threshold offset (`PRIOR_MODE`), evaluated by sensitivity analysis only; reporting biases must be stated in the paper.
6. Human in the loop; the model card lists intended use, non-use, limits and subgroup results.
7. No videos, crops or outputs in git; check each dataset licence before redistribution.

## Findings on the spec's "(verify)" items and inconsistencies
| Item | What was found |
|---|---|
| I2 missing Normal clips | Repo counts: 793 clips = 499 violent + 294 Normal; the paper has 1001 with 500 Normal, so about 206 Normal are missing. The S2 self-test reproduces this from the repo's counts; the audit prints it on real files. |
| InternVideo2 loadability (I4) | The HF repo holds only a raw gated checkpoint (no transformers code, no usage). A vision-tower-only loader via the official GitHub repo (clone + `pretrain_internvideo2_1b_patch14_224`, 4 frames, 224 px) is written but **never run**; falls back to V-JEPA 2 then X-CLIP and records why. |
| Weapon detector | No gun / knife weights exist in the repo; `WEAPON.weights=None` makes the block unavailable (never zero-filled). Datasets named in the spec (CCTV-Gun, ACF, YouTube-GDD, ...) were **not** downloaded or licence-checked. |
| Objects | The pose model finds only people, so objects (vehicles, bags, phones) come from a second COCO detector pass (deviation from the spec text). |
| XD-Violence label codes | `{A, B1 Fighting, B2 Shooting, B4 Riot, B5 Abuse, B6 CarAccident, G Explosion}` are assumed from the paper; **verify against the real file names** in the S2 audit. |
| Qwen2.5-VL on a T4 (O4) | Unverified. 3B fp16 (~7 GB) is probable, 7B 4-bit borderline; load errors skip Tier B and are logged. |
| ExtrAnom audio (O3), UCF-Crime audio | Unknown until `ffprobe` runs on the real files; audio is gated by `available` flags and modality dropout, never zero-filled. |
| STCH code (I14) | Not looked up; nothing depends on it. |
| I5 horizon nesting | `MONOTONE_HORIZONS=True` makes R2 <= R5 <= R10 by construction (cumulative non-negative hazard); the self-test asserts it, and calibration restores it with a running max. |
| I6 counterfactuals | Measured on a synthetic ramp: the proposal's single adjacent swap changes the input about 7 times less than reversing the window (S10 prints it). `cf_differs_frac` is logged in every run; if it is low the plausibility loss is not doing work. |
| Calibration | Temperature scaling (the spec default) cannot move the base rate; balanced training pushes quiet steps toward 0.5. The default is therefore `platt` (temperature + bias, fitted on validation only); `temperature` and `isotonic` remain selectable. |
| Labels vs time | Targets use the END of each step as decision time (a step's features use frames up to then); an earlier start-of-step convention leaked the onset and was fixed (tested by cutting future frames). |
| I9 notebook vs `src/` | The proven logic was copied, not imported; the in-notebook self-tests reproduce the synthetic-world checks. There is a drift risk if `src/` changes. |
| Extras caching | One pickle per clip (`_extras.pkl`) instead of separate npz files per modality. |

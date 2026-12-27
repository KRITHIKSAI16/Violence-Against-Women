# colabfullpipeline: forecasting violence onset (Phase II)

One self-contained notebook, `VAW_full_pipeline.ipynb`, implements spec sections S0 to S17 (`SPEC.md`). Every tunable value is in the `CONFIG` cell (S1).
The notebook is **built from** `cells/s*.py` by `python tools/build_notebook.py` (readable diffs); the `.ipynb` is the deliverable and is committed with outputs cleared.

## Status, stated plainly
* **Tested here (CPU, synthetic worlds with known answers):** config validation, manifest/audit logic, preprocessing fallbacks, label tiers and horizon targets, tracking stitching / gate / tiling / cut detection,
  geometry and pose features (approach-from-behind, following, contact, metres, camera pan), step tensors (causality), shortcut probes and baselines, the model (18 variants, monotone horizons, no future leak),
  all losses, training, early stopping, checkpoint reload, Lead-Time AUC and calibration (hand-computed answers), ablations, fairness slices, gender mask/flip test, robustness, streaming (identical to offline),
  the alert video that ends before the act, export + model card, and the driver glue with fake models.
* **Not run here (needs weights, a GPU or the datasets):** YOLO pose tracking, COCO / weapon detectors, SegFormer and Depth Anything, PANNs / AST, InternVideo2 / V-JEPA 2 / X-CLIP, Qwen2.5-VL, CLIP presentation estimator,
  real XD-Violence / UCF-Crime / ExtrAnom files, the 12 sample clips, ffmpeg. Their code is written; expect first-run fixes (a loader, a key name). **Preprocessing and part of tracking ran on real data on 2026-12-21; nothing has been trained on real data, so nothing here is a result.**

## How to run
1. Colab: Runtime > T4 GPU. Open the notebook, run S0 to S16 (they are self-tests, a few minutes, no data needed).
2. Data lives on the shared drive `VAW` (`DRIVE_ROOT=/content/drive/Shareddrives/VAW`): videos in `violence/` (the six ExtrAnom category folders directly inside it, Normal included, plus optional `holdout_clips.txt`, optional `xd_violence/`).
   `violence/ucf_crime/` is already there (`AUTO_DOWNLOAD_UCF=True` would fetch it from Kaggle).
   Start times: `VAW_results/FYP_Annotations.csv` and UCF-Crime's own annotation file are read automatically. **To add more**, put any csv / xlsx with a video-name and a start-time (seconds) column in
   `VAW_results/phase2_known_onsets/labels/`. Bad rows are printed, not guessed. Add only times a person checked.
3. In S17 set `CHECK_DATA = True` first (no GPU): it prints every clip and start time that would be used. If the list is right, set `RUN_FULL = True` (or `VAW_RUN=1`) on a T4 GPU. Every per-clip output is cached on Drive and skipped on rerun: a dropped session resumes where it stopped.
4. Smoke test: `python tests/smoke_test.py data/sample` (nbconvert, CPU, <10 min budget; pass no argument to run only the self-tests).
5. Results: `VAW/VAW_results/phase2_known_onsets/runs/<RUN_NAME>/` (`config.json`, `config.hash`, `metrics.json`, `tables/*.csv`, `figures/*.png`, `MODEL_CARD.md`, `ckpt/`).

## Rules on the shared drive
The notebook refuses to write into the data folder, an earlier run's folder, or any non-empty folder it did not create, and it refuses a `RUN_NAME` that already has results. Use a new `RUN_NAME` per experiment;
use a new `RESULTS_DIR` when you change perception settings or blocks. The older `VAW_full_pipeline_fixed.ipynb` in the repo root does **not** have these protections: do not run it.

## Drive layout
```
VAW/ violence/ <6 category folders>/  ucf_crime/  [xd_violence/]  [holdout_clips.txt]      <- inputs (read only)
     VAW_results/pipelinerunfull/   earlier run: read only (its clean videos and tracks are reused)
     VAW_results/phase2_known_onsets/   the ONLY folder this notebook writes: clean/{videos,audio_16k}/   labels/
          cache/perception/<ds>/<clip>_tracks.npz, <clip>_extras.pkl   cache/features/<ds>/<clip>_steps.npz
          runs/<RUN_NAME>/...   hpo.db   work/
```
(extras are one pickle per clip instead of the spec's separate npz files: objects, weapons, depth, scene, audio and video embeddings together.)

## What runs on Colab free (T4, about 12 h session, ~15 GB VRAM, ~80 GB disk) and what does not
| Part | Colab T4 | Notes |
|---|---|---|
| S0 to S16 self-tests, all metrics, losses, training, HPO on cached tensors, ablations, export | **yes** | seconds to minutes; the model is small. Optuna study lives in SQLite on Drive, so it resumes across sessions. |
| ffmpeg re-encode, cv2 tracking helpers, camera motion, Algorithm 1 gate | **yes** (CPU) | ffmpeg is preinstalled on Colab. |
| YOLOv8-pose + ByteTrack / BoT-SORT over the data | **yes, but long** | `yolov8n/s-pose` fast; use `MAX_VIDEOS` subsets and run over several sessions (resumable). `m`-pose at imgsz 1280 is slow. |
| COCO objects, SegFormer-B0, Depth Anything V2 Small, PANNs CNN14 / AST | **yes** | run on gated frames only. |
| Video-window encoder: **X-CLIP base**, **V-JEPA 2 ViT-L** | **yes** | V-JEPA 2 is heavier; X-CLIP is the safe default. |
| Video-window encoder: **InternVideo2-1B** (vision tower, fp32 ~4 GB weights) | **borderline** | loads in the official repo's code on a 15 GB T4 in principle (4 frames, 224 px), but needs the **gated** checkpoint (accept terms, set `HF_TOKEN`), the cloned GitHub repo and `einops timm`; untested. If it fails to load, the chain falls back to V-JEPA 2 then X-CLIP and records why. The 6B model is out of scope on a T4. |
| Tier B labels with **Qwen2.5-VL-3B fp16** | **probably** | ~7 GB weights; images are 448x336 at 1 fps, max 24 per query. Verify memory (open item O4). |
| Tier B with **Qwen2.5-VL-7B 4-bit** | **borderline** | needs `bitsandbytes` (Linux GPU) and ~6 GB; slower. |
| Weapon detector | **needs your weights** | there is no gun / knife model in the repo. Fine-tune YOLOv8s on CCTV-Gun / ACF / YouTube-GDD (check licences), set `WEAPON.weights`. Until then the block is unavailable (it is never zero-filled). Training itself fits a T4. |
| CLIP presentation estimator (`gender_dyad`, off by default) | yes | see the safeguards in `docs/FULL_PIPELINE.md`. |
| Whole-dataset perception for XD-Violence (217 h) + UCF-Crime (128 h) | **no** (not in one session) | use the `MAX_VIDEOS` caps (defaults 600 / 600), or run the same notebook in Jupyter on a GPU box; disk (raw + clean + caches) is the limit on free Colab, so delete raw after caching. |
| InternVideo2-6B, full-resolution (1280) pose on all data, large HPO (hundreds of trials with the 5 seeds each) | **no** | run in Jupyter on a bigger GPU (24 GB+); the code is identical, only `CONFIG` changes. |

Runtime budget (rough, to be measured with `profile_blocks` in S5 on your first GPU run): self-tests ~5 min; perception ~ real-time or faster with `yolov8n-pose` at 10 fps on gated frames; training on cached tensors: minutes per model; a 100-trial HPO: tens of minutes to a few hours.

## Honest limits to keep in mind
* Normal clips in the Drive copy of ExtrAnom are ~206 short of the paper's 500 (S2 audit prints it); Normal is a different source, so **style-only and length-only baselines are printed beside every model** and the verdict only claims "behaviour" if the model beats both on same-resolution clips with a CI above 0.
* Chance level of Lead-Time AUC is **not** 0.5 when negatives are longer than the pre-onset part of positives (positives are scored only before the onset): compare with the baselines under the same protocol.
* Tier B (pseudo) onsets are train-only; every headline number is on Tier A. Best-of-HPO numbers are optimistic: use the refit in E13.
* Gender, face-expression, caption and crime-prior blocks are OFF by default and ablated; see `docs/FULL_PIPELINE.md` for the safeguards.

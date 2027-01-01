# Decisions log, Phase II architectures A and B

Answers given by the project owner (session of 2026-12-31) and what follows from them. Open items at the end.

| # | Decision | Consequence |
|---|---|---|
| D1 | One branch and one folder per architecture: `archA` (folder `archA/`) and `archB` (folder `archB/`). The Colab files, docs and everything else are updated with each. | `archB` is created from `archA` and reuses A's cells (its builder concatenates `archA/cells` and `archB/cells`, so the B notebook is self-contained). |
| D2 | Everything must be checkable inside the Colab notebook, with hyperparameters tunable and everything in one place; same style as `colabfullpipeline`. (Replaced an earlier plan of a `vaw2/` Python package, which was deleted.) | Flat `CONFIG`, self-tests on synthetic worlds, "BEFORE RUNNING THIS CELL" bold markdown, Drive caching and resume. The design document's "code blueprint" (package + scripts) is not followed literally. |
| D3 | ExtrAnom clips look too short (23 non-Normal clips in the local sample: median 9.4 s, 4 of 23 at least 20 s, 1 of 23 at least 60 s). | The S3 audit counts positives with at least 2 / 5 / 10 / 20 / 30 / 45 / 60 s before the onset; B's supported-lead table limits claims to supported leads; centring leans on the train-mean prior for short clips; the 10 s pad and 20 s control gap are checked against clip length. Re-run the audit on the full set. |
| D4 | Use VIRAT for Normal clips if needed. | `DATASETS["virat"]`; the audit prints a recommendation when Normal footage is thin in a resolution bucket; VIRAT is a third source, so the style probe and the cross-source test are mandatory when it is used. |
| D5 | Scope: full A + B + LoRA + learned gate. | All milestones are in the notebooks. Paper-critical first: audit, style control and baselines, predictor, discovery with negative control, additive readout, false-alarm budget. |
| D6 | Compute: free Colab T4; InternVideo2-1B is known to load; a rented GPU is available for LoRA. | Cells that need the rented GPU carry bold markdown "EXTRA GPU NEEDED, DO NOT RUN ON THE FREE T4" (S20.2) and are gated by `LORA_RUN` / `VAW_LORA=1`. Everything else is T4-safe. |
| D7 | Data lives on Google Drive only (shared drive "VAW": `violence/` in, `VAW_results/` out). | Notebooks read and write Drive; laptops run only synthetic worlds. |
| D8 | Repo rules still apply: never push `archA` / `archB` (the user pushes), never commit data / outputs / secrets, notebooks committed with outputs cleared. | `CLAUDE.md` scopes its Phase II exemptions to `colabfullpipeline/`, `archA/`, `archB/`. |
| D9 | Every stage output is stored on Drive; per-video results in `per_video/`, overall results in a separate `overall/` folder, shown in the notebook as well; one single-file HTML report covers prediction and explainability; precision, recall, F1, accuracy, Lead-Time AUC and ROC AUC with the essential graphs; architectures A and B use separate folders (`archA/`, `archB/` under `RESULTS_DIR`). | `S17b` report engine shared by A and B; `stage_report()` in each run object; `compare_runs`. F1 and accuracy are reported at the false-alarm-budget threshold (never chosen by F1) next to balanced accuracy and the all-positive F1. |

## Open items (need a person)
1. **`ALERT.FAR_PER_HOUR_BUDGET`**: false alarms per hour, per camera. No default; the threshold stage refuses to run without it.
2. **ExtrAnom holdout list** (`holdout_clips.txt`): DECIDED 2027-01-01, there is no team list. The notebook writes a seeded 15% of each category on the first audit and reuses that file; do not edit it after the first training run.
3. **Feature namers**: two people, blind to statistics, for the naming sheet (and two raters for the 50-alert human check).
4. **Tier B onsets** (`labels/tierB_onsets.csv`) for UCF categories without human onsets; never derived from this model's surprise.
5. **Review II date and reviewers** (the design document says March 2027).
6. Whether to adopt LoRA: decided by the four-condition rule on two finished runs (S20.3), not by preference.

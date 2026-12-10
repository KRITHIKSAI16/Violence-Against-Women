# VAW colabfullpipeline: research plan and Claude Code handoff spec

Project: "Video Context Understanding: Predicting and Preventing Violence" (SSN CSE, Review Report I, Dr. Anusha Jayasimhan).
Written 2026-12-09. Audience: Claude Code, working in a clone of `KRITHIKSAI16/Violence-Against-Women`, plus the team.
Status of claims: everything marked **(verified)** was checked against a source on 2026-12-09 (list in section 15). Everything marked **(verify)** must be checked at build time. Nothing here is a result; no experiment has been run.

---

## 0. What Claude Code must do (read this first)

1. Read, in this order: `CLAUDE.md`, `docs/STATUS_REPORT.md`, `PROJECT_BRIEF.md`, `STATE.md`, `docs/ARCHITECTURE.md`, `docs/CURATED.md`, `docs/CLASSIFY.md`, then this file.
2. Create a new folder **`colabfullpipeline/`** at the repo root containing:
   - `VAW_full_pipeline.ipynb`: ONE self-contained notebook. All code lives inside it (no `from src...` imports). Every tunable value sits in one `CONFIG` cell (section 10) so the team can change values and rerun experiments.
   - `README.md` (how to run, Drive layout, runtime budget), `requirements.txt` (pinned), `SPEC.md` (a copy of this file).
   - `tools/build_notebook.py` (optional): a script that assembles the `.ipynb` from per-section `.py` cell files so diffs stay readable. The notebook is the deliverable.
   - `tests/` : a smoke test that runs the notebook end to end on the 12 local sample clips with `SMOKE=True` (nbconvert execute, CPU, under 10 minutes).
3. Update the repo docs and rules (section 11). The repo rules currently forbid gender inference, language models and Phase II; the owners have decided to lift them under the safeguards in section 12. Edit `CLAUDE.md` so it says so, scoped to `colabfullpipeline/`.
4. **Do not `git push`.** Commit on a branch named `colabfullpipeline`, small commits, message prefix with module names. The user pushes manually. End commit messages with the attribution lines the harness gives you.
5. Build in stages (sections S0 to S15 of section 10), one section at a time. After each section run its self-test cell, show real output, and look at rendered frames before moving on. Do not tune anything to the 12 sample clips.
6. Report honestly: every table also shows the style-only and length-only baselines, the all-positive F1, and confidence intervals.

---

## 1. Where the project stands, and inconsistencies found

### 1.1 Sources compared
- Review Report I (the proposal): 4 stages, modules M1 to M13, horizons t+2/5/10 s, Lead-Time AUC, datasets UCF-Crime, RWF-2000, XD-Violence.
- Repo (commit 15a6e37, 2026-10-08): Phase I done on **ExtrAnom** (793 clips): M1, M2, M8a, M8b, M9, a deep context layer (`src/context`), a curated flow (`src/curated`, colab2), two classifiers (`src/classtrim`, `src/classfull`), a window model scaffold (`src/phase`, gradient boosting, 3 states), 178 tests, notebooks `colab/01..12`.
- ExtrAnom paper (arXiv 2605.25806, v2 05 Jun 2026) **(verified)**.

### 1.2 Inconsistencies and what to do about each
| # | Finding | Decision |
|---|---|---|
| I1 | Proposal M1 names UCF-Crime, RWF-2000, XD-Violence. Repo uses ExtrAnom. | Final data = ExtrAnom + XD-Violence + UCF-Crime. RWF-2000 is dropped from the pipeline (5 s fight/no-fight clips, no lead-up, so no horizon labels). Edit the paper and Review Report II to say so, or keep RWF-2000 as an optional sanity benchmark behind `USE_RWF=False`. |
| I2 | ExtrAnom paper lists 1001 videos, 500 normal; stalking 3.9%, chain snatching 17.6%, kidnapping 7.3%, assassination 2.3%, harassment 18.9% **(verified)**. Repo has 793: Stalking 39, Harassment 188, Chain 176, Kidnapping 73, Assassination 23 = 499 violent (matches the paper's percentages), Normal 294. | All violent clips are present; **about 206 Normal clips are missing from the Drive copy**. Ask the dataset owners / re-download. Until fixed, the Normal class is a different-source minority and the Normal/violent ratio is 37/63 instead of 50/50. Put this in `AUDIT` output. |
| I3 | Repo finding: style alone (resolution, fps, camera motion, brightness) separates Normal from violent with AUC 0.988 on clips with a pair; behavior features are at chance (0.49) on static-camera clips; labels are the clip category, not per-second. | The new pipeline must control for this: style/length baselines everywhere, style-matched Normal subsets, optional gradient-reversal style adversary, and cross-dataset tests. |
| I4 | Proposal Algorithm 3 line 9: `v_t <- InternVideo2(f_t)` per frame. InternVideo2 is a clip model, and the repo found its Hub page documents no usage and fell back to X-CLIP. | Video features come from short windows (default 1.6 s), via a fallback chain InternVideo2-1B (if loadable) -> V-JEPA 2 -> X-CLIP. Heavy 6B model is out of scope on a T4. |
| I5 | Proposal horizons are nested events (violence begins within 2 s implies within 5 s implies within 10 s), but Algorithm 3 uses three independent sigmoid heads. | Add `MONOTONE_HORIZONS` option: predict non-negative hazard increments so R2 <= R5 <= R10 by construction. Report violation rate when off. |
| I6 | Algorithm 4 counterfactual = swap two adjacent graphs. On near-static sequences the swap changes nothing, so the margin loss is ~0 and teaches nothing. L_rep (penalise flat predictions inside the labelled window) can reward oscillation. | Make the counterfactual generator and L_rep form switchable (section 7.4) and ablate them. Report the fraction of counterfactuals that actually differ from the real sequence. |
| I7 | Proposal evaluation lists Accuracy/Precision/Recall/F1. Repo showed F1 0.77 equals "predict all positive". | Report balanced accuracy, PR-AUC, ROC-AUC, Lead-Time AUC, mTTA, false alarms per hour, and always print the all-positive F1. |
| I8 | Repo rules: no gender/age/identity inference, no language model, no Phase II. Proposal G3 argues the opposite (gender-aware context). User decision 2026-12-09: lift with safeguards. | Section 12. Update `CLAUDE.md` scoped to this folder. |
| I9 | The user wants all code in the notebook; repo rule says notebooks hold only cells that call `src/`. | Deliberate deviation for this folder. Risk: logic drift versus `src/`. Mitigation: copy proven logic from `src/` (tracking, stitching, ground plane, contact, following) and add notebook self-tests that reproduce the repo's synthetic-world tests. |
| I10 | Proposal timeline puts M10 to M13 in Dec 2026 to Mar 2027. Many ExtrAnom clips are shorter than 10 s lead, so the t+10 s horizon has little supervision there. | Per-horizon label masking (section 4.4); t+10 s is trained mainly from XD-Violence/UCF-Crime clips. |
| I11 | Proposal calls UCF-Crime annotations "after the act". Verified: UCF-Crime has temporal annotations only for the 140 anomalous test videos (training is weak video-level) and XD-Violence gives frame labels only for its test set (800 videos, 500 violent) **(verified)**. A 2024 study also reports that these test annotations often do not label the lead-up frames as anomalous **(verified)**. | That is useful: annotated start ~ act start, which is what the lead-time label needs. But training-set onsets must come from Tier B (section 4.3). |
| I12 | XD-Violence classes: Abuse, Car Accident, Explosion, Fighting, Riot, Shooting **(verified)**. Car accidents and explosions are not interpersonal violence. | `POSITIVE_CLASSES` config: XD = Abuse, Fighting, Riot, Shooting; UCF = Abuse, Assault, Fighting, Robbery, Shooting. Others become "other anomaly" and are excluded from positives (kept as hard negatives in an ablation). |
| I13 | The repo already has a held-out list, `configs/holdout_clips.txt`. | Reuse it for ExtrAnom; add the XD-Violence and UCF-Crime official test lists as holdout. |
| I14 | STCH (CVPR 2026) is the closest prior system. Verified: it is a streaming causal-hypergraph module for VLM crime anticipation with a 73K-sample dataset (STCRC); a paper-notes page lists no public code **(verified; code status verify)**. | Do not depend on STCH weights. Implement own depth-aware graph (Algorithm 2). Cite STCH as concurrent work. |

---

## 2. Decisions recorded from the Q&A (2026-12-09)

| Question | Answer |
|---|---|
| Rules vs new metrics | Lift rules, with safeguards (gender/emotion switchable, ablated, fairness-audited). |
| Datasets | ExtrAnom + XD-Violence + UCF-Crime. |
| Onset labels | Tier A (human / dataset-provided) wherever available; Tier B (VLM + signal pseudo-labels) where A is not. |
| Compute | Colab free T4, single notebook, lightweight models only. |

Open items that still need an answer from the team (the notebook will carry safe defaults):
- **O1.** Stalking and Harassment have no "act" in many clips. Default: they count as pre-violence context positives (clip-level), but get **no horizon labels** unless colab2 gave a human T. Confirm.
- **O2.** Missing ~206 Normal clips (I2).
- **O3.** Does any ExtrAnom clip carry an audio track? Unknown until the S2 audit runs (`ffprobe`). Audio features may exist only for XD-Violence.
- **O4.** Compute for Tier B: Qwen2.5-VL-3B fp16 or 7B 4-bit on a T4 **(verify memory)**.

---

## 3. Research framing (what the work is trying to show)

Goal: forecast violence onset before physical contact, with calibrated multi-horizon risk, from tracked-person interaction geometry, scene context and (where available) audio and object cues; evaluate with a lead-time-aware metric.

### 3.1 Research questions, hypotheses, tests
| RQ | Maps to | Hypothesis | Experiment | Success criterion |
|---|---|---|---|---|
| RQ1 | RO1, G2 | Counterfactual plausibility training lowers false alarms at fixed recall. | lambda1 in {0 ... 1}; generator type; with/without L_rep. | False alarms per hour at recall 0.8 drops, 95% CI excludes 0 (paired bootstrap over clips). |
| RQ2 | RO2, G4 | Lead-Time AUC ranks models differently from plain AUC. | Rank correlation (Spearman) between AUC and LT-AUC over all HPO trials; matched-AUC pairs with different LT-AUC. | Correlation < 1 with visible rank swaps; show an example. |
| RQ3 | RO3 | Adaptive attention supervised on pre-violence windows beats uniform attention. | Attention type x gamma_pre. | LT-AUC gain with CI > 0. |
| RQ4 | PO1, G3 | Non-violent context signals add forecasting value. | Add-one and drop-one block ablations; grouped permutation importance. | Block kept only if LT-AUC gain CI > 0. |
| RQ5 | PO4 | The screening gate saves compute with small recall loss. | Gate on/off; sweep tau_interaction. | Frames processed vs onset-recall curve; report latency. |
| RQ6 | PO3 | Long memory helps slow patterns (following, stalking). | memory window sweep, per category. | Gain on Stalking/Harassment vs 10 s memory. |
| RQ7 | Algorithm 2, G3 | Depth-corrected 3D proximity beats 2D. | 2D vs DAIR distance in the graph. | AUC / LT-AUC gain; depth-order agreement reported (repo measured 0.65). |
| RQ8 | rigor | Reported gains survive source shortcuts. | Style/length baselines, same-resolution subsets, cross-dataset transfer. | Model beats style baseline on matched subsets. |
| RQ9 | ethics | Gender channel does not create unequal error rates or become the main trigger. | Subgroup audit; mask/swap counterfactual test. | Error-rate gaps reported with CIs; gender-masked model within CI of unmasked, else drop the feature. |
| RQ10 | deployment | Probabilities are calibrated and operating points are stable. | ECE, reliability curves, temperature scaling on val only. | ECE reported per horizon and dataset. |

### 3.2 Honest framing to carry into the paper
- The repo's Phase I result is negative for simple geometry (chance on static-camera clips). Phase II is the learned model; it may also fail. A well-controlled negative or partial result is acceptable and must be reported as such.
- Clinical stalking literature (Meloy 2002; a prospective study) reports that approach behaviours were less useful than prior violence and threats for predicting violence **(verified)**. Visual precursors are a weak signal in that literature; the paper should say video forecasting tests a narrower question than risk assessment.
- Persistence and escalation in frequency/severity are named indicators in a stalking-homicide study **(verified)**, which supports the persistence and escalation features in section 5.

---

## 4. Data plan

### 4.1 Roles
| Dataset | Size (verified) | Role | Audio | Labels available |
|---|---|---|---|---|
| ExtrAnom | 1001 videos in paper (500 normal); repo has 793 | Primary, VAW-specific. 5 categories + Normal. Low-res CCTV. | unknown (O3) | Category folder; human onset T for hand-picked colab2 clips (Tier A); paper also ships 1 human + 3 LLM text descriptions per video (do not feed into features: leakage). |
| XD-Violence | 4754 untrimmed videos, 217 h; train 3954, test 800 (500 violent, 300 non-violent) | Audio-visual features, long untrimmed video, frame-level test labels. | yes | Video-level train; frame-level test. |
| UCF-Crime | 1900 videos, 128 h; train 800 normal + 810 anomalous; test 150 normal + 140 anomalous | Real CCTV, temporal annotations for the test set. | mostly absent (verify) | Video-level train; temporal test. |

Use the Kaggle mirror `minhajuddinmeraj/anomalydetectiondatasetucf` for UCF-Crime (repo memory: the odins0n mirror has no video files). The repo logged this; re-verify file counts in the audit.

### 4.2 Splits (no leakage)
- Unit of splitting = video. Near-duplicate groups by 64-bit frame hash stay in one fold (reuse repo `edgecases.py` idea).
- Final test sets, never touched during HPO: XD-Violence official test (800), UCF-Crime official test (290), ExtrAnom `configs/holdout_clips.txt`.
- Development: repeated stratified grouped K-fold (5 x 3) inside each dataset's training portion.
- Cross-dataset: train on A, test on B, for all ordered pairs; report separately.
- Tier A evaluation only. Tier B labels never appear in any test metric.

### 4.3 Label tiers (user decision: A where available, else B)
| Tier | Source | Used for | Weight in loss |
|---|---|---|---|
| A1 | ExtrAnom colab2 human start times T | train/val/test | 1.0 |
| A2 | UCF-Crime test temporal annotations; XD-Violence test frame labels | test (and optionally fold into training in an ablation, never the same videos in both) | 1.0 |
| A3 | Team annotation sheets (repo `report/benchmark`) | test / audit | 1.0 |
| B | Pseudo-onsets for XD/UCF **training** videos and any ExtrAnom clip without T | train only | `W_TIER_B` (default 0.5) |

Tier B recipe (reuse and extend `src/label/vlm_propose.py`; each step is a config switch):
1. Candidate onset from a signal: peak of a zero-shot violence-prompt margin on window features, or change-point on motion/audio energy.
2. VLM check: sample 1 fps frames in a +-10 s window; ask when physical violence first begins; use `Qwen2.5-VL-3B` fp16 or 7B 4-bit **(verify T4 memory)**.
3. Accept only if signal and VLM agree within `TIERB_AGREE_S` (default 1.5 s). Store `source`, `confidence`, `agree_s`.
4. Report A-only vs A+B training in every headline table (RQ ablation) so Tier B noise is visible.
Repo rank rule stays: human > vlm > rule.

### 4.4 Horizon label construction
Given onset `T_e` (seconds) and clip end `T_end`, step `STEP_S` (default 0.5 s):
- `y_h(t) = 1` if `t < T_e <= t + h`; `0` if `T_e > t + h` or no onset; **masked** (excluded from loss) for `t >= T_e` (violence already started) and for horizons where `t + h > T_end` and no onset has been seen (censored).
- Horizons `HORIZONS = [2, 5, 10]`; optional extras `[1, 3, 7]` for finer lead-time curves.
- Three-state window target (background / buildup / act) from `src/phase/labels.py` is kept for the baseline and for L_task auxiliary head.
- Normal clips: all `y_h = 0` over the whole clip.
- Stalking/Harassment without T: no horizon labels (O1); used for clip-level and context analyses only.

---

## 5. Signals ("metrics") to track: existing and new non-violent ones

Every block is a switch in `CONFIG["BLOCKS"]`. Each block outputs per-frame (or per-step) features plus an `available` flag, so missing modalities are handled by masking and modality dropout, never by zero-filling silently.

### 5.1 Already in the repo (port into the notebook)
| Block | Signals | Source in repo |
|---|---|---|
| `track_pose` | YOLOv8-Pose, ByteTrack (conf 0.1), identity stitching, 17 keypoints | `src/assm/track_poses.py` |
| `alg1` | score_ij = w1/d + w2 v + w3 b (body-height units) | `src/assm/interaction.py` |
| `ground_meters` | body height -> approx metres (1.7 m prior, 60 deg FOV), Hall zones | `src/context/ground.py` |
| `camera` | camera motion flag | `src/context/camera.py` |
| `pose_rel` | facing, contact, reach, looking back | `src/context/pose_features.py` |
| `follow` | lagged-path following | `src/context/follow.py` |
| `scene` | SegFormer layout, doors, place type, low light, isolated fraction; Depth Anything V2 Small | `src/context/scene.py` |
| `graph_episodes` | approach-from-behind, pinned, blocking-door, etc. | `src/context/graph.py` |

### 5.2 New signals requested and recommended
| Block | Signals | Model (T4-feasible) | Available on | Main caveats |
|---|---|---|---|---|
| `weapon` | gun / knife / blunt object present, confidence, held-by track id (nearest wrist), distance to other person | YOLOv8s fine-tuned on gun/knife data; **tiled inference** and **wrist-conditioned crops** | all video | Weapons are a few pixels at 320x240 CCTV (CCTV-Gun benchmark reports this) **(verified)**; tiling helps on small weapons (ACF dataset) **(verified)**; pose-conditioned detection helps (cited in YouTube-GDD) **(verified)**. Check each dataset's licence and availability **(verify)**: CCTV-Gun, ACF, YouTube-GDD, Frontoni et al. 2024 indoor set, and a 2026 Indian-scene gun/knife/blunt set (arXiv 2606.05708). Weapon presence is a late signal: expect it to help short horizons more than t+10 s. |
| `vehicle_obj` | motorbike/car/person proximity and closing speed, vehicle stopped near person, door/vehicle contact, handbag/backpack/phone near hands (snatching) | COCO classes from the same YOLO pass | all video | Strongly relevant to ExtrAnom's Chain_Snatching (bikes) and Kidnapping (cars); cheap, no extra model. |
| `audio` | AudioSet tags (scream, shout, yell, gunshot, glass break, crying), loudness, spectral flux, speech presence, 1 s hop | PANNs CNN14 (AudioSet mAP 0.431) **(verified)** or BEATs-iter3 (AS-2M mAP 48.0) **(verified)**; optional fine-tune on MIVIA Audio Events (glass, gunshot, scream) **(verified)** | XD-Violence for sure; others after audit (O3) | Movie audio is staged (domain gap). Use `audio_available` flag and modality dropout so the model does not learn "has audio = XD-Violence". |
| `gender_dyad` | pair composition in {F-M, M-M, F-F, unknown} with confidence; per-person perceived-presentation score | Body-level pedestrian attribute model (PA-100K style, 26 attributes incl. gender) **(verified dataset)**, face model only as ablation | all video | See section 12. Low resolution, blur, low light, viewpoint make PAR "still unsolved" **(verified)**. Output "unknown" below a confidence threshold. Never an identity. |
| `arousal_pose` | arm-raise, fist/strike proxy (wrist speed, jerk), kick proxy, sudden start/stop, withdrawal/flinch of target, crouching | From keypoints (no new model) | all video | Replaces face "emotion". Behaviour descriptor, not an emotion claim. |
| `face_expr` (ablation only) | coarse facial-configuration class per face >= `FACE_MIN_PX` | small FER model (verify licence) | rare in CCTV | Facial movements do not reliably map to emotion (Barrett et al. 2019) **(verified)**. Name the output "facial configuration", never "emotion". Off by default. |
| `isolation_crowd` | person count, density, distance of the pair to nearest other person (isolation index), bystander count within r | tracker output | all video | Operationalises the proposal's "crowd-isolation" variable. |
| `time_light` | low-light flag, median brightness, IR flag, estimated time-of-day bin from brightness only | existing + simple stats | all video | Real clock time is unknown for public datasets; only a proxy. |
| `target_reaction` | target's path deviation, speed change, looking back, evasive turn, pause | from tracks | all video | Proposal PO1 "isolated / followed" needs the victim's reaction, not just the aggressor's motion. |
| `persistence_escalation` | duration within zone r, number of re-approaches, rate of closing-speed increase, escalation slope over last 10/30/60 s | derived from tracks | all video | Persistence and escalation named as risk indicators **(verified, homicide study)**. |
| `group_size` | number of people converging on one target; target occlusion by others | tracks | all video | Kidnapping / gang scenarios. |
| `crime_prior` | log-odds offset by (location cell, hour bin) from official statistics | table lookup, **not learned** | deployment only | See 5.3. |
| `text_caption` (ablation only) | VLM caption of the last N seconds, converted to numbers | Qwen-VL | all video | Language-model layer; switchable, ablated; captions must not contain violence/category words (repo leakage rules). |

### 5.3 Location-based crime statistics: what is and is not possible
- None of the three datasets carries geotags or clock times, so a model **cannot learn** the effect of "district crime rate" or "hour of day" from them. Claiming otherwise would be unsupported.
- What can be done honestly: treat official statistics as a **deployment-time prior** that shifts the alert threshold (a log-odds offset added to the risk logit, or a threshold multiplier), and evaluate it by **sensitivity analysis** (how alert rate and lead time change under low/medium/high prior), not by accuracy gains.
- Sources: India's NCRB "Crime in India" district tables (crimes against women per 100,000 women); a Frontiers in Public Health 2024 study estimated district-level relative risks from NCRB data **(verified)**; a Mendeley compilation of NCRB 2001 to 2022 exists **(verified)**. Limits to state in the paper: only reported crimes are counted, underreporting is typical for crimes against women **(verified)**, and stalking entered the statistics only after the February 2013 law change **(verified)**.
- Optional environmental priors (candidates, verify): OpenStreetMap street lighting and POI density, per-camera hour-of-day patterns once real deployment data exist.
- Implementation: `PRIOR_MODE in {"off","low","medium","high","table"}`; `table` reads a CSV `district,hour_bin,rate_per_100k` the user supplies.

### 5.4 Metrics about the signals themselves (do not skip)
- Per-block detector quality on a small annotated set (weapon precision/recall by size bucket; audio tag AP on MIVIA; gender attribute accuracy by resolution/brightness bucket; track ID switches).
- Missingness rate per block and per dataset (reported in EDA).
- Per-feature separation controlling for style (repo's static-camera and same-resolution views).

---

## 6. Architecture of the full pipeline (module map)

| Proposal module | Notebook section | What it does |
|---|---|---|
| M1 | S2 | Acquire/consolidate ExtrAnom, XD-Violence, UCF-Crime; manifest; audit (audio stream, fps, resolution, duration, duplicates). |
| M2 | S3 | Re-encode to 30 fps, longest side 640, keep aspect, handle corrupt/AV1; separate audio to 16 kHz mono. |
| M3 | S4 | Label tiers, onset table, horizon targets, pre-violence windows, matched negatives. |
| M8a / M8b / M9 | S5 / S6 | Perception cache (pose, tracks, objects, weapons, depth gated, layout, audio, window video embeddings); Algorithm 1; selective activation. |
| M4 | S6 | Feature tensors per step: node features, pair edge features, context vector; cached to Drive. |
| M5 | S7 | EDA with shortcut probes. |
| M6 / M7 | S8 | Baselines: Algorithm-1 score, rule gate, window gradient boosting, per-block classifiers, style-only, length-only. |
| M10 | S9 | Sequence model: graph encoder + fusion + STRD memory + horizon heads; Algorithm 2 (DAIR) inside graph construction. |
| M12 | S10 | Counterfactual generators and plausibility/repetition losses. |
| M11 | S11 | Training loop and hyperparameter optimisation (Optuna, SQLite on Drive). |
| M13 | S12 | Evaluation: AUC, PR-AUC, Lead-Time AUC, mTTA, FA/h, calibration, latency. |
| extra | S13 to S15 | Ablations, fairness and robustness, streaming demo (Algorithm 3), export. |

### 6.1 Streaming time base
- Perception at `PERCEPTION_FPS` (default 10) from the 30 fps clean video.
- One memory step every `STEP_S` (default 0.5 s); each step aggregates the last `STEP_S` of perception.
- Video-window embedding every `VIDEO_WIN_S` (default 1.6 s, 8 frames), cached.
- Audio tags every 1 s with 1 s windows.
- Memory window `MEMORY_S` default 60 s (swept 10 to 180). Effective memory is limited by clip length; short clips are padded and masked.

### 6.2 Screening gate (PO4)
Algorithm 1 gate with ByteTrack on every frame; heavy blocks (depth, weapon tiling, video encoder, VLM) run only on triggered segments plus `GATE_PAD_S` context. Report frames processed and onset recall missed by the gate (an onset the gate never triggers on is unrecoverable: this is the key cost of PO4).

### 6.3 Graph and fusion (Algorithm 2 and 3)
- Node = tracked person: bbox centroid, height-in-metres, speed, heading, pose-derived arousal features, weapon-held flag, perceived-presentation score (if enabled), `track_conf`.
- Edge (i,j) weight from Algorithm 2: depth-corrected distance `d3D` (normalised pixel+depth space), closing speed v, blocking b, following lag/persistence, facing, reach, contact, zone (Hall), re-weighted `w'1/d3D + w'2 v + w'3 b` and thresholded at `tau_link`.
- Graph encoder options: `mlp_pool` (strongest simple baseline), `gcn`, `gat`, `graphsage`, `edge_mlp`; output `g_t` of size `GRAPH_DIM`.
- Fusion: `z_t = LayerNorm(W_f [g_t; v_t; a_t; o_t; c_t] + b_f)` with per-block projection and modality dropout (`MODALITY_DROPOUT`). Blocks: graph g, video v, audio a, objects/weapons o, context c.
- Pair selection: keep top-K pairs per step by Algorithm 1 score (`TOPK_PAIRS`), or a learned attention over pairs (max-pool of pair embeddings as default).

### 6.4 STRD memory and heads
- Rolling buffer H of the last `MEMORY_S / STEP_S` fused vectors with time encoding.
- Attention options `ATTN_TYPE`: `proposal` (softmax(z_t . z / sqrt d) weighted sum, exactly as Algorithm 3 line 12), `causal_transformer` (1 to 4 layers), `gru`, `uniform_mean` (RO3 control).
- RO3: **adaptive supervision**: an auxiliary loss `L_attn` that raises attention mass on steps inside the labelled pre-violence window with weight `GAMMA_PRE`, versus no extra loss.
- Heads: `R_{t+h}`, h in HORIZONS. `MONOTONE_HORIZONS=True` uses cumulative non-negative increments (section 1.2 I5). Auxiliary head: three-state (background/buildup/act) per step.
- Optional hazard view: discrete-time hazard over the next 10 s at 0.5 s bins; horizons are derived by summing. Keep behind `HEAD_TYPE in {"horizon","hazard"}`.

### 6.5 Alert policy (constraint ii in the proposal)
Alert when `max_h R_{t+h} >= tau_alert` for `K` of the last `N` steps (temporal coherence), with cooldown and hysteresis. `tau_alert` is chosen on validation to meet a false-alarm budget (`FA_PER_HOUR_BUDGET`), never to maximise F1.

---

## 7. Training objective

### 7.1 Task loss
Per horizon BCE with masking, `pos_weight` or focal loss (`FOCAL_GAMMA` in {0,1,2,3}). Focal loss also tends to give better-calibrated probabilities than cross-entropy **(verified, Mukhoti et al. 2020)**. Equal weight per clip, then balanced over positives/negatives (the repo's `sample_weights` idea). Multiply by `W_TIER_B` for Tier B rows.

### 7.2 Plausibility loss (Algorithm 4, RO1)
`L_plaus = max(0, m - p_real + p_cf)` using the final-step score of the real and counterfactual sequence. Counterfactual generators (`CF_TYPE`, can mix):
1. `adjacent_swap` (as proposed),
2. `reverse_window` (reverse the order of the last W steps),
3. `shuffle_predicates` (shuffle episode order inside the window),
4. `drop_precursor` (remove the following/approach steps before a cornering step),
5. `splice_other_clip` (precursor taken from a Normal clip).
Log `cf_differs_frac` (fraction where the counterfactual differs from the real sequence by more than `CF_MIN_DIST`). If it is low, the loss is not doing work.

### 7.3 Repetition loss
Proposal form: `L_rep = 1/(n-1) sum max(0, delta - |p_t - p_{t-1}|) y_t`. Alternative `REP_TYPE="monotone_ramp"`: penalise decreases of `R_{t+5}` inside the pre-violence window (`max(0, p_{t-1} - p_t)`), because "must change" can be satisfied by oscillation. Ablate both.

### 7.4 Total and extras
`L = L_task + lambda1 L_plaus + lambda2 L_rep + L_attn + beta L_style_adv`. Optional gradient-reversal style adversary (`STYLE_ADV`) predicts source/resolution/fps class from `z_t`; reversed gradient reduces shortcut reliance. Calibration after training: temperature scaling per horizon on validation only **(verified, Guo et al. 2017)**; isotonic as an alternative.

---

## 8. Evaluation protocol

### 8.1 Metrics
| Metric | Definition | Why |
|---|---|---|
| ROC-AUC, PR-AUC | per horizon, per dataset; frame-level and clip-level | Standard (proposal M13). |
| Balanced accuracy, Youden | at chosen threshold | Avoid F1 collapse. |
| F1 + all-positive F1 | printed together | Honesty (I7). |
| **Lead-Time AUC (LT-AUC)** | below | RO2. |
| mTTA, recall at fixed FA | mean time-to-onset of the first alert; recall at fixed false-alarm rate | Standard in accident anticipation (AP + mTTA; P@80%R) **(verified)**. |
| False alarms per hour | alerts on negative footage / hours | Operational. |
| ECE, reliability curve, Brier | per horizon | Calibration (RQ10). |
| Latency | ms per processed frame and per triggered segment, GPU memory | Constraint (i). |
| Gate recall | fraction of onsets with a trigger within `[T_e - 10 s, T_e)` | PO4 cost. |

### 8.2 Lead-Time AUC, precisely
For a threshold `tau` and the alert policy of 6.5, let `t_a(tau)` be the first alert time in a clip, and for a positive clip with onset `T_e`, lead `L = T_e - t_a` (only if `t_a < T_e`; later alerts count as misses).
- For lead requirement `l >= 0`: `TPR(tau, l)` = fraction of positive clips with `L >= l`; `FPR(tau)` = fraction of negative clips with any alert (also report per hour).
- `AUC_l` = area under the curve `(FPR(tau), TPR(tau, l))` over all `tau`.
- **`LT-AUC = (1 / L_max) * integral over l in [0, L_max] of AUC_l dl`**, computed on the grid `LT_GRID = [0, 1, 2, ..., 10]` seconds (trapezoid), default `L_max = 10`.
- Always also report `AUC_0` (ordinary early-detection AUC), `AUC_2`, `AUC_5`, `AUC_10`. LT-AUC is non-increasing in `l`, and equals `AUC_0` only if every alert is infinitely early. Precedent: accident-anticipation work reports mean AUC at several pre-event intervals and AP over times-to-event **(verified)**.
- Sensitivity: report LT-AUC with `L_max` in {5, 10, 15}. Negatives are scored on whole clips; positives only on the portion before `T_e`.

### 8.3 Statistics
- Bootstrap over clips (`B = 2000`) for all CIs; paired bootstrap for model vs baseline differences; Holm correction across the ablation family.
- Five seeds minimum for final configs; report mean and std.
- Best-of-HPO numbers are optimistic (repo note): the final numbers come from a refit on train+val and evaluation once on the untouched test sets.

### 8.4 Required baselines
`style_only`, `length_only`, `alg1_score`, `m9_rule_gate`, `window_gbm` (repo `src/phase`), `per_block_logreg`, `mlp_pool + uniform_mean` (no memory), `zero_shot_vlm_margin`. The verdict claims behaviour only if the best model beats style and length on the same-resolution subset.

### 8.5 Fairness, robustness, shortcut audit (S13)
- Slices: resolution bucket, low-light, camera moving, group composition (from `gender_dyad`, with "unknown" as its own slice), crowd density, dataset source, category.
- Report recall at fixed FA, FA per hour and calibration per slice, with CIs. ExtrAnom has no demographic labels, so audits use proxies; say so.
- Counterfactual test: mask or flip the `gender_dyad` channel at inference; report change in risk and alerts.
- Robustness: noise, blur, down-scaling, frame drops, track dropout.

---

## 9. Experiment plan

Principle: tune stage by stage on cached features. The heavy perception caches are built once; sweeps over heads, memory and losses run on cached tensors, so the T4 budget covers hundreds of trials.

| Stage | Sweep (default first) | Selection metric |
|---|---|---|
| E0 data audit | counts, audio presence, fps, resolution | none |
| E1 perception | yolo `n/s/m`-pose; imgsz 640/960/1280; conf 0.05/0.1/0.25; tracker ByteTrack/BoT-SORT(+ReID); track_buffer 30/60/90; stitch gap 30/45/90; PERCEPTION_FPS 5/10/15 | pair coverage on Tier A clips; ID switches on annotated clips |
| E2 Algorithm 1 | w1,w2,w3 in {0,0.5,1,2}; d_floor 0.15/0.25/0.4; lag_frames 3/5/8; tau_interaction quantile 0.5/0.7/0.85/0.95 | gate recall vs frames processed |
| E3 DAIR | 2D vs 3D; depth model small/base; tau_link; depth frames | LT-AUC on val |
| E4 blocks | add-one and drop-one over section 5 blocks; weapon tiling on/off; audio model PANNs/BEATs; gender channel on/off; face_expr on/off | LT-AUC, with CI |
| E5 graph/fusion | encoder `mlp_pool/gcn/gat/graphsage/edge_mlp`; hidden 64/128/256; layers 1/2/3; dropout 0/0.1/0.3; d_model 128/256/512; modality dropout 0/0.1/0.3 | val LT-AUC |
| E6 memory | MEMORY_S 10/30/60/120/180; STEP_S 0.5/1/2; ATTN_TYPE proposal/causal_transformer/gru/uniform_mean; heads 1/2/4/8; time encoding none/sin/learned; GAMMA_PRE 0/1/2/4 | val LT-AUC; per-category recall |
| E7 heads/loss | HEAD_TYPE horizon/hazard; MONOTONE on/off; BCE vs focal gamma 0/1/2/3; label smoothing 0/0.05; W_TIER_B 0/0.25/0.5/1 | val LT-AUC, ECE |
| E8 plausibility | lambda1 0/0.05/0.1/0.3/1; margin 0.1/0.2/0.5; CF_TYPE 5 variants; lambda2 0/0.05/0.1/0.3; delta 0.01/0.02/0.05; REP_TYPE proposal/monotone_ramp | FA/h at recall 0.8; LT-AUC |
| E9 optimiser | AdamW lr 1e-4/3e-4/1e-3; weight decay 1e-4/1e-2/5e-2; batch 16/32/64; cosine schedule; clip 1.0; patience 10 | val loss |
| E10 alert policy | K of N: (1,1),(2,3),(3,5),(5,8); cooldown 5/10/30 s; FA budget 0.5/1/2 per hour | LT-AUC at budget |
| E11 shortcut/transfer | style-adversary on/off; matched-Normal subset; cross-dataset all pairs | gap to style baseline |
| E12 prior | PRIOR_MODE off/low/medium/high | sensitivity only |
| E13 final | refit on train+val, 5 seeds, test once | report |

Search method: grids for E2 to E3 (cheap), Optuna TPE with median pruner for E5 to E9, study stored in SQLite on Drive so sessions can resume; log every trial with the full CONFIG hash, git commit, seed, package versions, wall time.
Run order is E0 -> E1 -> E2 -> E3 -> E4 -> (E5..E9 jointly in one Optuna study with E4's winning blocks) -> E10 -> E11 -> E12 -> E13. Never tune on the test sets; never reuse a seed across data splits.

---

## 10. Notebook spec: `colabfullpipeline/VAW_full_pipeline.ipynb`

### 10.1 Conventions
- Sections are numbered cells with a markdown header, a short "why" paragraph (the user wants the reasoning behind each step), then code cells that can run independently in order. Never print nothing for long jobs: use progress bars and counters.
- Resume safety: every heavy loop writes per-video outputs to Drive and skips existing ones; progress is rebuilt from disk state, not from a progress JSON (repo lesson: path consistency across sessions is a risk).
- `SMOKE=True` runs the 12 local sample clips with tiny models on CPU for tests.
- Pin versions in S0 and print them. Network for pip may be blocked in some sandboxes; the notebook assumes Colab has network.
- Seeds set for Python, NumPy, PyTorch, CUDA; deterministic flags where feasible; record them.

### 10.2 Cell list
| Cell | Content | Self-test |
|---|---|---|
| S0 | GPU check, installs (ultralytics, lapx, transformers, torch-geometric or plain-torch graph code, librosa/torchaudio, optuna, scikit-learn, opencv, decord), Drive mount, run folder, seed, version log | prints GPU, free disk, versions |
| S1 | `CONFIG` (10.3) + validation function (types, ranges, mutually exclusive options) + config hash | invalid config raises |
| S2 | Manifest builders for 3 datasets, `POSITIVE_CLASSES`, audit table (audio present, fps, resolution, duration, duplicates), missing-Normal warning | counts match STATUS_REPORT for ExtrAnom (793 unless fixed) |
| S3 | Preprocess (ffmpeg), audio extraction, corrupt handling | frame count/fps checks |
| S4 | Label tiers, Tier B generators (signal + VLM), onset table, horizon target builder, matched negatives | synthetic onsets give exact `y_h`, masks, censoring |
| S5 | Perception caches: YOLO pose + ByteTrack/BoT-SORT + stitching; COCO objects; weapons (tiled, wrist crops); gated depth + SegFormer; audio tags/energy; video window embeddings (fallback chain) | synthetic-world tracking test; profile cell prints ms/frame per block |
| S6 | Feature engineering: Alg 1, ground meters, camera, pose relations, following, persistence/escalation, isolation, target reaction, vehicle/object, gender_dyad (if on), arousal_pose, time_light; Alg 2 (DAIR); tensor writer; block registry with `available` masks | port of repo synthetic tests: approach-from-behind vs frontal, following vs side-by-side, hover, corner, cropped boxes |
| S7 | EDA + shortcut probes (style-only AUC, length-only, missingness, correlations) | probe reproduces ~0.5 on shuffled labels |
| S8 | Baselines | AUC sanity on synthetic |
| S9 | Torch `Dataset`, graph encoder, fusion, STRD memory, heads (incl. monotone) | shape tests; monotonicity assertion R2<=R5<=R10 |
| S10 | Counterfactual generators, `L_plaus`, `L_rep`, `L_attn`, style adversary | generators change the sequence (`cf_differs_frac`) |
| S11 | Train/eval loop, early stopping, checkpointing, Optuna study | overfit-one-batch test reaches ~0 loss |
| S12 | Metrics: AUC/PR-AUC, LT-AUC, mTTA, FA/h, calibration, gate recall, latency; bootstrap CIs | LT-AUC on synthetic: perfect early alerts = 1, late = lower |
| S13 | Ablations, fairness slices, counterfactual gender test, robustness | tables written |
| S14 | Streaming inference (Algorithm 3), alert render. **Videos end before the violent act with an end card** (repo rule: never show the act) | end card present |
| S15 | Export results CSV/JSON/figures, config snapshot, model card (intended use, limits, subgroup results) | files exist |

### 10.3 `CONFIG` skeleton (all values editable; defaults shown)
```python
CONFIG = dict(
  # run
  RUN_NAME="run_001", SMOKE=False, SEEDS=[0,1,2,3,4], DRIVE_ROOT="/content/drive/MyDrive/VAW_full",
  # data
  DATASETS=dict(extranom=True, xd_violence=True, ucf_crime=True, rwf2000=False),
  MAX_VIDEOS=dict(extranom=None, xd_violence_train=600, xd_violence_test=800, ucf_train=600, ucf_test=290),
  POSITIVE_CLASSES=dict(
      xd=["Abuse","Fighting","Riot","Shooting"],
      ucf=["Abuse","Assault","Fighting","Robbery","Shooting"],
      extranom=["Assassination","Chain_Snatching","Harassment","Kidnapping","Stalking"]),
  TARGET_FPS=30, MAX_SIDE=640, NORMAL_MAX_S=45,
  # labels
  HORIZONS=[2,5,10], STEP_S=0.5, TIERS=dict(A=True, B=True), W_TIER_B=0.5, TIERB_AGREE_S=1.5,
  VLM=dict(name="Qwen2.5-VL-3B", quant="fp16", fps=1, window_s=10),
  # perception
  PERCEPTION_FPS=10, YOLO=dict(model="yolov8n-pose.pt", imgsz=640, conf=0.1),
  TRACKER=dict(name="bytetrack", buffer=60, stitch_gap=45, stitch_dist=1.5),
  GATE=dict(on=True, tau_quantile=0.7, pad_s=3.0), DEPTH=dict(model="depth-anything-v2-small", only_gated=True),
  # blocks
  BLOCKS=dict(track_pose=True, alg1=True, ground_meters=True, camera=True, pose_rel=True, follow=True,
              scene=True, vehicle_obj=True, weapon=True, audio=True, arousal_pose=True,
              isolation_crowd=True, time_light=True, target_reaction=True, persistence_escalation=True,
              group_size=True, gender_dyad=False, face_expr=False, text_caption=False, crime_prior=False),
  WEAPON=dict(model="yolov8s", tile=True, tile_px=320, wrist_crop=True, conf=0.25),
  AUDIO=dict(model="panns_cnn14", hop_s=1.0, tags=["Screaming","Shout","Yell","Gunshot","Glass","Crying"]),
  GENDER_DYAD=dict(conf_min=0.7, unknown_below=True),
  PRIOR_MODE="off",
  # model
  ENCODER="mlp_pool", GRAPH_DIM=128, D_MODEL=256, MODALITY_DROPOUT=0.1, TOPK_PAIRS=4, TAU_LINK=0.5,
  ATTN_TYPE="proposal", MEMORY_S=60, N_HEADS=4, TIME_ENC="sin", GAMMA_PRE=2.0,
  HEAD_TYPE="horizon", MONOTONE_HORIZONS=True,
  # loss
  LOSS=dict(task="focal", focal_gamma=2.0, label_smooth=0.0, lambda1=0.1, margin=0.2,
            lambda2=0.05, delta=0.02, CF_TYPE=["adjacent_swap","reverse_window"], CF_MIN_DIST=1e-3,
            REP_TYPE="proposal", STYLE_ADV=dict(on=False, beta=0.1)),
  # optim
  OPT=dict(lr=3e-4, wd=1e-2, batch=32, epochs=60, patience=10, clip=1.0),
  # alert + eval
  ALERT=dict(K=2, N=3, cooldown_s=10, FA_PER_HOUR_BUDGET=1.0),
  EVAL=dict(LT_GRID=list(range(0,11)), L_MAX=10, BOOTSTRAP=2000, CALIBRATION="temperature"),
  # hpo
  HPO=dict(on=False, trials=100, study="vaw_hpo", storage="sqlite:///VAW_full/hpo.db"),
)
```

### 10.4 Drive layout
```
VAW_full/
  raw/{extranom,xd_violence,ucf_crime}/
  clean/            manifest_clean.json, videos, audio_16k/
  labels/           onsets.csv (clip_id, T_e, tier, source, confidence), tierB_proposals/
  cache/perception/ tracks_*.npz, objects_*.npz, weapons_*.npz, depth_*.npz, layout_*.npz, audio_*.npz, vid_*.npy
  cache/features/   steps_*.npz  (nodes, edges, context, masks)
  runs/<RUN_NAME>/  config.json, config.hash, metrics.json, tables/*.csv, figures/*.png, ckpt/*.pt
  hpo.db
```

---

## 11. Repo updates Claude Code should make (on a branch, no push)

| File | Change |
|---|---|
| `colabfullpipeline/*` | new (section 0). |
| `CLAUDE.md` | add a section for `colabfullpipeline/`: notebook is self-contained (explicit exception to "notebooks hold only cells"); gender/emotion/LLM/Phase II permitted only inside this folder under section 12 safeguards; keep "never show the violent act", "never commit data/secrets", "do not push". Update the Commands block. |
| `README.md` | add the folder to Layout and a short "Full pipeline" section. |
| `STATE.md` | add row "colabfullpipeline: spec written, notebook in progress", update open questions O1 to O4. |
| `docs/STATUS_REPORT.md` | decisions log: #12 lift rules with safeguards, #13 add XD-Violence and UCF-Crime, #14 Tier A then B labels, #15 deployment-only crime prior. Add the missing-Normal finding (I2). |
| `PROJECT_BRIEF.md` | dataset section: three datasets, RWF-2000 dropped; scope: Phase II notebook. |
| `docs/FULL_PIPELINE.md` | short architecture + how to read results (derive from this spec). |
| `.gitignore` | ensure notebook outputs are cleared (`nbstripout` or clear outputs before commit) so the repo stays small. |

---

## 12. Ethics and safeguards (conditions for lifting the old rules)

1. **No identity**: no face recognition, no re-identification across cameras, no storage of crops. Track IDs are per-clip integers.
2. **Gender channel is optional and off by default.** It is a perceived-presentation estimate at body level, reported as `F-M / M-M / F-F / unknown`; it outputs `unknown` below `conf_min`. It is never the only trigger: alerts require a temporally coherent escalation pattern (proposal constraint ii).
3. **Evidence required to keep it**: it stays in the final model only if it improves LT-AUC with a CI above 0 and passes the subgroup audit and the mask/flip test (RQ9). If not, the paper reports it as a negative result and the final model drops it.
4. **Known failure modes to state**: commercial gender classifiers had error rates up to 34.7% for darker-skinned women versus 0.8% for lighter-skinned men in the Gender Shades audit of face classifiers **(verified)**. Pedestrian attribute recognition is called unsolved under low resolution, low light and viewpoint change **(verified)**. Gender is not binary; the paper should say the estimate is of visible presentation only.
5. **Emotion**: facial movements do not reliably signal emotion (Barrett et al. 2019, 68-page review) **(verified)**. The pipeline uses posture/motion arousal descriptors; any face model is ablation-only and named "facial configuration".
6. **Language model use** is limited to (a) Tier B onset proposals and (b) an ablation caption block; both are switchable and reported separately. Captions must not contain violence or category words and must not describe appearance, gender, age or identity (repo's prompt rule).
7. **Crime statistics**: area-level reported-crime rates must not be used to flag individuals; they only modulate a threshold, and the paper states the reporting biases (section 5.3).
8. **Human in the loop**: output is an operator alert with horizon scores, not an automated action. The model card (S15) lists intended use, non-use (no enforcement decisions, no profiling), limits and subgroup results.
9. **Data handling**: datasets stay on Drive; no videos or generated crops in git; respect each dataset's licence (verify ExtrAnom, XD-Violence, UCF-Crime terms before any redistribution).

---

## 13. Risks and mitigations
| Risk | Mitigation |
|---|---|
| Source shortcut (style identifies Normal) | style/length baselines, matched subsets, adversary, cross-dataset tests |
| Tiny supervised sets with real onsets (ExtrAnom T, 140 UCF, 500 XD test) | repeated grouped CV, Tier B with weights, report CIs, no claims without counts |
| Tier B noise leaks into conclusions | evaluate on Tier A only; A-only vs A+B in every headline table |
| t+10 s horizon has little label support | masking + XD/UCF; report per-horizon support counts |
| Weapons invisible at CCTV resolution | tiling, wrist crops, report AP by size bucket; do not oversell |
| Audio exists only in some datasets | availability flags, modality dropout, report audio-on and audio-off separately |
| Gate misses the onset | report gate recall; sweep tau_interaction |
| T4 limits (VRAM, 12 h sessions, disk) | caching, per-video resume, subsets via `MAX_VIDEOS`, 4-bit VLM, delete raw after caching |
| Notebook drift from `src/` | port with synthetic tests; note in `CLAUDE.md` |
| Overclaiming | negative results reported; honesty rules from CLAUDE.md retained |

---

## 14. Timeline (Phase II, Dec 2026 to Mar 2027; adjust to the Review II date)
| Window | Work |
|---|---|
| Dec 9 to Dec 22 | Handoff, repo updates, notebook skeleton S0 to S4, data audit, resolve O1 to O4, download XD/UCF subsets |
| Dec 23 to Jan 12 | S5 to S6: perception caches and feature tensors; first EDA and baselines (S7, S8) |
| Jan 13 to Feb 2 | S9 to S11: model, plausibility training, first HPO; RQ3, RQ6 first results |
| Feb 3 to Feb 23 | S12 to S13: full evaluation, block ablations (RQ4), fairness, cross-dataset, prior sensitivity |
| Feb 24 to Mar 15 | Final refit and test runs (E13), figures, Elsevier paper results, Review II report |
| Mar 16 onward | Buffer, demo (S14), clean-up |

---

## 15. Sources checked on 2026-12-09
- Wu et al., XD-Violence, ECCV 2020, arXiv 2007.04687 (4754 videos, 217 h; train 3954, test 800 with 500 violent; frame-level labels for test; six classes). Survey arXiv 2405.19387; arXiv 2501.07496.
- Sultani et al., UCF-Crime, CVPR 2018, arXiv 1801.04264 (1900 videos; 140 anomalous test videos temporally annotated); annotation-noise note in arXiv 2408.05191.
- Sangeeta et al., ExtrAnom, arXiv 2605.25806 (v2, 05 Jun 2026): 1001 videos, category shares, text descriptions.
- Wang et al., STCH, CVPR 2026 (cvpr.thecvf.com poster 39800; code status to verify).
- Buolamwini and Gebru, Gender Shades, PMLR 81 (2018).
- Barrett et al., Emotional Expressions Reconsidered, Psychological Science in the Public Interest 20(1), 2019 (PMC6640856).
- Wang et al., Pedestrian Attribute Recognition survey, arXiv 1901.07474; PA-100K (HydraPlus-Net, arXiv 1709.09930); UPAR, arXiv 2209.02522.
- Weapons: CCTV-Gun, arXiv 2303.10703; ACF dataset, Sensors 22(19) 7158 (PMC9572610); YouTube-GDD, arXiv 2203.04129; Frontoni et al., Multimedia Tools and Applications 83 (2024) 19109; arXiv 2606.05708.
- Audio: PANNs, arXiv 1912.10211; BEATs, arXiv 2212.09058; MIVIA Audio Events (glass breaking, gunshots, screams), cited in arXiv 2606.22218.
- Anticipation metrics: arXiv 2510.22260 (TTA and recall under false-alarm control; AUC at several pre-event intervals); arXiv 2502.18496 (AP, mTTA, P@80%R); Nexar challenge, arXiv 2503.03848 (average precision over times to event).
- Calibration: Guo et al., ICML 2017 (arXiv 1706.04599); Mukhoti et al., NeurIPS 2020 (arXiv 2002.09437).
- Stalking and risk: Meloy 2002 (popcenter.asu.edu); PubMed 19215627; Monckton Smith et al., University of Gloucestershire, NSAW report.
- Crime statistics: Pooja et al., Frontiers in Public Health 2024, doi 10.3389/fpubh.2024.1362406; Mendeley "Crime Against Women (NCRB 2001-2022)"; CEDA Ashoka note on NCRB 2024; Belgeo (stalking added to statistics after the February 2013 amendments).
- From the Review Report's own bibliography (not re-verified here): ByteTrack, Depth Anything, HIG, InternVideo2, Mittal et al. (plausible action anticipation), Social LSTM/GAN, Johansson and Rumar 1971, Aitken et al. 2019.

Items to verify at build time: licences of every dataset and model; InternVideo2 loadability; Qwen2.5-VL T4 memory; whether ExtrAnom clips carry audio; UCF-Crime audio presence; ExtrAnom GitHub repo `A24CS09005/ExtrAnom` contents.

---

## 16. Copy-paste prompt for Claude Code

> You are working in a clone of `KRITHIKSAI16/Violence-Against-Women`. Read `CLAUDE.md`, `docs/STATUS_REPORT.md`, `PROJECT_BRIEF.md`, `STATE.md`, `docs/ARCHITECTURE.md`, `docs/CURATED.md`, `docs/CLASSIFY.md`, then `colabfullpipeline/SPEC.md` (copy it there from the handoff file first). Create the folder `colabfullpipeline/` with a single self-contained Colab notebook `VAW_full_pipeline.ipynb` implementing sections S0 to S15 of the spec, with every tunable value in the `CONFIG` cell. Build one section at a time; after each, run its self-test, show real output, and inspect rendered frames. Port proven logic from `src/` into the notebook and re-create its synthetic-world tests as in-notebook assertions. Implement the metrics exactly as in section 8, including Lead-Time AUC. Keep gender, face-expression, caption and crime-prior blocks off by default and implement the safeguards in section 12. Update `CLAUDE.md`, `README.md`, `STATE.md`, `docs/STATUS_REPORT.md`, `PROJECT_BRIEF.md`, add `docs/FULL_PIPELINE.md`. Work on branch `colabfullpipeline`, commit in small steps with module names in the messages, and do not push. Never commit data, outputs or secrets. Where the spec says (verify), check it and record what you found in `docs/FULL_PIPELINE.md`. Report inconsistencies you find instead of silently resolving them.

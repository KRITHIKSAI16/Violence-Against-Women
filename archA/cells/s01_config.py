# %% [markdown]
# ## S1. CONFIG
#
# **BEFORE RUNNING THIS CELL, CHECK: SMOKE=False. DRIVE_ROOT="/content/drive/Shareddrives/VAW". DATA_DIR="violence" (VIDEOS). RESULTS_DIR="VAW_results/phase2A" (ALL OUTPUTS). RUN_NAME: CHANGE IT FOR EVERY NEW EXPERIMENT SO NOTHING IS OVERWRITTEN. MAX_VIDEOS: LOWER IT FOR A FIRST RUN (S2 PRINTS WINDOWS PER SECOND AFTER THE SPEED PROFILE). ALERT.FAR_PER_HOUR_BUDGET IS EMPTY ON PURPOSE: THE TEAM MUST DECIDE IT (docs/DECISIONS.md Q4) BEFORE S14. DATASETS.virat: SET True ONLY IF THE S2 AUDIT SAYS NORMAL FOOTAGE IS TOO SHORT OR TOO LOW-RES (VAW/violence/virat MUST EXIST).**
# *Why:* all tunable values live in one dict, so a run is described by one JSON and one hash. `validate_config` rejects impossible settings before any expensive step starts. Edit only this cell to run another experiment; the HPO cell (S15) searches the ranges in `HPO_SPACE`.
# Numbers marked *(spec)* are the starting values of the architecture document; nothing was tuned yet.

# %%
CONFIG = dict(
  # ---- run ----
  ARCH="A", RUN_NAME="runA_001", SMOKE=False, SEEDS=[0, 1, 2], DRIVE_ROOT="/content/drive/Shareddrives/VAW",
  DATA_DIR="violence", RESULTS_DIR="VAW_results/phase2A",             # videos: DRIVE_ROOT/DATA_DIR ; outputs: DRIVE_ROOT/RESULTS_DIR
  # ---- data ----
  DATASETS=dict(ucf_crime=True, extranom=True, virat=False),          # virat = Normal-only surveillance clips (decision 2026-12-31: use if Normal is short)
  MAX_VIDEOS=dict(ucf_crime=None, extranom=None, virat=150),         # None = all; set lower for the first run, after the S5 speed profile
  POSITIVE_CLASSES=dict(ucf_crime=["Abuse", "Assault", "Fighting", "Robbery", "Shooting"],
                        extranom=["Assassination", "Chain_Snatching", "Harassment", "Kidnapping", "Stalking"]),
  NO_HORIZON_CLASSES=["Stalking", "Harassment"],                       # no onset: stages 1-2 and Architecture B only (spec)
  WOMEN_SLICES=dict(extranom=["Stalking", "Harassment", "Chain_Snatching", "Kidnapping"], ucf_crime=["Assault", "Abuse", "Robbery"]),   # reported as slices; gender is NEVER an input
  VIRAT_AUDIT=dict(min_normal_hours_per_bucket=2.0, res_buckets=[240, 480, 720]),   # S2 recommends VIRAT when a resolution bucket has fewer Normal hours than this
  UCF_TEST_LIST="Anomaly_Test.txt", UCF_TRAIN_LIST="Anomaly_Train.txt", UCF_TEMPORAL="Temporal_Anomaly_Annotation_for_Testing_Videos.txt",
  EXTRANOM_T_CSV="labels/extranom_T.csv", TIER_B_CSV="labels/tierB_onsets.csv", HOLDOUT_LIST="holdout_clips.txt",   # relative to DRIVE_ROOT/RESULTS_DIR/ (Tier A: clip_id,T_e ; Tier B: clip_id,T_e,confidence)
  VAL_FRAC=0.15, MIN_TIER_A_CONFIRM=30,                                # fewer Tier A clips than this: split the UCF test videos in two halves (confirm / final test)
  # ---- time base ----
  STEP_S=0.8, WINDOW_S=1.6, FPS_EDGE=5, EDGE_MAX_SIDE=416,
  # ---- perception ----
  MAX_PEOPLE=8, PAIRS_KEPT=4, POSE_WEIGHTS="yolov8n-pose.pt", TRACKER_YAML="configs/bytetrack_vaw.yaml", STITCH=dict(gap_s=2.0, dist_h=1.5),
  # ---- gate ----
  GATE=dict(hidden=64, recall_floor=0.95, audit_rate=0.05, audit_seg_s=8.0, pad_s=10.0, standin_min_tracks=2, trigger_window_s=10.0, epochs=40, lr=2e-3, context_s=8.0),
  # ---- encoder / tokens ----
  ENCODER=dict(order=["internvideo2_1b", "vjepa2", "xclip"], frames=8, size=224, dim=1408, patch=14, fp16=True, roi_mode="roi", crop_margin=0.2, pool_last_blocks=1,
               LORA=dict(enabled=False, path=None, rank=8, alpha=16, dropout=0.05, blocks=4, lam=1.0, lr=1e-4, steps=2000, targets=["qkv", "q", "k", "v", "proj"], block_pattern=r"blocks\.(\d+)\.")),
  CENTRING=dict(baseline_s=25.0, prior_weight=4.0, use_prior=True),    # causal running mean over the previous baseline_s; prior = mean over TRAIN videos of the same dataset and resolution bucket
  # ---- model ----
  MODEL=dict(d=256, context_steps=12, seq_steps=40, heads=4, dropout=0.1, predictor_layers=2, pair_hidden=256,
             near_steps=[1, 2, 3], coarse_steps=[[3, 6], [7, 12]], coarse_weight=0.5, smooth_l1=0.1),   # coarse = 2-5 s and 5-10 s in steps of 0.8 s
  SAE=dict(features=4096, k=16, dead_after=40, aux_k=32, aux_coef=0.03, resample_every=200, lr=1e-3),
  READOUT=dict(kind="additive", l1=1e-3, kernel_steps=12, focal_gamma=2.0, tierB_weight=0.5, category_weights="balanced", plausibility=False,
               plaus_margin=0.2, plaus_coef=0.1, gru_hidden=64, product_terms=0, horizons_s=[2, 5, 10]),
  GUARD=dict(knn=10, raise_per_unit=0.05),
  ALG1=dict(w_close=1.0, w_closing=1.0, w_obstruct=1.0, d_floor=0.25),   # Algorithm 1 pair score used as the gate / probe baseline (distance, closing speed, obstruction): hand-made on purpose, never a model input
  # ---- training (spec defaults) ----
  TRAIN=dict(lr=3e-4, wd=0.05, warmup=0.05, clip=1.0, batch=64, patience=5, epochs=30, steps_per_epoch=200, amp=True, ckpt_every_s=300),
  # ---- discovery ----
  DISCOVERY=dict(bin_s=2.0, max_lead_s=10.0, bootstrap=2000, fdr_q=0.05, min_auroc=0.6, min_prevalence=0.01, control_gap_s=20.0,
                 replicate_alpha=0.1, style_keep_auroc=0.55, motif_states=24, probe_min_score=0.3, max_features=300, n_example_clips=12),
  # ---- alerts / evaluation ----
  ALERT=dict(K=2, N=4, cooldown_s=10.0, FAR_PER_HOUR_BUDGET=None),   # EMPTY ON PURPOSE: decide with the team (docs/DECISIONS.md Q4)
  EVAL=dict(LT_GRID=list(range(0, 11)), L_MAX=10, LT_LMAX_SENS=[5, 10, 15], BOOTSTRAP=2000, CAL="temperature", FAR_TARGET_RECALL=[0.5, 0.8]),
  EXPLAIN=dict(top_features=3, similar_cases=5, min_probe_score=0.6, min_coverage=0.6, person_test_bar=0.8, n_human_check=50),
  # ---- hyperparameter search (S15): ranges for tuning stage by stage, upstream first ----
  HPO=dict(on=False, trials=20, keep_after_epochs=3, study="vaw_A", storage=None, stage="predictor"),   # storage None -> sqlite in the results folder
  HPO_SPACE=dict(
      predictor=dict(lr=("log", 1e-4, 1e-3), wd=("log", 1e-2, 1e-1), context_steps=("cat", [6, 12, 24]), d=("cat", [128, 256]), dropout=("float", 0.0, 0.3)),
      sae=dict(features=("cat", [1024, 4096, 16384]), k=("cat", [4, 16, 64]), lr=("log", 3e-4, 3e-3)),
      readout=dict(l1=("log", 1e-4, 1e-2), focal_gamma=("float", 0.0, 3.0), tierB_weight=("float", 0.25, 1.0), lr=("log", 1e-4, 1e-2))),
  # ---- run extras (S16): which optional analyses the full run executes ----
  # ---- report (S17b): what is written to <results>/arch<A|B>/<run>/overall and per_video ----
  REPORT=dict(per_video=True, per_video_splits=["val", "test"], n_examples=3, dpi=150, formats=["png", "pdf"], ci_boot=500, top_cards=8, show=True),
  RUN=dict(gate_rerun=True, smoke_force_features=0, discovery=True, baselines=True, ablations=False, explain=True, faithfulness=True, women_slices=True),
)

_CHOICES = dict(roi_mode=["roi", "crop"], readout_kind=["additive", "gru"], cal=["temperature", "isotonic"])
_VALID_ENCODERS = {"internvideo2_1b", "vjepa2", "xclip"}


def apply_smoke(cfg):
    """Tiny sizes so the whole notebook runs on CPU in minutes (synthetic worlds)."""
    cfg = copy.deepcopy(cfg)
    cfg.update(SMOKE=True, SEEDS=[0, 1])
    cfg["ENCODER"].update(dim=24, size=64, patch=16, frames=8, order=["fake"])
    cfg["MODEL"].update(d=32, context_steps=6, seq_steps=18, heads=4, pair_hidden=32, coarse_steps=[[3, 5], [6, 8]])
    cfg["SAE"].update(features=96, k=4, aux_k=8, dead_after=10, resample_every=20)
    cfg["READOUT"].update(kernel_steps=6, gru_hidden=16)
    cfg["TRAIN"].update(batch=16, epochs=4, steps_per_epoch=25, patience=3)
    cfg["GATE"].update(hidden=16, epochs=15, pad_s=2.4, audit_seg_s=2.4, audit_rate=0.15, context_s=3.2, trigger_window_s=4.0)
    cfg["CENTRING"].update(baseline_s=6.4)
    cfg["DISCOVERY"].update(bootstrap=100, max_lead_s=6.0, min_prevalence=0.05, motif_states=4, control_gap_s=6.0, max_features=30)
    cfg["EVAL"].update(BOOTSTRAP=100, LT_GRID=list(range(0, 7)), L_MAX=6, LT_LMAX_SENS=[3, 6])
    cfg["ALERT"].update(FAR_PER_HOUR_BUDGET=30.0, cooldown_s=3.0)
    cfg["HPO"].update(trials=3)
    cfg["EXPLAIN"].update(n_human_check=6)
    cfg["MAX_VIDEOS"] = dict(ucf_crime=None, extranom=None, virat=None)
    return cfg


def validate_config(cfg):
    """Reject impossible or contradictory settings before any expensive step. Returns the config."""
    errs = []
    if abs(cfg["WINDOW_S"] - 2 * cfg["STEP_S"]) > 1e-6:
        errs.append("WINDOW_S must be 2 x STEP_S (0.8 s stride over 1.6 s windows)")
    m = cfg["MODEL"]
    if m["d"] % m["heads"]:
        errs.append("MODEL.d must be divisible by MODEL.heads")
    if cfg["READOUT"]["kernel_steps"] > m["context_steps"]:
        errs.append("READOUT.kernel_steps must be <= MODEL.context_steps")
    if m["seq_steps"] < m["context_steps"] + max(c[1] for c in m["coarse_steps"]) // 2:
        errs.append("MODEL.seq_steps is too short for the context plus the coarse targets")
    if cfg["SAE"]["k"] > cfg["SAE"]["features"]:
        errs.append("SAE.k > SAE.features")
    if cfg["READOUT"]["kind"] not in _CHOICES["readout_kind"]:
        errs.append("READOUT.kind must be additive or gru")
    if cfg["ENCODER"]["roi_mode"] not in _CHOICES["roi_mode"]:
        errs.append("ENCODER.roi_mode must be roi or crop")
    if not set(cfg["ENCODER"]["order"]) <= (_VALID_ENCODERS | {"fake"}):
        errs.append("ENCODER.order has an unknown encoder")
    if cfg["ENCODER"]["LORA"]["enabled"] and not cfg["ENCODER"]["LORA"]["path"]:
        errs.append("ENCODER.LORA.enabled needs ENCODER.LORA.path (adapter trained in S13, adopted by the decision rule)")
    if not 0 < cfg["GATE"]["recall_floor"] <= 1:
        errs.append("GATE.recall_floor must be in (0, 1]")
    if cfg["PAIRS_KEPT"] > cfg["MAX_PEOPLE"] * (cfg["MAX_PEOPLE"] - 1) // 2:
        errs.append("PAIRS_KEPT larger than the number of possible pairs")
    if cfg["EVAL"]["L_MAX"] != cfg["EVAL"]["LT_GRID"][-1]:
        errs.append("EVAL.L_MAX must equal the last value of EVAL.LT_GRID")
    if cfg["EVAL"]["CAL"] not in _CHOICES["cal"]:
        errs.append("EVAL.CAL must be temperature or isotonic")
    if cfg["ALERT"]["K"] > cfg["ALERT"]["N"]:
        errs.append("ALERT.K must be <= ALERT.N")
    if not (cfg["DATASETS"]["ucf_crime"] or cfg["DATASETS"]["extranom"]):
        errs.append("enable at least one of ucf_crime / extranom")
    if errs:
        raise ValueError("invalid CONFIG:\n  - " + "\n  - ".join(errs))
    return cfg


def require_far_budget(cfg):
    """The false-alarm budget per hour has no default: the team decides it (docs/DECISIONS.md Q4)."""
    b = cfg["ALERT"]["FAR_PER_HOUR_BUDGET"]
    if b is None:
        raise ValueError("ALERT.FAR_PER_HOUR_BUDGET is empty on purpose. Decide it with the team (false alarms per hour, per camera) and set it in S1 before S14.")
    return float(b)


def config_hash(cfg, sections=None):
    """Stable 10-char hash of the config, or of the listed top-level keys only (a stage's cache depends only on its own sections)."""
    d = {k: cfg[k] for k in sections} if sections else cfg
    return hashlib.sha1(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:10]


validate_config(CONFIG)
print("config ok | hash", config_hash(CONFIG))

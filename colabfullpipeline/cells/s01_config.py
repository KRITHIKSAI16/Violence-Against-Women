# %% [markdown]
# ## S1. CONFIG
#
# **BEFORE RUNNING THIS CELL, CHECK: SMOKE=False. DRIVE_ROOT="/content/drive/Shareddrives/VAW" (THE MOUNTED SHARED DRIVE). DATA_DIR="violence" (VIDEOS). RESULTS_DIR="VAW_results/phase2_known_onsets" (ALL OUTPUTS OF THIS RUN; ITS OWN FOLDER, NOTHING ELSE ON THE SHARED DRIVE IS WRITTEN). RUN_NAME (CHANGE IT FOR EVERY NEW EXPERIMENT SO NOTHING IS OVERWRITTEN). DATASETS: SET xd_violence=True ONLY IF YOU PUT IT IN violence/xd_violence. LABEL_SCOPE="known" USES ONLY CLIPS WHOSE VIOLENCE START TIME IS CONFIRMED, PLUS NORMAL CLIPS. BLOCKS: weapon STAYS False UNTIL YOU HAVE FINE-TUNED WEIGHTS IN WEAPON.weights. MAX_VIDEOS: LOWER IT FOR A FIRST RUN.**
# *Why:* all tunable values live in one dict so a run is described by one JSON and one hash. `validate_config` rejects impossible
# or contradictory settings before any expensive step starts. Edit only this cell to run another experiment.

# %%
CONFIG = dict(
  # run
  RUN_NAME="known_v1", SMOKE=False, SEEDS=[0, 1, 2, 3, 4], DRIVE_ROOT="/content/drive/Shareddrives/VAW",
  DATA_DIR="violence", RESULTS_DIR="VAW_results/phase2_known_onsets",   # videos: DRIVE_ROOT/DATA_DIR (read only) ; every output of this run: DRIVE_ROOT/RESULTS_DIR
  # folders of earlier runs whose clean videos and tracks may be READ (never written). Tracks are reused only when `settings` equals this CONFIG.
  REUSE=[dict(dir="VAW_results/pipelinerunfull", settings=dict(TARGET_FPS=30, MAX_SIDE=640, PERCEPTION_FPS=10, YOLO=dict(model="yolov8n-pose.pt", imgsz=640, conf=0.1),
              TRACKER=dict(name="bytetrack", buffer=60, stitch_gap=45, stitch_dist=1.5)))],
  AUTO_DOWNLOAD_UCF=False, UCF_KAGGLE="minhajuddinmeraj/anomalydetectiondatasetucf",   # True: download UCF-Crime into DATA_DIR/ucf_crime when it has no videos (writes to the shared data folder)

  # data
  DATASETS=dict(extranom=True, xd_violence=False, ucf_crime=True, rwf2000=False),   # xd_violence: set True only if you put it in DATA_DIR/xd_violence
  MAX_VIDEOS=dict(extranom=None, xd_violence_train=600, xd_violence_test=800, ucf_train=600, ucf_test=290),
  POSITIVE_CLASSES=dict(
      xd=["Abuse", "Fighting", "Riot", "Shooting"],
      ucf=["Abuse", "Assault", "Fighting", "Robbery", "Shooting"],
      extranom=["Assassination", "Chain_Snatching", "Harassment", "Kidnapping", "Stalking"]),
  UCF_AUGMENTED=False,      # the Kaggle mirror also holds altered copies (`..._x264A.mp4`) of its own videos, test videos included: False leaves them out (leakage)
  TARGET_FPS=30, MAX_SIDE=640, NORMAL_MAX_S=45,
  # labels
  LABEL_SCOPE="known",      # "known": violent clips with a confirmed (Tier A) start time + Normal clips only ; "all": every clip, the rest unlabeled or Tier B
  ONSET_FILES=["VAW_results/FYP_Annotations.csv"],   # human start times under DRIVE_ROOT (csv / xlsx: video name, start time in s); add more here or drop them in RESULTS_DIR/labels/
  EVAL_SPLIT="cv", CV_FOLDS=5,                        # "cv": grouped cross-validation over all labeled clips ; "official": the datasets' own test lists
  HORIZONS=[2, 5, 10], STEP_S=0.5, TIERS=dict(A=True, B=True), W_TIER_B=0.5, TIERB_AGREE_S=1.5,
  VLM=dict(name="Qwen2.5-VL-3B", quant="fp16", fps=1, window_s=10),
  # perception
  PERCEPTION_FPS=10, YOLO=dict(model="yolov8n-pose.pt", imgsz=640, conf=0.1),
  TRACKER=dict(name="bytetrack", buffer=60, stitch_gap=45, stitch_dist=1.5),
  GATE=dict(on=True, tau_quantile=0.7, pad_s=3.0), HEAVY=dict(every_s=0.5, layout_every_s=5.0, max_depth_per_clip=400), DEPTH=dict(model="depth-anything-v2-small", only_gated=True),   # HEAVY: heavy blocks run every `every_s` on gated frames only
  VIDEO_WIN_S=1.6,
  # blocks
  BLOCKS=dict(track_pose=True, alg1=True, ground_meters=True, camera=True, pose_rel=True, follow=True,
              scene=True, vehicle_obj=True, weapon=False, audio=False, arousal_pose=True,
              isolation_crowd=True, time_light=True, target_reaction=True, persistence_escalation=True,
              group_size=True, gender_dyad=False, face_expr=False, text_caption=False, crime_prior=False),
  WEAPON=dict(model="yolov8s", weights=None, tile=True, tile_px=320, wrist_crop=True, conf=0.25),   # weights: path of YOUR fine-tuned gun/knife detector
  DAIR=dict(mode="3d", depth_m_per_unit=8.0),      # Algorithm 2: "2d" ground-plane distance or "3d" (depth-corrected); metres per unit of relative depth is an assumption
  PRESENT=dict(model="openai/clip-vit-base-patch32"),   # body-level perceived-presentation estimator (only used if BLOCKS.gender_dyad)
  PRIOR=dict(table_csv=None, district=None, hour_bin=None),   # crime prior inputs for PRIOR_MODE="table" (deployment only)
  AUDIO=dict(model="panns_cnn14", hop_s=1.0, tags=["Screaming", "Shout", "Yell", "Gunshot", "Glass", "Crying"]),
  GENDER_DYAD=dict(conf_min=0.7, unknown_below=True),
  PRIOR_MODE="off",
  # model
  ENCODER="mlp_pool", GRAPH_DIM=128, D_MODEL=256, MODALITY_DROPOUT=0.1, TOPK_PAIRS=4, TAU_LINK=0.5,
  GRAPH=dict(hidden=128, layers=2, dropout=0.1), MEM_LAYERS=2, MAX_TRAIN_STEPS=240,
  ATTN_TYPE="proposal", MEMORY_S=60, N_HEADS=4, TIME_ENC="sin", GAMMA_PRE=2.0,
  HEAD_TYPE="horizon", MONOTONE_HORIZONS=True,
  # loss
  LOSS=dict(task="focal", focal_gamma=2.0, label_smooth=0.0, lambda1=0.1, margin=0.2,
            lambda2=0.05, delta=0.02, CF_TYPE=["adjacent_swap", "reverse_window"], CF_MIN_DIST=1e-3,
            REP_TYPE="proposal", STYLE_ADV=dict(on=False, beta=0.1)),
  # optim
  OPT=dict(lr=3e-4, wd=1e-2, batch=32, epochs=60, patience=10, clip=1.0),
  # alert + eval
  ALERT=dict(K=2, N=3, cooldown_s=10, FA_PER_HOUR_BUDGET=1.0),
  EVAL=dict(LT_GRID=list(range(0, 11)), L_MAX=10, BOOTSTRAP=2000, CALIBRATION="platt", N_BLOCK_BASELINES=None),   # N_BLOCK_BASELINES: None = one per-block baseline for every enabled block, or an int cap (first N in BLOCKS order)   # "temperature" = spec default; "platt" adds a bias that repairs the base-rate shift of balanced training
  # run extras (S16): which optional analyses the full run executes
  RUN=dict(ablations=False, cross_dataset=True, robustness=True, slices=True, latency=True, tierB=False),
  # hpo
  HPO=dict(on=False, trials=100, study="vaw_hpo", storage=None),   # None -> sqlite file inside the results folder (set by the driver)
)

# ---- choices the code understands (validation uses these) ----
_CHOICES = dict(
    ENCODER=["mlp_pool", "gcn", "gat", "graphsage", "edge_mlp"],
    ATTN_TYPE=["proposal", "causal_transformer", "gru", "uniform_mean"],
    HEAD_TYPE=["horizon", "hazard"], TIME_ENC=["none", "sin", "learned"],
    PRIOR_MODE=["off", "low", "medium", "high", "table"],
    LABEL_SCOPE=["known", "all"], EVAL_SPLIT=["cv", "official"])
_CF_TYPES = ["adjacent_swap", "reverse_window", "shuffle_predicates", "drop_precursor", "splice_other_clip"]
_YOLO_OK = ("yolov8", "yolo11", "yolo26")


def validate_config(c):
    """Raise ValueError listing every problem (types, ranges, mutually exclusive options)."""
    errs = []
    def need(cond, msg):
        if not cond:
            errs.append(msg)
    for k, ch in _CHOICES.items():
        need(c.get(k) in ch, f"{k}={c.get(k)!r} not in {ch}")
    H = c["HORIZONS"]
    need(isinstance(H, (list, tuple)) and len(H) > 0 and all(isinstance(h, (int, float)) and h > 0 for h in H), "HORIZONS must be positive numbers")
    need(list(H) == sorted(H) and len(set(H)) == len(H), "HORIZONS must be strictly increasing")
    need(0 < c["STEP_S"] <= min(H), "STEP_S must be in (0, min(HORIZONS)]")
    need(c["PERCEPTION_FPS"] > 0 and c["PERCEPTION_FPS"] <= c["TARGET_FPS"], "PERCEPTION_FPS must be in (0, TARGET_FPS]")
    need(1.0 / c["STEP_S"] <= c["PERCEPTION_FPS"] or abs(c["STEP_S"] * c["PERCEPTION_FPS"] - round(c["STEP_S"] * c["PERCEPTION_FPS"])) < 1e-6,
         "STEP_S * PERCEPTION_FPS should be a whole number of perception frames")
    need(c["MEMORY_S"] >= c["STEP_S"], "MEMORY_S must be >= STEP_S")
    need(c["D_MODEL"] % c["N_HEADS"] == 0, "D_MODEL must be divisible by N_HEADS")
    need(0 <= c["MODALITY_DROPOUT"] < 1, "MODALITY_DROPOUT in [0,1)")
    need(c["TOPK_PAIRS"] >= 1, "TOPK_PAIRS >= 1")
    need(c["GRAPH"]["hidden"] >= 8 and c["GRAPH"]["layers"] >= 1 and 0 <= c["GRAPH"]["dropout"] < 1, "GRAPH.hidden >= 8, layers >= 1, dropout in [0,1)")
    need(c["MEM_LAYERS"] >= 1 and c["MAX_TRAIN_STEPS"] >= 8, "MEM_LAYERS >= 1, MAX_TRAIN_STEPS >= 8")
    need(0 <= c["W_TIER_B"] <= 1, "W_TIER_B in [0,1]")
    need(c["TIERB_AGREE_S"] > 0, "TIERB_AGREE_S > 0")
    need(c["GAMMA_PRE"] >= 0, "GAMMA_PRE >= 0")
    need(any(c["DATASETS"].values()), "enable at least one dataset")
    need(isinstance(c["CV_FOLDS"], int) and c["CV_FOLDS"] >= 2, "CV_FOLDS must be an int >= 2")
    need(c["LABEL_SCOPE"] != "known" or not c["RUN"]["tierB"], "LABEL_SCOPE='known' uses confirmed start times only: set RUN.tierB=False")
    need(all(Path(r["dir"]) != Path(c["RESULTS_DIR"]) for r in c["REUSE"]), "RESULTS_DIR must not be one of the REUSE folders (they are read only)")
    need(not c["DATASETS"].get("rwf2000") or True, "")
    L = c["LOSS"]
    need(L["task"] in ("bce", "focal"), "LOSS.task must be bce or focal")
    need(L["focal_gamma"] >= 0, "focal_gamma >= 0")
    need(L["REP_TYPE"] in ("proposal", "monotone_ramp"), "REP_TYPE must be proposal or monotone_ramp")
    need(all(t in _CF_TYPES for t in L["CF_TYPE"]), f"CF_TYPE entries must be in {_CF_TYPES}")
    need(L["lambda1"] >= 0 and L["lambda2"] >= 0 and L["margin"] >= 0 and L["delta"] >= 0, "loss weights must be >= 0")
    need(L["lambda1"] == 0 or len(L["CF_TYPE"]) > 0, "lambda1 > 0 needs at least one CF_TYPE")
    need(not (c["HEAD_TYPE"] == "hazard" and not c["MONOTONE_HORIZONS"]) or True, "")
    need(c["YOLO"]["model"].startswith(_YOLO_OK), f"YOLO.model must start with one of {_YOLO_OK}")
    need(c["DAIR"]["mode"] in ("2d", "3d") and c["DAIR"]["depth_m_per_unit"] > 0, "DAIR.mode must be 2d / 3d, depth_m_per_unit > 0")
    need(c["PRIOR_MODE"] != "table" or c["PRIOR"]["table_csv"], "PRIOR_MODE='table' needs PRIOR.table_csv")
    need(not c["BLOCKS"]["weapon"] or True, "")
    need(c["TRACKER"]["name"] in ("bytetrack", "botsort", "botsort_reid"), "TRACKER.name must be bytetrack / botsort / botsort_reid")
    need(0 <= c["GATE"]["tau_quantile"] <= 1, "GATE.tau_quantile in [0,1]")
    need(c["ALERT"]["K"] <= c["ALERT"]["N"], "ALERT.K must be <= ALERT.N")
    need(c["EVAL"]["L_MAX"] <= max(c["EVAL"]["LT_GRID"]) and min(c["EVAL"]["LT_GRID"]) == 0, "LT_GRID must start at 0 and reach L_MAX")
    need(c["EVAL"]["CALIBRATION"] in ("temperature", "platt", "isotonic", "none"), "CALIBRATION must be temperature / platt / isotonic / none")
    nb_ = c["EVAL"].get("N_BLOCK_BASELINES"); need(nb_ is None or (isinstance(nb_, int) and nb_ >= 1), "EVAL.N_BLOCK_BASELINES must be None or an int >= 1")
    need(bool(c["DATA_DIR"]) and bool(c["RESULTS_DIR"]), "DATA_DIR and RESULTS_DIR must be set")
    need(c["OPT"]["batch"] >= 1 and c["OPT"]["epochs"] >= 1 and c["OPT"]["lr"] > 0, "OPT values must be positive")
    need(set(c["SEEDS"]) and all(isinstance(s, int) for s in c["SEEDS"]), "SEEDS must be ints")
    unknown = set(c["BLOCKS"]) - {"track_pose", "alg1", "ground_meters", "camera", "pose_rel", "follow", "scene", "vehicle_obj", "weapon", "audio",
                                  "arousal_pose", "isolation_crowd", "time_light", "target_reaction", "persistence_escalation", "group_size",
                                  "gender_dyad", "face_expr", "text_caption", "crime_prior"}
    need(not unknown, f"unknown BLOCKS {unknown}")
    B = c["BLOCKS"]
    need(B["track_pose"] or not any(v for k, v in B.items() if k != "track_pose" and k not in ("audio", "scene", "time_light", "camera")),
         "track_pose is required by every pose / pair block")
    need(not B["face_expr"] or B["track_pose"], "face_expr needs track_pose")
    need(not (B["crime_prior"] and c["PRIOR_MODE"] == "off"), "BLOCKS.crime_prior=True needs PRIOR_MODE != 'off'")
    need(B["crime_prior"] or c["PRIOR_MODE"] == "off", "PRIOR_MODE != 'off' needs BLOCKS.crime_prior=True")
    if errs:
        raise ValueError("invalid CONFIG:\n  - " + "\n  - ".join(e for e in errs if e))
    return True


def config_hash(c):
    return hashlib.sha1(json.dumps(c, sort_keys=True, default=str).encode()).hexdigest()[:10]


def apply_smoke(c):
    """SMOKE=True: tiny, CPU, the local 12 clips (no heavy models)."""
    c = copy.deepcopy(c)
    c.update(RUN_NAME="smoke", SEEDS=[0], MEMORY_S=10, D_MODEL=32, GRAPH_DIM=16, N_HEADS=2)
    c["OPT"].update(epochs=2, batch=4, patience=2)
    c["EVAL"]["BOOTSTRAP"] = 50
    c["HPO"].update(on=False, trials=2)
    c["DATASETS"].update(xd_violence=False, ucf_crime=False)
    c.update(LABEL_SCOPE="all", EVAL_SPLIT="official", REUSE=[], ONSET_FILES=[])          # the 12 sample clips have no confirmed start times
    c["BLOCKS"].update(weapon=False, audio=False, scene=False, vehicle_obj=False)
    return c

if SMOKE_ENV:
    CONFIG["SMOKE"] = True
if CONFIG["SMOKE"]:
    CONFIG = apply_smoke(CONFIG)
validate_config(CONFIG)
CFG_HASH = config_hash(CONFIG)

# ---- self-test: invalid configs must raise ----
for bad in [dict(ENCODER="nope"), dict(HORIZONS=[5, 2]), dict(STEP_S=3.0), dict(D_MODEL=30, N_HEADS=4), dict(PRIOR_MODE="high"), dict(LABEL_SCOPE="maybe"),
            dict(REUSE=[dict(dir=CONFIG["RESULTS_DIR"], settings={})])]:
    c2 = copy.deepcopy(CONFIG); c2.update(bad)
    try:
        validate_config(c2); raise SystemExit(f"S1 self-test FAILED: {bad} was accepted")
    except ValueError:
        pass
c2 = copy.deepcopy(CONFIG); c2["LOSS"]["lambda1"] = 0.1; c2["LOSS"]["CF_TYPE"] = []
try:
    validate_config(c2); raise SystemExit("S1 self-test FAILED: lambda1>0 with no CF_TYPE accepted")
except ValueError:
    pass
print(f"S1 OK  config hash {CFG_HASH}  SMOKE={CONFIG['SMOKE']}  invalid configs rejected")

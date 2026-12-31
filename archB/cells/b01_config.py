# %% [markdown]
# ## B1. Configuration of architecture B (extends A's `CONFIG`)
#
# **BEFORE RUNNING THIS CELL: NOTHING TO CHANGE HERE UNLESS YOU WANT TO TUNE B. EVERY VALUE BELOW IS A KNOB; THE ONES YOU WILL TOUCH FIRST ARE `MEMORY.n_episodes`, `MEMORY.SAE.k`, `EARLY.pre_window_s`, `EARLY.sustain_s` AND `EARLY.supported_min_clips`.**
# *Why:* B's choices live next to A's so one `CONFIG` describes the whole run (and one hash identifies it). This cell also widens the smoke sizes and the Lead-Time grid (B looks further ahead than 10 s) and extends the config validator.

# %%
CONFIG["ARCH"] = "B"; CONFIG["RUN_NAME"] = "runB_001"
CONFIG["MEMORY"] = dict(
    episode_steps=5,            # fast states per episode token (5 x 0.8 s = 4 s)
    long_episodes=4,            # episodes per long token (16 s)
    n_episodes=15,              # last completed episode tokens the slow transformer reads
    n_fast=3,                   # last fast states it reads
    layers=2, heads=4, dropout=0.1,
    seq_steps=150,              # steps per training chunk (2 min)
    forecast_lo_steps=10, forecast_hi_steps=20,   # label-free target: mean of the fast states 8-16 s ahead
    lr=3e-4,
    SAE=dict(features=2048, k=8, aux_k=32, aux_coef=0.03, dead_after=100, resample_every=500, lr=1e-3),
    pair_hidden=128, pair_gap_steps=3, pair_max_videos=200, pair_lr=1e-3,
    camera=dict(pca_dim=16, window_s=60.0, shrink=0.3, prior_weight=10.0, min_steps=6),
)
CONFIG["EARLY"] = dict(
    pre_window_s=30.0,          # positive bag = steps in [T_e - pre_window_s, T_e)
    neg_gap_s=40.0,             # a positive clip's own steps before T_e - neg_gap_s count as negatives
    margin=1.0, topk=3, neg_abs=0.1, smooth=1e-2, l1=1e-3, kernel_steps=6,
    use_pair=True, use_camera=True, use_slow=True,       # ablation switches
    pairs_per_step=4, lr=3e-3, steps=400, batch_pos=8, batch_neg=16,
    sustain_s=8.0, cooldown_s=30.0, watch_ratio=0.5,     # ALERT needs S >= tau for sustain_s; WATCH = S >= watch_ratio-quantile between normal level and tau
    leads_s=[2, 5, 10, 20, 30, 45, 60], supported_min_clips=10,
)
CONFIG["HPO_SPACE"].update(
    memory=dict(lr=("log", 1e-4, 1e-3), n_episodes=("cat", [8, 15, 24]), dropout=("float", 0.0, 0.3)),
    slow_sae=dict(features=("cat", [512, 2048, 4096]), k=("cat", [4, 8, 16]), lr=("log", 3e-4, 3e-3)),
    early=dict(margin=("float", 0.5, 2.0), l1=("log", 1e-4, 1e-2), smooth=("log", 1e-3, 1e-1), pre_window_s=("cat", [20.0, 30.0, 45.0]), lr=("log", 1e-3, 1e-2)))
CONFIG["EVAL"].update(LT_GRID=list(range(0, 31)), L_MAX=30, LT_LMAX_SENS=[10, 20, 30])

_apply_smoke_A = apply_smoke
def apply_smoke(cfg):
    """A's tiny sizes plus tiny B sizes (synthetic worlds are 18-26 s long: 5 episodes, a short pre window)."""
    cfg = _apply_smoke_A(cfg)
    cfg["MEMORY"].update(n_episodes=5, long_episodes=2, layers=1, heads=4, seq_steps=40, forecast_lo_steps=4, forecast_hi_steps=8, pair_hidden=16, pair_max_videos=20)
    cfg["MEMORY"]["SAE"].update(features=48, k=3, aux_k=8, dead_after=10, resample_every=20)
    cfg["MEMORY"]["camera"].update(pca_dim=4, window_s=12.0, min_steps=3)
    cfg["EARLY"].update(pre_window_s=8.0, neg_gap_s=10.0, steps=120, batch_pos=4, batch_neg=8, sustain_s=1.6, cooldown_s=4.0, leads_s=[2, 4, 6], supported_min_clips=2, kernel_steps=4)
    cfg["EVAL"].update(LT_GRID=list(range(0, 7)), L_MAX=6, LT_LMAX_SENS=[3, 6])
    return cfg

_validate_config_A = validate_config
def validate_config(cfg):
    _validate_config_A(cfg)
    errs = []; M, E = cfg.get("MEMORY"), cfg.get("EARLY")
    if M is None or E is None: errs.append("MEMORY / EARLY sections missing (run cell B1)")
    else:
        if M["forecast_hi_steps"] <= M["forecast_lo_steps"]: errs.append("MEMORY.forecast_hi_steps must exceed forecast_lo_steps")
        if M["n_episodes"] < 1 or M["episode_steps"] < 2: errs.append("MEMORY.n_episodes >= 1 and episode_steps >= 2")
        if E["sustain_s"] < cfg["STEP_S"]: errs.append("EARLY.sustain_s must be at least one step")
        if not 0 < E["watch_ratio"] < 1: errs.append("EARLY.watch_ratio must be in (0,1)")
    if errs: raise ValueError("invalid CONFIG: " + "; ".join(errs))
    return True

validate_config(CONFIG); print("B config ok | hash", config_hash(CONFIG))

# %% [markdown]
# ## 🔴 S17. Run it (GPU)
#
# **BEFORE RUNNING THIS CELL: (1) RUNTIME MUST BE A T4 GPU. (2) RUN_FULL BELOW MUST BE True (OR SET VAW_RUN=1). (3) SMOKE MUST BE False IN S1. (4) UNSET VAW_SAMPLE_DIR. (5) KAGGLE_USERNAME AND KAGGLE_KEY COLAB SECRETS MUST EXIST (UCF-CRIME DOWNLOADS ITSELF INTO VAW/violence/ucf_crime). (6) THE SIX CATEGORY FOLDERS (VIDEOS: VIOLENCE AND NORMAL) MUST ALREADY BE INSIDE VAW/violence. (7) FOR A FIRST RUN LOWER MAX_VIDEOS IN S1. THE FREE COLAB SESSION ENDS AFTER ABOUT 12 H: RERUN THIS CELL AND IT RESUMES FROM THE CACHE.**
#
# *Why:* everything above defined and tested the parts on synthetic worlds. This cell runs the **real pipeline** on your data. It is off by default so that opening the notebook never starts a
# multi-hour job. Videos are read from `DRIVE_ROOT/DATA_DIR` (`VAW/violence`); everything this run writes (clean videos, caches, labels, checkpoints, metrics, figures, model card) goes to
# `DRIVE_ROOT/RESULTS_DIR` (`VAW/VAW_results/pipelinerunfull`), final results in `runs/<RUN_NAME>/`.
# For a quick check on a laptop or Colab CPU use `SMOKE=True` and point `VAW_SAMPLE_DIR` at the 12 sample clips (`<Category>/<clip>.mp4`).

# %%
RUN_FULL = os.environ.get("VAW_RUN", "") == "1"                 # <- set True to run the real pipeline

def stage_smoke_sample(sample_dir, cfg):
    """Copy the 12 sample clips into a temporary Drive-like root as the ExtrAnom dataset; only ExtrAnom is enabled."""
    root = Path(cfg["DRIVE_ROOT"]); dst = root / cfg["DATA_DIR"]
    for v in Path(sample_dir).rglob("*.mp4"):
        t = dst / v.parent.name / v.name; t.parent.mkdir(parents=True, exist_ok=True)
        if not t.exists():
            shutil.copy2(v, t)
    cfg["DATASETS"].update(xd_violence=False, ucf_crime=False); cfg["AUTO_DOWNLOAD_UCF"] = False; return dst

if RUN_FULL:
    cfg_run = copy.deepcopy(CONFIG)
    if SMOKE_ENV or CONFIG["SMOKE"]:
        import tempfile
        cfg_run = apply_smoke(cfg_run); cfg_run["DRIVE_ROOT"] = tempfile.mkdtemp(prefix="vaw_smoke_")
        if os.environ.get("VAW_SAMPLE_DIR"):
            stage_smoke_sample(os.environ["VAW_SAMPLE_DIR"], cfg_run)
    validate_config(cfg_run); print("config hash", config_hash(cfg_run)); RESULT = run_pipeline(cfg_run)
    print("LT-AUC", RESULT["lt"]["lt_auc"], "| verdict:", RESULT["verdict"]["claim"])
else:
    print("S17: RUN_FULL is False, nothing started. Set RUN_FULL = True (or VAW_RUN=1) to run the full pipeline on DRIVE_ROOT.")

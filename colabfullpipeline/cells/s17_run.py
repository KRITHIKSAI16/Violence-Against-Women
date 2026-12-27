# %% [markdown]
# ## 🔴 S17. Run it (GPU)
#
# **BEFORE RUNNING THIS CELL: (1) SMOKE MUST BE False IN S1. (2) FIRST RUN IT WITH CHECK_DATA = True: NO GPU, A FEW MINUTES, IT ONLY LISTS THE CLIPS AND START TIMES IT WOULD USE. (3) IF THAT LIST IS RIGHT, CHOOSE A T4 GPU RUNTIME, SET RUN_FULL = True AND RUN AGAIN. A DROPPED SESSION RESUMES WHEN YOU RERUN THE CELL.**
#
# *Why:* everything above defined and tested the parts on synthetic worlds. This cell runs the **real pipeline** on your data. It is off by default so that opening the notebook never starts a
# multi-hour job. Videos are read from `DRIVE_ROOT/DATA_DIR` (`VAW/violence`) and earlier runs are only read; everything this run writes goes to its own folder
# `DRIVE_ROOT/RESULTS_DIR` (`VAW/VAW_results/phase2_known_onsets`), final results in `runs/<RUN_NAME>/`. It stops with a message instead of writing into a folder it did not create.
# For a quick check on a laptop or Colab CPU use `SMOKE=True` and point `VAW_SAMPLE_DIR` at the 12 sample clips (`<Category>/<clip>.mp4`).

# %%
CHECK_DATA = False                                              # <- set True to list the clips and start times that would be used (no GPU)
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
elif CHECK_DATA:
    import pandas as pd
    validate_config(CONFIG); _t = pd.DataFrame(run_pipeline(CONFIG, prepare_only=True)); print(_t[_t["T_e"].notna()].drop(columns=["path", "error"]).to_string(index=False))
else:
    print("S17: RUN_FULL is False, nothing started. Set RUN_FULL = True (or VAW_RUN=1) to run the full pipeline on DRIVE_ROOT.")

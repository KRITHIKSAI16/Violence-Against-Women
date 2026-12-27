# %% [markdown]
# # VAW full pipeline: forecasting violence onset from tracked-person interaction (Phase II)
# One self-contained notebook, sections S0 to S15. Every tunable value is in the `CONFIG` cell (S1).
# **Why one notebook:** the team wants to change values and rerun experiments without touching `src/`. Logic proven in `src/`
# (tracking, stitching, ground plane, contact, following, Algorithm 1) is copied here and re-tested with the same synthetic worlds.
# **Status of claims:** nothing in this notebook is a result until you run it. Negative or partial results are reported as such.
#
# ## S0. Setup
#
# **BEFORE RUNNING THIS CELL: (1) RUNTIME > CHANGE RUNTIME TYPE > T4 GPU. (2) YOU MUST HAVE ACCESS TO THE SHARED DRIVE NAMED "VAW" AND ACCEPT THE GOOGLE DRIVE POPUP. (3) ONLY IF YOU SET AUTO_DOWNLOAD_UCF=True, ADD TWO COLAB SECRETS (KEY ICON IN THE LEFT BAR, NOTEBOOK ACCESS ON): KAGGLE_USERNAME AND KAGGLE_KEY (KAGGLE > SETTINGS > CREATE NEW TOKEN). (4) OPTIONAL: SECRET HF_TOKEN ONLY IF YOU WANT INTERNVIDEO2 (GATED).**
# *Why:* pinned installs, Drive mount, seeds and a version log make a run reproducible. On a laptop (`SMOKE=True`) nothing is installed or mounted.

# %%
import os, sys, json, time, math, random, hashlib, pickle, subprocess, platform, warnings, itertools, collections, copy, csv, glob, shutil
from pathlib import Path

IN_COLAB = "google.colab" in sys.modules or os.environ.get("COLAB_RELEASE_TAG") is not None
SMOKE_ENV = os.environ.get("VAW_SMOKE", "") == "1"          # the smoke test (tests/) sets this; in Colab set SMOKE in CONFIG instead

REQUIREMENTS = ["ultralytics", "lapx", "transformers", "librosa", "optuna", "scikit-learn", "opencv-python-headless", "decord", "scipy", "pandas", "matplotlib", "kagglehub"]
if IN_COLAB and not SMOKE_ENV:
    # versions are pinned in colabfullpipeline/requirements.txt; Colab ships torch, so it is not reinstalled
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *REQUIREMENTS], check=False)
    from google.colab import drive
    drive.mount("/content/drive")

import numpy as np
import torch

def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def version_log():
    out = {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__,
           "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    for mod in ("sklearn", "cv2", "optuna", "ultralytics", "transformers", "librosa", "pandas", "scipy"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:
            out[mod] = None                                   # missing optional packages are named, not hidden
    return out

seed_everything(0)
VERSIONS = version_log()
free_gb = shutil.disk_usage(".").free / 1e9
print("GPU:", VERSIONS["gpu"] or "none (CPU)", "| free disk: %.1f GB" % free_gb)
print(json.dumps(VERSIONS, indent=1))
assert free_gb > 0.2, "almost no free disk"

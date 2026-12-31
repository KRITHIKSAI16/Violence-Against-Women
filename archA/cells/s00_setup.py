# %% [markdown]
# # VAW Phase II, Architecture A: latent discovery and 2 / 5 / 10 s forecasting
# One self-contained notebook, sections S0 to S17, in the style of `colabfullpipeline/`. Every tunable value is in the `CONFIG` cell (S1); every part has a self-test on a synthetic world with a known answer;
# every stage caches to Drive and resumes. Source of truth for the design: `docs/PHASE2_SPEC.md` (from "VAW Phase II: latent-discovery architecture", Dec 28 2026).
# The notebook is **built from** `cells/s*.py` by `python archA/tools/build_notebook.py` (edit the `.py` cells, not the `.ipynb`).
#
# **What it does, in one paragraph.** A tiny edge gate picks which seconds of video reach the server. A frozen video encoder (InternVideo2-1B) turns 1.6 s windows into patch tokens; tracker boxes pool them into a global, a background and one token per person;
# every token is centred on its own clip's past. A person / pair / scene encoder and a future-latent predictor learn from video alone (no violence labels). A top-k sparse autoencoder turns the scene state into inspectable features.
# Only then are onset times used: offline discovery keeps the features that rise before onset (with a shuffled-onset negative control), and an additive readout turns them into risks R2 <= R5 <= R10, thresholded to a false-alarm budget. Every alert comes with an explanation card.
#
# **Status of claims:** nothing here is a result until you run it on the real data. Parts that need weights, a GPU or the datasets are marked 🔴 (free T4) or 🟣 (extra GPU needed); the logic around them is tested on synthetic worlds. A negative result (no feature survives the style control) is a valid outcome and the notebook reports it as such.
#
# ## S0. Setup
#
# **BEFORE RUNNING THIS CELL: (1) RUNTIME > CHANGE RUNTIME TYPE > T4 GPU. (2) YOU MUST HAVE ACCESS TO THE SHARED DRIVE "VAW" AND ACCEPT THE GOOGLE DRIVE POPUP. (3) OPTIONAL COLAB SECRETS: HF_TOKEN (INTERNVIDEO2 CHECKPOINT IS GATED), KAGGLE_USERNAME AND KAGGLE_KEY (AUTOMATIC UCF-CRIME DOWNLOAD).**
# *Why:* pinned installs, Drive mount, seeds and a version log make a run reproducible. On a laptop (`SMOKE=True` or `VAW_SMOKE=1`) nothing is installed or mounted.

# %%
import os, sys, json, time, math, random, hashlib, pickle, subprocess, platform, warnings, itertools, collections, copy, csv, glob, shutil, re, types
from pathlib import Path

IN_COLAB = "google.colab" in sys.modules or os.environ.get("COLAB_RELEASE_TAG") is not None
SMOKE_ENV = os.environ.get("VAW_SMOKE", "") == "1"          # the smoke test sets this; in Colab set SMOKE in CONFIG instead

REQUIREMENTS = ["ultralytics", "lapx", "transformers", "optuna", "scikit-learn", "opencv-python-headless", "decord", "scipy", "pandas", "matplotlib",
                "einops", "timm", "huggingface_hub", "kagglehub", "peft"]
if IN_COLAB and not SMOKE_ENV:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *REQUIREMENTS], check=False)   # Colab ships torch/numpy: not reinstalled
    from google.colab import drive
    drive.mount("/content/drive")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def version_log():
    out = {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__,
           "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    for mod in ("sklearn", "cv2", "optuna", "ultralytics", "transformers", "peft", "pandas", "scipy"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:
            out[mod] = None                                   # missing optional packages are named, not hidden
    return out

seed_everything(0)
VERSIONS = version_log()
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
free_gb = shutil.disk_usage(".").free / 1e9
print("GPU:", VERSIONS["gpu"] or "none (CPU)", "| free disk: %.1f GB" % free_gb)
print(json.dumps(VERSIONS, indent=1))
assert free_gb > 0.2, "almost no free disk"

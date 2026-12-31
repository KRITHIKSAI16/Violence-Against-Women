"""Smoke test: execute the whole notebook with nbconvert (CPU, VAW_SMOKE=1): every self-test runs on synthetic worlds; the real-run cells print that they are off.

    python archB/tests/smoke_test.py

Needs: jupyter nbconvert (pip install nbconvert ipykernel). Budget: about 15-25 minutes on a laptop CPU (S8, S10, S13 and S17 are the slow ones)."""
import os, subprocess, sys, tempfile, time
from pathlib import Path

root = Path(__file__).resolve().parents[1]; nb = root / "VAW_archB.ipynb"
env = dict(os.environ, VAW_SMOKE="1"); out = Path(tempfile.mkdtemp()) / "executed.ipynb"; t = time.time()
r = subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--ExecutePreprocessor.timeout=1800", "--output", str(out), str(nb)], env=env)
print(f"nbconvert exit {r.returncode} in {time.time() - t:.0f}s"); sys.exit(r.returncode)

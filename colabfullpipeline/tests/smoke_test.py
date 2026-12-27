"""Smoke test: execute the notebook end to end on the 12 sample clips (CPU, SMOKE mode).

    python tests/smoke_test.py [path/to/data/sample]

Without a sample folder it still runs every self-test cell (S0 to S16) and the S17 cell reports that the real run is off.
Needs: jupyter nbconvert (pip install nbconvert ipykernel). Budget: under 10 minutes on CPU."""
import os, subprocess, sys, tempfile, time
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]; nb = root / "VAW_full_pipeline.ipynb"
    env = dict(os.environ, VAW_SMOKE="1"); sample = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("VAW_SAMPLE_DIR", "")
    if sample and Path(sample).exists():
        env.update(VAW_RUN="1", VAW_SAMPLE_DIR=str(Path(sample).resolve()))
    else:
        print("no sample folder given: running the self-tests only (pass data/sample to run the pipeline on the 12 clips)")
    out = Path(tempfile.mkdtemp()) / "executed.ipynb"; t = time.time()
    r = subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--ExecutePreprocessor.timeout=600", "--output", str(out), str(nb)], env=env)
    dt = time.time() - t; print(f"nbconvert exit {r.returncode} in {dt:.0f}s (budget 600s)")
    if r.returncode == 0 and dt > 600:
        print("FAILED: over the 10 minute budget"); sys.exit(1)
    sys.exit(r.returncode)


if __name__ == "__main__":          # importing this file (e.g. pytest collecting it) must not start the notebook
    main()

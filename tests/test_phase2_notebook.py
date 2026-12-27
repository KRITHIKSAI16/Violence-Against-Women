"""The Phase II notebook is generated from colabfullpipeline/cells/: it must not drift from them, start a run on opening, or point at another run's folder."""
import importlib.util
from pathlib import Path

import pytest

nbformat = pytest.importorskip("nbformat")
ROOT = Path(__file__).resolve().parents[1] / "colabfullpipeline"


def _build(out):
    spec = importlib.util.spec_from_file_location("build_notebook", ROOT / "tools" / "build_notebook.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.build(out)[0]


def test_committed_notebook_matches_the_cells_and_has_no_outputs(tmp_path):
    want = nbformat.read(_build(tmp_path / "n.ipynb"), 4)
    have = nbformat.read(ROOT / "VAW_full_pipeline.ipynb", 4)
    assert [(c.cell_type, c.source) for c in have.cells] == [(c.cell_type, c.source) for c in want.cells], "run: python colabfullpipeline/tools/build_notebook.py"
    assert all(not c.get("outputs") for c in have.cells)


def test_defaults_are_safe_on_the_shared_drive():
    cfg = (ROOT / "cells" / "s01_config.py").read_text(encoding="utf-8")
    run = (ROOT / "cells" / "s17_run.py").read_text(encoding="utf-8")
    assert 'RESULTS_DIR="VAW_results/phase2_known_onsets"' in cfg and "AUTO_DOWNLOAD_UCF=False" in cfg and "UCF_AUGMENTED=False" in cfg
    assert "CHECK_DATA = False" in run and 'RUN_FULL = os.environ.get("VAW_RUN", "") == "1"' in run


def test_importing_the_smoke_test_runs_nothing():
    spec = importlib.util.spec_from_file_location("smoke_test", ROOT / "tests" / "smoke_test.py")
    spec.loader.exec_module(importlib.util.module_from_spec(spec))

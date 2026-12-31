"""Assemble VAW_archB.ipynb: archB is self-contained, so it contains architecture A's cells (S0-S17: perception, tokens, trunk, discovery, readout, explanations) followed by B's cells.

Order: archB/cells/b00_*.py (intro), archA/cells/s00..s17 (NOT s18_run: A's own run cells), archB/cells/b01.. (config extension, memory, early warning, driver, run cells).
Usage: python archB/tools/build_notebook.py [out.ipynb]
"""
import importlib.util
import sys
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("build_a", HERE.parent / "archA" / "tools" / "build_notebook.py")
build_a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build_a)


def build(out):
    nb = nbf.v4.new_notebook()
    b_files = sorted((HERE / "cells").glob("b*.py"), key=lambda p: p.name)
    a_files = sorted((p for p in (HERE.parent / "archA" / "cells").glob("s*.py") if p.name != "s18_run.py"), key=lambda p: p.name)
    order = [p for p in b_files if p.name.startswith("b00")] + a_files + [p for p in b_files if not p.name.startswith("b00")]
    for p in order:
        nb.cells += build_a.parse(p.read_text(encoding="utf-8"))
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.metadata["accelerator"] = "GPU"
    nbf.write(nb, out)
    return out, len(nb.cells)


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else HERE / "VAW_archB.ipynb"
    o, n = build(out)
    print(f"wrote {o} ({n} cells)")

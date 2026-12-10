"""Assemble VAW_full_pipeline.ipynb from cells/*.py (percent format: '# %%' code cell, '# %% [markdown]' markdown cell).

Usage: python colabfullpipeline/tools/build_notebook.py
Cell files are concatenated in name order (s00_, s01_, ...). The notebook is the deliverable; the cell files keep diffs readable.
"""
import re
import sys
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent.parent
MARK = re.compile(r"^# %%(?: \[(markdown)\])?\s*$")


def parse(text):
    cells, kind, buf = [], None, []

    def flush():
        if kind is None:
            return
        body = "\n".join(buf).strip("\n")
        if kind == "markdown":
            body = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in body.split("\n"))
            cells.append(nbf.v4.new_markdown_cell(body))
        elif body.strip():
            cells.append(nbf.v4.new_code_cell(body))

    for line in text.split("\n"):
        m = MARK.match(line)
        if m:
            flush()
            kind, buf = ("markdown" if m.group(1) else "code"), []
        else:
            buf.append(line)
    flush()
    return cells


def build(out=None):
    nb = nbf.v4.new_notebook()
    for p in sorted((HERE / "cells").glob("s*.py")):
        nb.cells += parse(p.read_text(encoding="utf-8"))
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.metadata["accelerator"] = "GPU"
    out = Path(out) if out else HERE / "VAW_full_pipeline.ipynb"
    nbf.write(nb, out)
    return out, len(nb.cells)


if __name__ == "__main__":
    o, n = build(sys.argv[1] if len(sys.argv) > 1 else None)
    print(f"wrote {o} ({n} cells)")

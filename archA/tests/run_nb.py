"""Execute the notebook's code cells in one namespace (fast path for development; the real smoke test uses nbconvert)."""
import sys, os, time
import nbformat
nb = nbformat.read(sys.argv[1], 4)
upto = int(sys.argv[2]) if len(sys.argv) > 2 else 10**9
g = {"__name__": "__main__"}
for i, c in enumerate(nb.cells):
    if c.cell_type == "code" and i < upto:
        t = time.time(); exec(compile(c.source, f"cell{i}", "exec"), g); print(f"[cell {i} {time.time()-t:.1f}s]")

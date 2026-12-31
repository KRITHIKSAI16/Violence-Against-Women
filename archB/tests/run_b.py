"""Run only B's own self-tests (all of A's skipped). Usage: python archB/tests/run_b.py [N ...]  (N = B section numbers or 'sNN' A sections to ALSO run)"""
import sys, time, nbformat
extra = sys.argv[1:]; nb = nbformat.read("archB/VAW_archB.ipynb", 4); g = {"__name__": "__main__"}; t = time.time()
skip = tuple(f"_selftest_s{i}()" for i in range(2, 30) if f"s{i}" not in extra)
for i, c in enumerate(nb.cells):
    if c.cell_type != "code": continue
    src = c.source.rstrip()
    for h in skip:
        if src.endswith(h): src = src[:-len(h)]
    exec(compile(src, f"cell{i}", "exec"), g)
print("done in %.0fs" % (time.time() - t))

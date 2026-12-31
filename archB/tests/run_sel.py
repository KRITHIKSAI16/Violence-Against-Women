import sys, time, nbformat
want = sys.argv[1:]                                  # section numbers whose self-test to RUN (all others skipped)
nb = nbformat.read("archB/VAW_archB.ipynb", 4); g = {"__name__": "__main__"}; t = time.time()
skip = tuple(f"_selftest_s{i}()" for i in range(2, 30) if str(i) not in want)
for i, c in enumerate(nb.cells):
    if c.cell_type != "code": continue
    src = c.source.rstrip()
    for h in skip:
        if src.endswith(h): src = src[:-len(h)]
    exec(compile(src, f"cell{i}", "exec"), g)
print("done in %.0fs" % (time.time() - t))

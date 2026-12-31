# %% [markdown]
# ### B4b. Self-test of B's report
# **BEFORE RUNNING THIS CELL: NOTHING TO CHANGE.** Builds B's report from the run left by the B4 self-test and checks the folders (`archB/<run>/overall`, `per_video`), the supported-lead table and the WATCH / ALERT columns.

# %%
def _selftest_b4b():
    R = globals().get("_B4_RUN")
    if R is None: print("B4b self-test skipped (B4 was not run)"); return
    met = R.stage_report(); ov = R.p("overall"); assert "archB" in str(R.root) and (ov / "report.html").exists() and (ov / "metrics.json").exists() and (ov / "tables" / "supported_leads.csv").exists() and (ov / "tables" / "ablations.csv").exists() and (ov / "figures" / "supported_leads.png").exists()
    pvd = R.p("per_video"); vids = [p_.name for p_ in pvd.iterdir()]; assert vids and all((pvd / v / f).exists() for v in vids for f in ("result.json", "series.csv", "timeline.png")); import pandas as pd; sr = pd.read_csv(pvd / vids[0] / "series.csv"); assert "state_0normal_1watch_2alert" in sr.columns and "camera_score" in sr.columns
    html = (ov / "report.html").read_text(encoding="utf-8"); assert "architecture B" in html and "Supported leads" in html.replace("_", " ") or "supported" in html.lower()
    assert json.load(open(ov / "metrics.json"))["arch"] == "B"
    print("B4b self-test ok: B's report (arch B folders, supported-lead table, ablations, per-video series with WATCH / ALERT states)")

_selftest_b4b()

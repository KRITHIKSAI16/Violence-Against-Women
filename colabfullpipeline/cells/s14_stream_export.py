# %% [markdown]
# ## S14. Streaming inference (Algorithm 3) and the alert video
#
# **BEFORE RUNNING THIS CELL: NOTHING TO CHANGE.**
# *Why:* the deployed system must work frame by frame, not on whole clips. `StreamingRunner` keeps the rolling buffer of fused steps and, for every new step, returns the risk for each horizon
# and applies the alert policy (K of N, cooldown, hysteresis). Its output is **identical to the offline pass** (tested). It runs here on cached step tensors; a live camera needs the per-frame
# perception of S5 to produce those steps. The alert video follows the repo rule: **it ends before the violent act and shows an end card instead** (the cut is `T_e - margin`; a violent clip
# with no known onset is refused, never rendered in full).

# %%
class StreamingRunner:
    """Online Algorithm 3. push(step) -> dict(risk (H,), score, alert bool). Keeps the history of step tensors (at most `max_steps`; beyond that the oldest are dropped, which only
    matters for GRU / deep-transformer memories: attention over the last MEMORY_S seconds is exact)."""

    def __init__(self, model, cfg, tau, video_dim=8, max_steps=600, device=None):
        self.m = model.eval(); self.cfg = cfg; self.tau = tau; self.dev = device or DEVICE; self.m.to(self.dev); self.hist = []; self.max = max_steps; self.vd = video_dim
        self.scores, self.times, self.last_alert, self.armed = [], [], -1e18, True; self.ds = None

    @torch.no_grad()
    def push(self, rec_step):
        """rec_step: one-step record (the S6b arrays for ONE step, leading dim 1) -> result dict."""
        self.hist.append(rec_step); self.hist = self.hist[-self.max:]
        st = {k: np.concatenate([h[k] for h in self.hist], 0) for k in ("times", "nodes", "node_mask", "edges", "adj", "key_pair", "video_avail")}
        st["blocks"] = {b: np.concatenate([h["blocks"][b] for h in self.hist], 0) for b in BLOCK_DIMS}; st["avail"] = {b: np.concatenate([h["avail"][b] for h in self.hist], 0) for b in BLOCK_DIMS}
        st["video"] = np.concatenate([h["video"] for h in self.hist], 0) if self.hist[0]["video"] is not None else None
        S = len(st["times"]); rec = dict(clip_id="stream", dataset="stream", klass="normal", steps=st, y=np.zeros((S, len(self.cfg["HORIZONS"])), np.float32), mask=np.zeros((S, len(self.cfg["HORIZONS"])), np.float32),
                                         pre=np.zeros(S, np.float32), weight=1.0, T_e=None)
        b = to_device(pad_batch([RecordDataset([rec], self.cfg, train=False, video_dim=self.vd).full_item(0)]), self.dev); out = self.m(b)
        risk = out["prob"][0, -1].cpu().numpy(); t = float(st["times"][-1]); self.scores.append(risk); self.times.append(t); A = self.cfg["ALERT"]
        e = effective_scores(np.array(self.scores), A["K"], A["N"])[-1]; alert = False
        if not self.armed and e < 0.8 * self.tau:
            self.armed = True
        if self.armed and e >= self.tau and t - self.last_alert >= A["cooldown_s"]:
            alert = True; self.last_alert = t; self.armed = False
        return dict(risk=risk, score=float(e), alert=alert, t=t)


def slice_step(st, s):
    """One step (index s) of a step dict as a record for StreamingRunner.push."""
    return dict(times=st["times"][s:s + 1], nodes=st["nodes"][s:s + 1], node_mask=st["node_mask"][s:s + 1], edges=st["edges"][s:s + 1], adj=st["adj"][s:s + 1], key_pair=st["key_pair"][s:s + 1],
                video_avail=st["video_avail"][s:s + 1], blocks={b: v[s:s + 1] for b, v in st["blocks"].items()}, avail={b: v[s:s + 1] for b, v in st["avail"].items()}, video=None if st["video"] is None else st["video"][s:s + 1])


def stream_clip(model, rec, cfg, tau, vd=8):
    r = StreamingRunner(model, cfg, tau, vd); out = [r.push(slice_step(rec["steps"], s)) for s in range(len(rec["steps"]["times"]))]; return out


def render_alert_video(src, dst, times, risk, alert_times, horizons, onset_s=None, klass="violent", margin_s=1.0, card_s=2.0, text_note="Footage ends here. The violent part is not shown."):
    """Overlay the risk bars (one per horizon) and an ALERT banner on the clip, and END the video before the violent act (T_e - margin_s), followed by an end card.
    Normal clips are rendered in full. A violent clip with no onset raises: the act could be shown. Returns (n_footage_frames, n_card_frames)."""
    if klass == "violent" and onset_s is None:
        raise ValueError("refusing to render a violent clip without a known onset: the act could be shown")
    cap = cv2.VideoCapture(str(src)); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0; W, H = int(cap.get(3)), int(cap.get(4)); wr = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    cut = (onset_s - margin_s) if (klass == "violent") else float("inf"); i, n_foot = 0, 0; times = np.asarray(times); risk = np.asarray(risk); alert_times = list(alert_times)
    while True:
        ok, fr = cap.read()
        if not ok or i / fps >= cut:
            break
        t = i / fps; s = int(np.searchsorted(times, t, side="left")); s = min(s, len(times) - 1); r = risk[s]                          # the latest step that has ended by time t is s-1: use it
        if s > 0 and times[s] > t:
            r = risk[s - 1]
        for k, h in enumerate(horizons):
            y0 = 12 + 16 * k; cv2.rectangle(fr, (24, y0), (24 + int(100 * r[k]), y0 + 10), (0, 0, 255) if r[k] > 0.5 else (0, 160, 255), -1); cv2.rectangle(fr, (24, y0), (124, y0 + 10), (255, 255, 255), 1)
            cv2.putText(fr, f"+{h}s", (130, y0 + 9), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
        if any(a <= t < a + 3.0 for a in alert_times):
            cv2.rectangle(fr, (0, H - 22), (W, H), (0, 0, 200), -1); cv2.putText(fr, "ALERT: risk of violence rising", (6, H - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        wr.write(fr); i += 1; n_foot += 1
    cap.release(); n_card = int(card_s * fps)
    for _ in range(n_card):
        card = np.full((H, W, 3), (30, 30, 30), np.uint8); cv2.putText(card, text_note[:60], (10, H // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1); wr.write(card)
    wr.release(); return n_foot, n_card


def _selftest_s14():
    cfg = copy.deepcopy(CONFIG); cfg.update(D_MODEL=32, GRAPH_DIM=16, N_HEADS=2, MEMORY_S=10); cfg["GRAPH"]["hidden"] = 24; cfg["BLOCKS"].update(audio=True, scene=True, vehicle_obj=True, weapon=True); cfg["ALERT"].update(K=2, N=3, cooldown_s=5)
    recs = synth_records(2, 2, cfg, seed=21, S_range=(40, 46), decoy=0.0); vd = recs[0]["steps"]["video"].shape[1]
    for at in ("proposal", "uniform_mean", "causal_transformer", "gru"):
        c = copy.deepcopy(cfg); c["ATTN_TYPE"] = at; torch.manual_seed(0); model = RiskModel(c, vd).eval(); P, _ = predict_records(model, recs[:1], c, vd); off = P[recs[0]["clip_id"]]
        on = stream_clip(model, recs[0], c, 0.5, vd); assert np.allclose(np.stack([o["risk"] for o in on]), off, atol=1e-5), f"streaming differs from the offline pass ({at})"
    # alert policy online == offline events
    c = copy.deepcopy(cfg); torch.manual_seed(0); model = RiskModel(c, vd).eval(); on = stream_clip(model, recs[0], c, float(np.median([o["score"] for o in stream_clip(model, recs[0], c, 0.5, vd)])), vd)
    tau = float(np.median([o["score"] for o in on])) if False else float(np.median([o["score"] for o in stream_clip(model, recs[0], c, 0.5, vd)]))
    P, _ = predict_records(model, recs[:1], c, vd); e = effective_scores(P[recs[0]["clip_id"]], c["ALERT"]["K"], c["ALERT"]["N"]); off_ev = alert_events(e, recs[0]["steps"]["times"], tau, c["ALERT"]["cooldown_s"])
    on_ev = [o["t"] for o in stream_clip(model, recs[0], c, tau, vd) if o["alert"]]; assert on_ev == off_ev, (on_ev, off_ev)
    # the alert video ends before the act: source frames carry their index in a corner pixel
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        src = Path(d) / "s.mp4"; wr = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"mp4v"), 10, (160, 120))
        for i in range(100):
            fr = np.full((120, 160, 3), 60, np.uint8); fr[-8:, -8:] = min(255, 2 + i * 2); wr.write(fr)                                  # lossy codec: the corner level still orders frames
        wr.release(); times = np.arange(1, 21) * 0.5; risk = np.tile(np.linspace(0.1, 0.9, 20)[:, None], (1, 3)); out = Path(d) / "o.mp4"
        nf, nc = render_alert_video(src, out, times, risk, [4.0], cfg["HORIZONS"], onset_s=6.0, klass="violent", margin_s=1.0); assert nf == 50 and nc == 20, (nf, nc)       # footage 0-5 s, then a 2 s card
        cap = cv2.VideoCapture(str(out)); frames = []
        while True:
            ok, fr = cap.read()
            if not ok: break
            frames.append(fr)
        cap.release(); assert len(frames) == 70; lv = [int(f[-4, -4].mean()) for f in frames[:50]]; assert max(lv) < 2 + 55 * 2 + 12 and max(lv) > lv[0], "footage must stop before the act (source frame 55+ never appears)"
        assert abs(float(frames[60].mean()) - 30) < 8 and frames[60][-4, -4].mean() < 40, "end card after the footage"
        try:
            render_alert_video(src, Path(d) / "x.mp4", times, risk, [], cfg["HORIZONS"], onset_s=None, klass="violent"); raise SystemExit("S14 FAILED: rendered a violent clip without an onset")
        except ValueError:
            pass
        nf2, _ = render_alert_video(src, Path(d) / "n.mp4", times, risk, [], cfg["HORIZONS"], klass="normal"); assert nf2 == 100, "Normal clips are rendered whole"
    return len(on_ev)

_nev = _selftest_s14()
print(f"S14 OK  streaming output equals the offline pass for 4 memory types; online alert times equal offline ({_nev} alert(s)); the video stops 1 s before the onset and shows an end card; unknown-onset violent clips are refused")


# %% [markdown]
# ## S15. Export: results, figures, config snapshot, model card
#
# **BEFORE RUNNING THIS CELL: NOTHING TO CHANGE.** THE REAL EXPORT GOES TO VAW/VAW_results/pipelinerunfull/runs/<RUN_NAME>/ (WRITTEN BY S17).
# *Why:* a run must be reproducible and reviewable. Everything goes to `runs/<RUN_NAME>/`: `config.json` + hash, `metrics.json`, `tables/*.csv`, `figures/*.png` and a **model card** that states the intended
# use, the non-uses, the known failure modes and the subgroup results (spec section 12). Nothing here contains video frames or crops.

# %%
MODEL_CARD = """# Model card: VAW violence-onset forecasting (research prototype)

**Run** {run} | **config hash** {hash} | **commit** {commit} | **date** {date}

## Intended use
Research on forecasting the onset of interpersonal violence from tracked-person interaction geometry, scene context and (where available) audio / object cues, evaluated with a lead-time-aware metric.
Output is an **operator alert with per-horizon risk scores** for a human to review. It is not an automated decision.

## Not intended for
Enforcement decisions, profiling, identifying or tracking individuals across cameras, scoring a person (as opposed to a situation), or any use without a human in the loop. Area-level crime statistics are used only to
shift an alert threshold (sensitivity analysis), never to flag individuals.

## Data
{data}

## Results (test sets, never used for any choice)
{results}

## Shortcut audit
{shortcuts}

## Subgroup results (recall at the fixed threshold, false alarms per hour; slices with too few clips are marked)
{slices}

## Safeguards in force
* No identity: no face recognition, no re-identification across cameras, no stored crops; track ids are per-clip integers.
* Gender channel: {gender}. It is a visible-presentation estimate, `unknown` below the confidence floor, never the only trigger.
* Emotion: only posture / motion descriptors; any face-based block is an ablation named 'facial configuration' (facial movements do not reliably signal emotion).
* Language models only for Tier B onset proposals and an ablation caption block; captions are scrubbed of violence, category, appearance, gender and age words.
* Crime prior: {prior}.

## Known limits
2D views; approximate metres (60 degree field of view, 1.7 m people); small or distant people are missed; Normal clips can be a different source (filming style identifies them: see the shortcut audit);
labels come from clip categories and a few human onsets; pseudo-onsets (Tier B) are noisier; weapons are a few pixels in CCTV; gender estimators are unreliable at low resolution and in low light
(Gender Shades reports error gaps up to 34.7 points between subgroups for face classifiers); visual precursors are a weak signal in the stalking literature compared with prior violence and threats.
"""


def _fmt_table(rows, cols):
    if not rows:
        return "(none)"
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] + ["| " + " | ".join(("%.3f" % r[c]) if isinstance(r.get(c), (float, np.floating)) else str(r.get(c, "")) for c in cols) + " |" for r in rows])


def _write_csv(path, rows):
    rows = list(rows)
    if not rows:
        return
    cols = list(dict.fromkeys(k for r in rows for k in r)); Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); [w.writerow({k: (float(v) if isinstance(v, (np.floating,)) else v) for k, v in r.items()}) for r in rows]


def _json_safe(o):
    if isinstance(o, dict):
        return {str(k): _json_safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_json_safe(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


def save_figures(fig_dir, auc_l=None, reliability=None, risk_example=None):
    """LT-AUC curve (AUC_l against l), reliability diagram, and a risk timeline of one clip."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig_dir = Path(fig_dir); fig_dir.mkdir(parents=True, exist_ok=True); paths = []
    if auc_l:
        f, ax = plt.subplots(figsize=(4.5, 3)); ls = sorted(auc_l); ax.plot(ls, [auc_l[l] for l in ls], "o-"); ax.axhline(0.5, color="grey", ls=":"); ax.set_xlabel("required lead l (s)"); ax.set_ylabel("AUC_l"); ax.set_ylim(0.3, 1.02)
        ax.set_title("AUC against required lead time"); f.tight_layout(); p = fig_dir / "auc_vs_lead.png"; f.savefig(p, dpi=120); plt.close(f); paths.append(p)
    if reliability:
        f, ax = plt.subplots(figsize=(4, 4)); ax.plot([0, 1], [0, 1], "k:")
        for h, rows in reliability.items():
            if rows: ax.plot([r[0] for r in rows], [r[1] for r in rows], "o-", label=f"+{h}s")
        ax.set_xlabel("predicted"); ax.set_ylabel("observed"); ax.legend(); ax.set_title("reliability"); f.tight_layout(); p = fig_dir / "reliability.png"; f.savefig(p, dpi=120); plt.close(f); paths.append(p)
    if risk_example:
        t, R, Te, hs = risk_example; f, ax = plt.subplots(figsize=(6, 2.8))
        for k, h in enumerate(hs):
            ax.plot(t, R[:, k], label=f"+{h}s")
        if Te is not None: ax.axvline(Te, color="r", ls="--", label="onset")
        ax.set_xlabel("time (s)"); ax.set_ylabel("risk"); ax.legend(ncol=4, fontsize=7); f.tight_layout(); p = fig_dir / "risk_timeline.png"; f.savefig(p, dpi=120); plt.close(f); paths.append(p)
    return paths


def export_run(run_dir, cfg, metrics, tables, figures=None, card_fields=None):
    """Write config + hash, metrics.json, tables/*.csv, figures, model card. Returns the list of written paths."""
    run_dir = Path(run_dir); (run_dir / "tables").mkdir(parents=True, exist_ok=True); written = []
    (run_dir / "config.json").write_text(json.dumps(_json_safe(cfg), indent=1, default=str)); (run_dir / "config.hash").write_text(config_hash(cfg)); (run_dir / "metrics.json").write_text(json.dumps(_json_safe(metrics), indent=1, default=str))
    written += [run_dir / "config.json", run_dir / "config.hash", run_dir / "metrics.json"]
    for name, rows in tables.items():
        _write_csv(run_dir / "tables" / f"{name}.csv", rows); written.append(run_dir / "tables" / f"{name}.csv")
    if figures:
        written += save_figures(run_dir / "figures", **figures)
    cf = dict(run=cfg["RUN_NAME"], hash=config_hash(cfg), commit=git_commit(), date=time.strftime("%Y-%m-%d"), data="(see tables/audit.csv)", results="(see metrics.json)", shortcuts="(see tables/shortcut_probes.csv)",
              slices="(see tables/slices.csv)", gender="ON (ablated, see RQ9)" if cfg["BLOCKS"]["gender_dyad"] else "OFF", prior="mode = " + cfg["PRIOR_MODE"] + " (threshold offset only)")
    cf.update(card_fields or {}); (run_dir / "MODEL_CARD.md").write_text(MODEL_CARD.format(**cf), encoding="utf-8"); written.append(run_dir / "MODEL_CARD.md"); return written


def _selftest_s15():
    import tempfile
    cfg = copy.deepcopy(CONFIG); cfg["RUN_NAME"] = "unit"
    rows = [dict(slice="res_low", n=10, recall=0.5, recall_lo=0.2, recall_hi=0.8, status="ok"), dict(slice="group=F-F", n=2, status="too small")]
    with tempfile.TemporaryDirectory() as d:
        w = export_run(Path(d) / "runs" / "unit", cfg, dict(lt_auc=np.float64(0.7), auc_l={0.0: 0.9, 5.0: 0.7}), dict(slices=rows, audit=[dict(dataset="A", n=3)]),
                       figures=dict(auc_l={0: 0.9, 2: 0.8, 5: 0.7}, reliability={2: [(0.1, 0.1, 5), (0.9, 0.8, 5)]}, risk_example=(np.arange(10) * 0.5, np.random.rand(10, 3), 3.0, [2, 5, 10])),
                       card_fields=dict(slices=_fmt_table(rows, ["slice", "n", "status", "recall"])))
        assert all(Path(p).exists() and Path(p).stat().st_size > 0 for p in w), [p for p in w if not Path(p).exists()]
        m = json.loads((Path(d) / "runs/unit/metrics.json").read_text()); assert m["lt_auc"] == 0.7 and json.loads((Path(d) / "runs/unit/config.json").read_text())["RUN_NAME"] == "unit"
        assert (Path(d) / "runs/unit/config.hash").read_text() == config_hash(cfg) and len(list((Path(d) / "runs/unit/figures").glob("*.png"))) == 3
        card = (Path(d) / "runs/unit/MODEL_CARD.md").read_text(encoding="utf-8")
        for need in ("Intended use", "Not intended for", "Known limits", "Subgroup results", "too small", "No identity", "Gender channel: OFF", "human in the loop" if False else "operator alert"):
            assert need in card, need
        assert "Crime prior: mode = off" in card
    return len(w)

_nw = _selftest_s15()
print(f"S15 OK  {_nw} files written (config + hash, metrics, tables, 3 figures, model card with intended use / non-use / limits / subgroup table)")

# %% [markdown]
# ## S6c. Clip records, targets, and a synthetic benchmark world
# *Why:* every later section works on a list of **records** (one per clip: step tensors + labels + style + split + weight). `attach_targets` turns an onset into
# horizon labels, masks and the pre-violence window (S4). `synth_records` builds a *known-answer* world with the same tensor layout as real clips: a risk ramp
# before each onset, decoy ramps in negatives, and a dial (`style_leak`) that lets filming style identify the class. The model, loss, metrics and shortcut probes
# are tested on it: a good pipeline must find the real signal when it exists, and must NOT claim success when only style exists.

# %%
def style_vector(row, cam=None, n_steps_=None, step_s=0.5):
    """Filming-style descriptors of a clip: what identifies a source, not behaviour (resolution, fps, brightness, camera motion, length)."""
    return dict(log_h=math.log(max(row.get("height") or 1, 1)), log_w=math.log(max(row.get("width") or 1, 1)), fps=float(row.get("fps") or 0.0),
                brightness=float((cam or {}).get("brightness", 128.0)), cam_moving=float((cam or {}).get("moving", 0.0)),
                duration_s=float(row.get("duration_s") or (n_steps_ or 0) * step_s))


STYLE_KEYS = ["log_h", "log_w", "fps", "brightness", "cam_moving", "duration_s"]


def attach_targets(rec, cfg, censor=False):
    """Fill y (S,H), mask (S,H), pre (S,) from status / T_e (spec 4.4). Sample weight = tier weight."""
    st = rec["steps"]; times = st["times"]; H = cfg["HORIZONS"]; t_end = float(times[-1]) if len(times) else 0.0
    y, m = horizon_targets(rec.get("T_e"), t_end, np.concatenate([[0.0], times[:-1]]) if len(times) else times, H, rec["status"])   # decision at the START of each step window
    if censor:
        m = censor_tail(y, m, np.concatenate([[0.0], times[:-1]]), H, t_end)
    rec.update(y=y.astype(np.float32), mask=m.astype(np.float32), pre=pre_window(rec.get("T_e"), times, max(H)).astype(np.float32), t_end=t_end)
    return rec


# ---------- synthetic world ----------
def _ramp(S, start, end):
    s = np.arange(S, dtype=float); return np.clip((s - start) / max(end - start, 1e-9), 0, 1)


def synth_steps(rng, S, onset_step, cfg, ramp_steps=20, signal=1.0, decoy=False, style=None, audio=True, video_dim=8):
    """Step tensors in the S6b layout. Key pair = slots 0 and 1. Positive: a ramp over `ramp_steps` before `onset_step` (closing, shrinking distance, weight,
    approach-from-behind, following). Decoy: the same ramp that ends WITHOUT violence. style = dict(brightness, cam_moving) is written into the camera /
    time_light blocks (that is how a shortcut reaches the model)."""
    nodes = (0.05 * rng.randn(S, NMAX, len(NODE_COLS))).astype(np.float32); nmask = np.zeros((S, NMAX), np.float32); nmask[:, :3] = 1
    edges = np.zeros((S, NMAX, NMAX, len(EDGE_COLS)), np.float32); adj = np.zeros((S, NMAX, NMAX), np.float32); ci = {c: EDGE_COLS.index(c) for c in EDGE_COLS}
    if onset_step is not None:
        r = _ramp(S, onset_step - ramp_steps, onset_step)
    elif decoy:
        c = int(rng.randint(ramp_steps, max(ramp_steps + 1, S - 3))); r = _ramp(S, c - ramp_steps, c) * (np.arange(S) <= c) * 0.8     # ramps up, then stops with no event
    else:
        r = np.zeros(S)
    r = signal * r
    for a, b in ((0, 1), (1, 0)):
        e = edges[:, a, b]
        e[:, ci["weight"]] = np.clip(0.08 + 0.05 * rng.randn(S) + 0.8 * r, 0, 1); e[:, ci["closing"]] = np.clip(0.05 * rng.randn(S) + 0.6 * r, -1, 1)
        e[:, ci["d3"]] = np.clip(0.55 - 0.4 * r + 0.04 * rng.randn(S), 0.05, 1); e[:, ci["d2"]] = e[:, ci["d3"]]; e[:, ci["zone"]] = np.clip(e[:, ci["d3"]] * 2, 0, 1)
        e[:, ci["behind_ij"]] = (rng.rand(S) < 0.7 * r).astype(np.float32) if a == 0 else 0; e[:, ci["follow_ij"]] = (rng.rand(S) < 0.5 * r).astype(np.float32) if a == 0 else 0
        e[:, ci["ground_conf"]] = 1.0; e[:, ci["ang_ij"]] = np.clip(0.6 - 0.3 * r + 0.05 * rng.randn(S), 0, 1)
        adj[:, a, b] = np.where(e[:, ci["weight"]] >= 0.5, e[:, ci["weight"]], 0)
    blocks, avail = {}, {}
    for nm, d in BLOCK_DIMS.items():
        blocks[nm] = (0.05 * rng.randn(S, d)).astype(np.float32); avail[nm] = np.ones(S, bool)
    st_ = style or dict(brightness=120.0, cam_moving=0.0)
    blocks["camera"][:] = np.array([st_["cam_moving"], 0.3 * st_["cam_moving"], 0.0]); blocks["time_light"][:, 0] = st_["brightness"] / 255; blocks["time_light"][:, 1] = float(st_["brightness"] < 70)
    blocks["persistence_escalation"][:, 0] = np.clip(np.cumsum(r) / 20, 0, 1)
    for nm in ("gender_dyad", "face_expr", "text_caption"):
        blocks[nm][:] = 0; avail[nm][:] = False
    if not audio:
        blocks["audio"][:] = 0; avail["audio"][:] = False
    else:
        blocks["audio"][:, 6] = -0.6 + 0.4 * r                                                     # loudness creeps up before the act
    vid = (0.3 * rng.randn(S, video_dim)).astype(np.float32); vid[:, :2] += (0.8 * r)[:, None]
    times = ((np.arange(S) + 1) * cfg["STEP_S"]).astype(np.float32)
    return dict(times=times, nodes=nodes, node_mask=nmask, edges=edges, adj=adj, key_pair=np.zeros(S, int), blocks=blocks, avail=avail, video=vid, video_avail=np.ones(S, bool),
                pairs=[(0, 1)], n_frames=S * 5, fps=10.0, k=5)


def synth_records(n_pos, n_neg, cfg, seed=0, style_leak=0.0, decoy=0.3, signal=1.0, frac_B=0.5, len_leak=0.0, S_range=(36, 70), ramp_steps=20):
    """Synthetic clips with known answers. style_leak in [0,1]: how strongly resolution / fps / brightness / camera / length separate positives from negatives
    (1 = style alone identifies the class). Dataset 'B' has no audio (an availability shortcut check). Returns a list of records with targets attached."""
    rng = np.random.RandomState(seed); recs = []
    for idx in range(n_pos + n_neg):
        pos = idx < n_pos; ds = "B" if rng.rand() < frac_B else "A"
        S = int(rng.randint(*S_range)) + (int(len_leak * 12) if pos else 0)
        lean = style_leak if pos else 0.0
        sty = dict(brightness=float(np.clip(120 - 70 * lean + 15 * rng.randn(), 5, 250)), cam_moving=float(rng.rand() < 0.15 + 0.7 * lean))
        row = dict(height=int(np.round(np.exp(math.log(240) + lean * math.log(2.0) * 0 + (0.7 * lean) * -1 + 0.1 * rng.randn()))), width=int(300), fps=float(30 if not (pos and rng.rand() < lean) else 25),
                   duration_s=S * cfg["STEP_S"])
        row["height"] = int(np.round(480 * np.exp(-0.7 * lean + 0.08 * rng.randn())))
        so = int(rng.randint(ramp_steps + 2, S - 4)) if pos else None
        steps = synth_steps(rng, S, so, cfg, ramp_steps, signal, decoy=(not pos and rng.rand() < decoy), style=sty, audio=(ds == "A"))
        T_e = float(steps["times"][so - 1]) if pos else None                                             # onset at the START of step `so` -> the decision before it still sees the ramp
        rec = dict(clip_id=f"{'P' if pos else 'N'}{idx:04d}", dataset=ds, klass="violent" if pos else "normal", category="Syn" if pos else "Normal", split="train", dup_group=f"g{idx}",
                   style=style_vector(row, sty, S, cfg["STEP_S"]), steps=steps, status=STATUS_ONSET if pos else STATUS_NEG, T_e=T_e, tier="A", weight=1.0, n_steps=S)
        recs.append(attach_targets(rec, cfg))
    return recs


def style_matrix(recs):
    return np.array([[r["style"][k] for k in STYLE_KEYS] for r in recs], float)


def _selftest_s6c():
    cfg = CONFIG; recs = synth_records(20, 20, cfg, seed=1, style_leak=0.0)
    r = recs[0]; S = r["n_steps"]; assert r["y"].shape == (S, 3) and r["mask"].shape == (S, 3) and r["steps"]["edges"].shape[0] == S
    # horizon labels agree with the onset time: positive exactly in (t, t+h], masked from the onset on
    t0 = np.concatenate([[0.0], r["steps"]["times"][:-1]]); Te = r["T_e"]
    for hi, h in enumerate(cfg["HORIZONS"]):
        want = ((t0 < Te) & (Te <= t0 + h + 1e-9)).astype(float); assert (r["y"][:, hi] == want).all() and ((r["mask"][:, hi] == 1) == (t0 < Te)).all()
    assert recs[-1]["mask"].all() and recs[-1]["y"].sum() == 0 and r["pre"].sum() > 0 and recs[-1]["pre"].sum() == 0
    # the risk signal is really there: key-edge weight in the 5 s before onset beats clip start; and style does not separate when style_leak=0
    iw = EDGE_COLS.index("weight"); so = int(round(Te / cfg["STEP_S"]))
    assert r["steps"]["edges"][so - 4:so, 0, 1, iw].mean() > 3 * r["steps"]["edges"][:5, 0, 1, iw].mean()
    from sklearn.metrics import roc_auc_score
    lab = np.array([x["klass"] == "violent" for x in recs]); a0 = roc_auc_score(lab, style_matrix(recs)[:, 3]); assert 0.2 < a0 < 0.8, a0
    a1 = roc_auc_score(lab, -style_matrix(synth_records(20, 20, cfg, seed=1, style_leak=1.0))[:, 3]); assert a1 > 0.95, a1
    assert all(not x["steps"]["avail"]["audio"].any() for x in recs if x["dataset"] == "B") and all(x["steps"]["avail"]["audio"].all() for x in recs if x["dataset"] == "A")
    return a0, a1

_a0, _a1 = _selftest_s6c()
print(f"S6c OK  targets match the onset exactly; synthetic ramp present; brightness AUC {_a0:.2f} with no leak, {_a1:.2f} with full style leak")

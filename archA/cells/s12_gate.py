# %% [markdown]
# ## S12. Gate distillation (stage 5): a tiny edge model that learns where the main model is surprised
#
# **BEFORE RUNNING THIS CELL: NOTHING TO CHANGE (GATE.* IN S1: recall_floor 0.95, pad_s 10, audit_rate 0.05). THE REAL RUN IS IN S16 AFTER STAGES 1-2; STAGES 1 AND 2 THEN RERUN ONCE ON THE NEW GATE-PASSED WINDOWS.**
# *Why:* a 24-hour camera cannot run a billion-parameter encoder all the time. The gate is trained to predict the main model's **surprise** `e_t` (and, for the pair head, the surprise of the two people) from the plain track numbers, like STRD in AssistPDA (a light online student learns from a heavy teacher). It needs no violence labels and is **generic, not violence-shaped** (principle 3).
# The threshold is the highest one at which **at least 95% of the Tier A onsets** have a trigger inside the 10 s before them (you can change the floor); recall and the share of steps passed are reported every time, next to the stand-in gate (everything with >= 2 people) and the Algorithm 1 gate at the same recall.
# Note the design limit: the gate score sees only mean- and max-pooled per-track embeddings, so it cannot compute pairwise relations itself; the pair head can. Pair scores pick the top-4 pairs per step for the pair latents. The 10 s pre-trigger pad and the 5% random audit segments are applied by `gate_segments` (S5); the audit measures what the gate misses and keeps non-gated windows in training so the main model is not blind to them.

# %%
def rank_normalise(x, valid):
    """Map the valid entries of x to (0,1) by rank (robust to the heavy tail of the surprise); invalid entries get 0."""
    out = np.zeros_like(x, dtype=np.float32); v = np.where(valid)[0]
    if len(v) > 1: r = np.argsort(np.argsort(x[v])); out[v] = (r + 0.5) / len(v)
    elif len(v) == 1: out[v] = 0.5
    return out

def gate_batch(tables, states, ids, T, cfg):
    """Pad per-video gate inputs to [B,T,...] chunks (non-overlapping) with targets. Returns dict of tensors."""
    N = cfg["MAX_PEOPLE"]; xs, ms, pgs, ys, vs, pys, pvs = [], [], [], [], [], [], []
    for v in ids:
        tab = tables[v]; st = states[v]; S = len(tab["times"]); x = gate_inputs(tab); mk = tab["pid"] >= 0; pg = all_pair_geo(tab["geo"]); y = rank_normalise(np.log1p(st["e"]), st["valid"] & (st["e"] > 0)); val = st["valid"] & (st["e"] > 0)
        ep = st["eperson"]; py = (ep[:, :, None] + ep[:, None, :]) / 2; pv_ = (ep[:, :, None] > 0) & (ep[:, None, :] > 0)
        for a in range(0, S, T):
            b = min(a + T, S); n = b - a; pad = lambda arr, fill=0: np.concatenate([arr[a:b], np.full((T - n,) + arr.shape[1:], fill, arr.dtype)]) if n < T else arr[a:b]
            xs.append(pad(x)); ms.append(pad(mk, False)); pgs.append(pad(pg)); ys.append(pad(y)); vs.append(pad(val, False)); pys.append(pad(py.astype(np.float32))); pvs.append(pad(pv_, False))
    t = lambda a, dt=torch.float32: torch.as_tensor(np.stack(a), dtype=dt)
    return dict(x=t(xs), mask=t(ms, torch.bool), pg=t(pgs), y=t(ys), v=t(vs, torch.bool), py=t(pys), pv=t(pvs, torch.bool))

def train_gate(tables, states, train_ids, val_ids, cfg, log=print, seed=0):
    """Distil the main model's surprise into the tiny gate. Returns (gate, report dict: val correlation of gate score with surprise, parameters)."""
    g = cfg["GATE"]; torch.manual_seed(seed); T = 32; gate = TinyGate(g["hidden"]); opt = torch.optim.AdamW(gate.parameters(), lr=g["lr"], weight_decay=1e-4)
    tr = gate_batch(tables, states, train_ids, T, cfg); va = gate_batch(tables, states, val_ids, T, cfg) if val_ids else None; n = len(tr["x"]); rng = np.random.RandomState(seed); hist = []
    def losses(b):
        gs, ps = gate(b["x"], b["mask"], b["pg"]); lg = (((torch.sigmoid(gs) - b["y"]) ** 2) * b["v"]).sum() / b["v"].sum().clamp(min=1)
        lp = (((torch.sigmoid(ps) - b["py"].clamp(0, 2) / 2) ** 2) * b["pv"]).sum() / b["pv"].sum().clamp(min=1); return lg + 0.5 * lp, gs
    for ep in range(g["epochs"]):
        gate.train(); perm = rng.permutation(n)
        for i in range(0, n, 16):
            idx = perm[i:i + 16]; b = {k: v[idx] for k, v in tr.items()}; l, _ = losses(b); opt.zero_grad(); l.backward(); opt.step()
        if va is not None and (ep + 1) % max(g["epochs"] // 4, 1) == 0:
            gate.eval()
            with torch.no_grad(): lv, gs = losses(va)
            hist.append((ep + 1, float(lv))); log(f"[gate] epoch {ep + 1} val loss {float(lv):.4f}")
    gate.eval(); rep = dict(params=int(sum(p.numel() for p in gate.parameters())), history=hist)
    if va is not None:
        with torch.no_grad(): _, gs = losses(va)
        m = va["v"]; a = torch.sigmoid(gs)[m].numpy(); b = va["y"][m].numpy(); rep["val_corr"] = float(np.corrcoef(a, b)[0, 1]) if len(a) > 3 else float("nan")
    return gate, rep

@torch.no_grad()
def gate_scores_for(gate, tab):
    """Learned gate score [S] and ordered-pair scores [S,N,N] for one video's step table (causal GRU)."""
    gate.eval(); x = torch.tensor(gate_inputs(tab))[None]; mk = torch.tensor(tab["pid"] >= 0)[None]; pg = torch.tensor(all_pair_geo(tab["geo"]))[None]; g, p = gate(x, mk, pg)
    return torch.sigmoid(g)[0].numpy(), torch.sigmoid(p)[0].numpy()

def gate_report(score_by_video, times_by_video, onset_by_video, tier_by_video, cfg, floor=None):
    """Threshold for the recall floor on the videos with Tier A onsets; recall, share of steps triggered, share passed after pad + audit. Returns dict."""
    floor = floor or cfg["GATE"]["recall_floor"]; ids = list(score_by_video); on = [onset_by_video[v] if tier_by_video.get(v) == "A" else None for v in ids]
    thr, rec, share = choose_gate_threshold([score_by_video[v] for v in ids], [times_by_video[v] for v in ids], on, floor, cfg["GATE"]["trigger_window_s"])
    rng = np.random.RandomState(0); passed = [gate_segments(score_by_video[v], thr, cfg, rng)[0] for v in ids]; ps = float(np.mean(np.concatenate(passed)))
    return dict(threshold=thr, onset_recall=rec, triggered_share=share, passed_share=ps, n_onsets=int(sum(o is not None for o in on)))

def _selftest_s12():
    cfg = apply_smoke(CONFIG); cfg["GATE"].update(epochs=60, hidden=16, lr=5e-3); worlds = make_world(40, seed=31, min_s=18, max_s=26); ids = [v["video_id"] for v in worlds]
    tabs = {v["video_id"]: build_step_table(track_video_fake(v), cfg) for v in worlds}
    # planted teacher: surprise grows with how fast people move and how many there are (what pooled per-track numbers can express; the pair head carries the pairwise part)
    states = {}
    for v in worlds:
        tab = tabs[v["video_id"]]; hf = hand_features(tab, cfg); S = len(tab["times"]); e = 0.02 + 0.6 * hf["mean_speed"] + 0.05 * hf["n_people"] + 0.005 * np.random.RandomState(1).rand(S)
        ep = np.zeros((S, cfg["MAX_PEOPLE"]), np.float32); ep[:, :2] = e[:, None]; states[v["video_id"]] = dict(e=e.astype(np.float32), valid=(hf["n_people"] >= 2), eperson=ep)
    gate, rep = train_gate(tabs, states, ids[:32], ids[32:], cfg, log=lambda *_: None); print("gate (smoke) val correlation with the teacher's surprise: %.2f, parameters %d" % (rep["val_corr"], rep["params"]))
    assert rep["val_corr"] > 0.5, "the distilled gate must follow the teacher's surprise"
    sc, ps = gate_scores_for(gate, tabs[ids[0]]); S = len(tabs[ids[0]]["times"]); assert sc.shape == (S,) and ps.shape == (S, cfg["MAX_PEOPLE"], cfg["MAX_PEOPLE"]) and (0 <= sc).all() and (sc <= 1).all()
    pr = shortlist_pairs(tabs[ids[0]]["pid"], tabs[ids[0]]["geo"], cfg["PAIRS_KEPT"], scores=ps); assert pr.shape == (S, cfg["PAIRS_KEPT"], 2)
    # causal at inference: a prefix of the video gives the same scores
    cut = S // 2; tab2 = {k: (v[:cut] if hasattr(v, "__len__") and not isinstance(v, (str, float)) and np.ndim(v) > 0 and len(v) == S else v) for k, v in tabs[ids[0]].items()}
    sc2, _ = gate_scores_for(gate, tab2); assert np.allclose(sc2, sc[:cut], atol=1e-5), "gate scores must not depend on later steps"
    # recall floor and pass share on videos with onsets (Tier A), and comparison with the stand-in
    scores = {v: gate_scores_for(gate, tabs[v])[0] for v in ids}; times = {v: tabs[v]["times"] for v in ids}; on = {v["video_id"]: v["onset_s"] for v in worlds if v["onset_s"] is not None}; tier = {v: "A" for v in on}
    gr = gate_report({v: scores[v] for v in on}, times, on, tier, cfg); print("gate report:", {k: round(x, 3) for k, x in gr.items()})
    assert gr["onset_recall"] >= cfg["GATE"]["recall_floor"] and gr["n_onsets"] == len(on) and 0 < gr["passed_share"] <= 1.0
    stand = {v: standin_gate_scores(tabs[v]["pid"]) for v in on}; gs = gate_report(stand, times, on, tier, cfg); assert gs["triggered_share"] >= gr["triggered_share"] - 1e-9 or gs["triggered_share"] > 0.9, "the learned gate should not trigger more than the stand-in"
    assert rank_normalise(np.array([5., 1, 3, 9]), np.array([True, True, True, False])).tolist() == [np.float32(5 / 6), np.float32(1 / 6), np.float32(0.5), 0.0]
    print("S12 self-test ok: distillation follows the teacher, pair shortlist, causal scores, recall floor, pass share vs stand-in")

_selftest_s12()

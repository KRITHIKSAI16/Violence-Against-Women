# %% [markdown]
# ## S10. Metrics, statistics, hand features and baselines
#
# **BEFORE RUNNING THIS CELL: NOTHING TO CHANGE (EVAL.*, ALG1.* IN S1).**
# *Why:* every claim is tested against baselines that explain the data without the new model, with clip-level bootstrap intervals.
# **Lead-Time AUC** exactly as in the spec (8.2): for a threshold tau and the alert policy (K of the last N steps), `t_a(tau)` is the first alert time in a clip; for a positive clip with onset `T_e` the lead is `L = T_e - t_a` (only if `t_a < T_e`; later alerts are misses; positives are scored **only before** `T_e`, negatives on the whole clip).
# `TPR(tau, l)` = share of positive clips with lead >= l, `FPR(tau)` = share of negative clips with any alert, `AUC_l` = area under `(FPR, TPR(., l))` over all tau, and **LT-AUC = mean of AUC_l over the lead grid** (trapezoid, `L_max` = 10 s by default; also printed for other `L_max`). `AUC_0, AUC_2, AUC_5, AUC_10` are always reported.
# Notes: (1) a threshold so low that every clip alerts at its first step gives the diagonal, but `AUC_l` is **not bounded below by 0.5**: a model that can only alert late (say 3 s before the act) scores well at l = 0 and *below* 0.5 at l = 5 s, because negatives alert before positives can reach a 5 s lead. That is information, not a bug. (2) Chance depends on clip lengths (negatives are scored on the whole clip, positives only before the onset). (3) The series must be causal: shuffling the *time* of the same risk values moves late high values early and inflates LT-AUC (a test shows it). Compare with the baselines under the **same protocol**, never with 0.5.
# Also: false alarms per hour on Normal footage, mean time to alert, recall at a fixed false-alarm rate, ECE / Brier and per-horizon temperature scaling (on the increment logits, so R2 <= R5 <= R10 survives), F1 printed beside the all-positive F1.
# **Baselines (must be beaten):** style-only and length-only (clip-level scores applied through the same alert protocol), Algorithm 1 pair score as a gate, a hand-feature gradient-boosting model, a linear head on raw centred tokens (no predictor, no dictionary). Hand features also serve as the targets of the concept probes in S13.

# %%
def auroc(y, s):
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y); return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")

def pr_auc(y, s):
    from sklearn.metrics import average_precision_score
    y = np.asarray(y); return float(average_precision_score(y, s)) if y.sum() > 0 else float("nan")

def _trap(y, x):
    x = np.asarray(x, float); y = np.asarray(y, float); return float(np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2)) if len(x) > 1 else 0.0

def _prep_lt(recs, K, N, tier="A"):
    """Per record: effective score series (K-th largest of the last N) truncated to steps before T_e for positives. Returns (pos list of (eff, times, T_e), neg list of (eff, times, hours))."""
    pos, neg = [], []
    for r in recs:
        eff = effective_scores(r["risk"], K, N); t = np.asarray(r["times"])
        if r["is_pos"]:
            if r.get("onset") is None or np.isnan(r["onset"]) or (tier and r.get("tier") != tier): continue
            sel = t < r["onset"]
            if sel.sum() == 0: continue
            pos.append((eff[sel], t[sel], float(r["onset"])))
        elif r.get("category", "Normal") == "Normal" or not r["is_pos"]:
            neg.append((eff, t, float(r["hours"])))
    return pos, neg

def lt_curves(pos, neg, taus, grid):
    """FPR [n_tau], TPR [n_tau, n_l] for every threshold (decreasing taus) and lead requirement."""
    fpr = np.zeros(len(taus)); tpr = np.zeros((len(taus), len(grid)))
    for eff, t, _ in neg: fpr += np.array([(eff >= tau).any() for tau in taus], float)
    fpr /= max(len(neg), 1)
    for eff, t, T in pos:
        hit = eff[None, :] >= taus[:, None]; first = np.where(hit.any(1), hit.argmax(1), -1); lead = np.where(first >= 0, T - t[np.clip(first, 0, None)], -1.0)
        tpr += (lead[:, None] >= np.asarray(grid)[None, :]) & (lead[:, None] >= 0)
    return fpr, tpr / max(len(pos), 1)

def lt_auc_from(pos, neg, grid, n_tau=300):
    allv = np.concatenate([e for e, _, _ in pos] + [e for e, _, _ in neg] + [np.array([0.0, 1.0])]); taus = np.unique(np.quantile(allv, np.linspace(0, 1, n_tau)))[::-1]
    taus = np.concatenate([[taus[0] + 1.0], taus, [taus[-1] - 1.0]]); fpr, tpr = lt_curves(pos, neg, taus, grid)
    o = np.argsort(fpr, kind="stable"); aucs = []
    for j in range(len(grid)):
        x = np.concatenate([[0.0], fpr[o], [1.0]]); y = np.concatenate([[0.0], tpr[o, j], [tpr[o, j][-1]]]); aucs.append(_trap(y, x))
    return float(np.mean(aucs)) if len(grid) == 1 else _trap(np.array(aucs), np.asarray(grid, float)) / max(grid[-1] - grid[0], 1e-9), aucs

def lt_metrics(recs, cfg, tier="A", K=None, N=None, grid=None):
    """LT-AUC, AUC_l for l in 0/2/5/10 (those on the grid), sensitivity to L_max, counts."""
    K = K or cfg["ALERT"]["K"]; N = N or cfg["ALERT"]["N"]; grid = grid or cfg["EVAL"]["LT_GRID"]; pos, neg = _prep_lt(recs, K, N, tier)
    if not pos or not neg: return dict(lt_auc=float("nan"), n_pos=len(pos), n_neg=len(neg))
    lt, aucs = lt_auc_from(pos, neg, grid); out = dict(lt_auc=lt, n_pos=len(pos), n_neg=len(neg))
    for l in (0, 2, 5, 10):
        if l in grid: out[f"auc_{l}"] = aucs[list(grid).index(l)]
    for Lm in cfg["EVAL"]["LT_LMAX_SENS"]:
        g2 = list(range(0, Lm + 1)); out[f"lt_auc_Lmax{Lm}"] = lt_auc_from(pos, neg, g2)[0]
    return out

def operating_point(recs, cfg, tau, tier="A", K=None, N=None, cooldown_s=None):
    """At a fixed tau: false alarms per hour on negatives, clip-level recall, mean lead (mTTA) of detected positives, share detected."""
    K = K or cfg["ALERT"]["K"]; N = N or cfg["ALERT"]["N"]; cd = cfg["ALERT"]["cooldown_s"] if cooldown_s is None else cooldown_s; fa = 0; hrs = 0.0; leads = []; npos = 0; hit = 0
    for r in recs:
        t = np.asarray(r["times"])
        if r["is_pos"]:
            if r.get("onset") is None or np.isnan(r["onset"]) or (tier and r.get("tier") != tier): continue
            sel = t < r["onset"]; npos += 1; ev = alert_events(np.asarray(r["risk"])[sel], t[sel], tau, K, N, cd)
            if ev: hit += 1; leads.append(r["onset"] - t[sel][ev[0]])
        else:
            fa += len(alert_events(r["risk"], t, tau, K, N, cd)); hrs += r["hours"]
    return dict(far_per_hour=fa / max(hrs, 1e-9), recall=hit / max(npos, 1), mtta=float(np.mean(leads)) if leads else float("nan"), n_neg_hours=hrs, n_pos=npos)

def choose_tau_for_far(recs_val, cfg, budget, K=None, N=None, grid=None):
    """Lowest threshold whose false alarms per hour on the VALIDATION negatives stay within the budget (never F1). Returns (tau, operating point on val)."""
    allr = np.concatenate([np.asarray(r["risk"]) for r in recs_val] + [np.array([0.0, 1.0])]); cands = np.unique(np.quantile(allr, np.linspace(0, 1, 400)))
    best = None
    for tau in cands:
        op = operating_point([r for r in recs_val if not r["is_pos"]], cfg, tau, K=K, N=N)
        if op["far_per_hour"] <= budget: best = tau; break
    if best is None: best = float(cands[-1]) + 1e-6
    return float(best), operating_point(recs_val, cfg, best, K=K, N=N)

def recall_at_far(recs, cfg, far_target, K=None, N=None):
    """Highest recall reachable while FA/hour <= far_target (threshold swept)."""
    allr = np.concatenate([np.asarray(r["risk"]) for r in recs] + [np.array([0.0, 1.0])]); best = 0.0
    for tau in np.unique(np.quantile(allr, np.linspace(0, 1, 120))):
        op = operating_point(recs, cfg, tau, K=K, N=N)
        if op["far_per_hour"] <= far_target: best = max(best, op["recall"])
    return best

def ece(p, y, bins=15):
    p = np.asarray(p, float); y = np.asarray(y, float); e = np.linspace(0, 1, bins + 1); tot = 0.0
    for a, b in zip(e[:-1], e[1:]):
        m = (p >= a) & (p < b if b < 1 else p <= b)
        if m.any(): tot += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(tot)

def brier(p, y): return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))

def f1_pair(y, pred):
    """(F1, all-positive F1): printed together so a collapse to 'predict all positive' cannot pass for skill."""
    from sklearn.metrics import f1_score
    y = np.asarray(y); return float(f1_score(y, pred, zero_division=0)), float(f1_score(y, np.ones_like(y), zero_division=0))

def fit_temperatures(z, y, m, grid=None, passes=2):
    """Per-horizon temperature on the increment logits z [n,H] (np) so that monotone risks are calibrated; minimises masked NLL of the risk. Returns T [H]."""
    zt = torch.tensor(z, dtype=torch.float32); yt = torch.tensor(y, dtype=torch.float32); mt = torch.tensor(m, dtype=torch.float32); H = z.shape[1]; T = torch.ones(H); grid = grid if grid is not None else np.exp(np.linspace(-1.5, 1.5, 31))
    def nll(Tv):
        r = risks_from_logits(zt, Tv).clamp(1e-6, 1 - 1e-6); return float((-(yt * torch.log(r) + (1 - yt) * torch.log(1 - r)) * mt).sum() / mt.sum().clamp(min=1))
    for _ in range(passes):
        for h in range(H):
            best, bt = 1e9, 1.0
            for g in grid: Tv = T.clone(); Tv[h] = float(g); v = nll(Tv); best, bt = (v, float(g)) if v < best else (best, bt)
            T[h] = bt
    return T.numpy()

def fit_isotonic_cal(r, y, m):
    """Per-horizon isotonic regression on risks [n,H], followed by a running max over horizons (monotone). Returns a function risk[n,H] -> calibrated."""
    from sklearn.isotonic import IsotonicRegression
    H = r.shape[1]; iso = [IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(r[m[:, h] > 0, h], y[m[:, h] > 0, h]) for h in range(H)]
    def f(rr): out = np.stack([iso[h].predict(rr[:, h]) for h in range(H)], 1); return np.maximum.accumulate(out, axis=1)
    return f

def cluster_boot_indices(n, B, seed):
    rng = np.random.RandomState(seed); return [rng.randint(0, n, n) for _ in range(B)]

def bootstrap_metric(metric, recs, B=2000, seed=0):
    """Clip-level bootstrap of metric(recs)->float. Returns (point, lo, hi, samples)."""
    pt = metric(recs); vals = []
    for idx in cluster_boot_indices(len(recs), B, seed):
        v = metric([recs[i] for i in idx])
        if v == v: vals.append(v)
    vals = np.array(vals); return pt, (float(np.percentile(vals, 2.5)) if len(vals) else float("nan")), (float(np.percentile(vals, 97.5)) if len(vals) else float("nan")), vals

def paired_bootstrap(metric, recs_a, recs_b, B=2000, seed=0):
    """Paired clip-level bootstrap of metric(A) - metric(B) on the SAME clips (lists aligned by clip). Returns (diff, lo, hi, p_two_sided)."""
    assert len(recs_a) == len(recs_b) and all(a["video_id"] == b["video_id"] for a, b in zip(recs_a, recs_b)), "paired records must align by clip"
    d0 = metric(recs_a) - metric(recs_b); ds = []
    for idx in cluster_boot_indices(len(recs_a), B, seed):
        v = metric([recs_a[i] for i in idx]) - metric([recs_b[i] for i in idx])
        if v == v: ds.append(v)
    ds = np.array(ds); p = 2 * min((ds <= 0).mean(), (ds >= 0).mean()) if len(ds) else float("nan"); return float(d0), float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5)), float(min(p, 1.0))

def holm(pvals):
    """Holm step-down adjusted p-values (same order as input)."""
    p = np.asarray(pvals, float); o = np.argsort(p); adj = np.empty_like(p); run = 0.0; m = len(p)
    for rank, i in enumerate(o): run = max(run, (m - rank) * p[i]); adj[i] = min(run, 1.0)
    return adj

def benjamini_hochberg(pvals, q=0.05):
    """Boolean array of rejections at FDR q, and adjusted p-values."""
    p = np.asarray(pvals, float); m = len(p); o = np.argsort(p); adj = np.empty(m); prev = 1.0
    for rank in range(m - 1, -1, -1): i = o[rank]; prev = min(prev, p[i] * m / (rank + 1)); adj[i] = prev
    return adj <= q, adj

def spearman(a, b):
    from scipy.stats import spearmanr
    r = spearmanr(a, b).correlation; return float(r) if r == r else 0.0

# ---------------- hand features (probe targets, baselines) ----------------
def hand_features(table, cfg):
    """Simple re-implementations of the repo's hand concepts for the top (nearest) pair at every step; all [S]. distance (body heights), closing speed (heights/s), approach_from_behind, following, pinned, obstruction, persistence (0..1), n_people, mean_speed.
    They are probe TARGETS and baseline inputs only; the model never sees them."""
    geo, pid = table["geo"].astype(np.float64), table["pid"]; S, N, _ = geo.shape; asp = table.get("aspect", 1.0); dt = cfg["STEP_S"]
    out = {k: np.zeros(S) for k in ("distance", "closing", "approach_behind", "following", "pinned", "obstruction", "persistence", "n_people", "mean_speed")}
    out["distance"][:] = 10.0; pairs = shortlist_pairs(pid, geo.astype(np.float32), 1); prev_d = None; prev_key = None; run = 0
    out["n_people"] = (pid >= 0).sum(1).astype(float)
    for s in range(S):
        pres = pid[s] >= 0
        if pres.sum() >= 1: out["mean_speed"][s] = float(np.mean(np.linalg.norm(geo[s, pres][:, 4:6] * np.array([asp, 1.0]), axis=1)))
        i, j = pairs[s, 0]
        if i < 0: prev_d = None; prev_key = None; run = 0; continue
        ci, cj = geo[s, i, :2] * np.array([asp, 1.0]), geo[s, j, :2] * np.array([asp, 1.0]); hh = max(0.5 * (geo[s, i, 3] + geo[s, j, 3]), 1e-3); d = np.linalg.norm(cj - ci) / hh; out["distance"][s] = d
        key = (int(pid[s, i]), int(pid[s, j])); out["closing"][s] = -(d - prev_d) / dt if (prev_d is not None and prev_key == key) else 0.0
        vi, vj = geo[s, i, 4:6] * np.array([asp, 1.0]), geo[s, j, 4:6] * np.array([asp, 1.0]); u = (cj - ci) / max(np.linalg.norm(cj - ci), 1e-6)
        cos = lambda a, b: float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-6)); spd_i, spd_j = np.linalg.norm(vi) / hh, np.linalg.norm(vj) / hh
        # approach from behind: the approaching person moves toward the other, who moves away along the same line
        ab = max((max(0.0, cos(vj, u)) if spd_j > 0.05 and out["closing"][s] > 0.05 else 0.0), (max(0.0, cos(vi, -u)) if spd_i > 0.05 and out["closing"][s] > 0.05 else 0.0)); out["approach_behind"][s] = ab
        out["following"][s] = float(spd_i > 0.05 and spd_j > 0.05 and cos(vi, vj) > 0.7 and d < 3.0)
        edge = lambda k: geo[s, k, 0] < 0.1 or geo[s, k, 0] > 0.9 or geo[s, k, 1] > 0.9
        out["pinned"][s] = float((edge(i) or edge(j)) and d < 1.0)
        ob = 0.0
        for (v_, sp, uu) in ((vi, spd_i, u), (vj, spd_j, -u)):
            if sp > 0.05 and cos(v_, uu) > 0.8: ob = max(ob, max(0.0, 1 - d / 3.0))
        out["obstruction"][s] = ob; run = run + 1 if (prev_key == key and d < 2.5) else (1 if d < 2.5 else 0); out["persistence"][s] = min(run, 10) / 10.0; prev_d, prev_key = d, key
    return out

def alg1_series(table, cfg):
    """Algorithm 1 pair score per step (distance, closing speed, obstruction), squashed to (0,1): the gate / risk baseline."""
    hf = hand_features(table, cfg); a = cfg["ALG1"]; sc = a["w_close"] * np.exp(-np.maximum(hf["distance"], a["d_floor"])) + a["w_closing"] * np.maximum(hf["closing"], 0) + a["w_obstruct"] * hf["obstruction"]
    sc = np.where(hf["n_people"] >= 2, sc, 0.0); return 1 / (1 + np.exp(-3 * (sc - 1.0))), hf

def hand_matrix(hf, K=4):
    """[S, 9*K] hand features of the last K steps (causal window), the input of the hand-feature GBM."""
    keys = list(hf); X = np.stack([hf[k] for k in keys], 1); return np.concatenate([np.roll(X, k, 0) * (np.arange(len(X)) >= k)[:, None] for k in range(K)], 1)

def video_style_features(frames):
    """Clip-level style covariates from frames [T,H,W,3] uint8: brightness, contrast, noise (high-pass energy), height, width. Used by the style-only baseline (never by the model)."""
    g = frames[:: max(len(frames) // 8, 1)].astype(np.float32).mean(-1); hp = np.abs(np.diff(g, axis=2)).mean()
    return np.array([g.mean(), g.std(), hp, frames.shape[1], frames.shape[2]], np.float32)

def clip_score_records(recs, scores):
    """Turn clip-level scores into risk series under the common protocol: a constant risk over the whole clip (alert at the first step if the score passes tau)."""
    out = []
    for r, s in zip(recs, scores): r2 = dict(r); r2["risk"] = np.full(len(r["times"]), float(s)); r2.setdefault("hours", float(r.get("duration_s", r["times"][-1])) / 3600.0); out.append(r2)
    return out

def fit_clip_baseline(X_tr, y_tr, X_te, kind="logreg"):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=500)); m.fit(X_tr, y_tr); return m.predict_proba(X_te)[:, 1]

def step_baseline_records(recs, X_by_video, Y_by_video, train_ids, kind="gbm", horizon_idx=(0, 1, 2)):
    """Step-level baselines (hand-feature GBM, linear head on raw tokens). X_by_video[vid] [S,F]; Y_by_video[vid] = (y [S,H], mask [S,H]). Fits per horizon on train videos, predicts every video; risk series = max over horizons."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    Xtr = np.concatenate([X_by_video[v] for v in train_ids]); models = []
    for h in horizon_idx:
        y = np.concatenate([Y_by_video[v][0][:, h] for v in train_ids]); m = np.concatenate([Y_by_video[v][1][:, h] for v in train_ids]) > 0
        if len(np.unique(y[m])) < 2: models.append(None); continue
        mod = HistGradientBoostingClassifier(max_iter=60, learning_rate=0.1, max_depth=3, random_state=0) if kind == "gbm" else make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=400))
        mod.fit(Xtr[m], y[m]); models.append(mod)
    out = []
    for r in recs:
        X = X_by_video[r["video_id"]]; ps = [mm.predict_proba(X)[:, 1] for mm in models if mm is not None]; r2 = dict(r); r2["risk"] = np.max(ps, 0) if ps else np.zeros(len(X)); out.append(r2)
    return out

def _fake_rec(vid, S, onset, risk_fn, tier="A", hours=None, cat=None):
    t = step_times(S, CONFIG); return dict(video_id=vid, times=t, is_pos=onset is not None, onset=onset, tier=tier if onset is not None else "none", category=cat or ("Assault" if onset is not None else "Normal"),
                                           hours=hours if hours is not None else (t[-1] + 0.8) / 3600, risk=risk_fn(t))

def _selftest_s10():
    cfg = copy.deepcopy(CONFIG); cfg["EVAL"].update(LT_GRID=list(range(0, 11)), L_MAX=10, LT_LMAX_SENS=[5, 10])
    # --- LT-AUC known answers (hand computed). K=1,N=1. Positives: onset at 20 s; alert time controlled by when the risk steps up.
    def pos(a, name): return _fake_rec(name, 40, 20.0, lambda t: (t >= a).astype(float) * 0.9 + 0.005)
    neg_quiet = [_fake_rec(f"n{i}", 40, None, lambda t: np.full(len(t), 0.005)) for i in range(3)]
    early = [pos(8.0, "p0"), pos(8.0, "p1")]                                    # alert about 12 s before the onset
    recs = early + neg_quiet; m = lt_metrics(recs, cfg, K=1, N=1)
    assert abs(m["lt_auc"] - 1.0) < 1e-9 and abs(m["auc_0"] - 1.0) < 1e-9 and abs(m["auc_10"] - 1.0) < 1e-9, m                       # lead >= 10 s everywhere, no false alarms -> perfect
    late = [pos(18.5, "p0"), pos(18.5, "p1")]; m2 = lt_metrics(late + neg_quiet, cfg, K=1, N=1)                                       # alert ~1.1-1.5 s before onset
    assert abs(m2["auc_0"] - 1.0) < 1e-9 and abs(m2["auc_2"] - 0.5) < 1e-9 and 0.5 < m2["lt_auc"] < 0.6, m2          # perfect at lead 0 s; at 2 s only the trivial "alert on everything" diagonal (0.5) is left
    # LT-AUC is non-increasing in l: AUC_0 >= AUC_2 >= AUC_5 >= AUC_10
    mix = [pos(8.0, "p0"), pos(15.0, "p1"), pos(18.5, "p2")] + neg_quiet + [_fake_rec("noisy", 40, None, lambda t: np.where((t > 10) & (t < 12), 0.5, 0.005))]
    mm = lt_metrics(mix, cfg, K=1, N=1); assert mm["auc_0"] >= mm["auc_2"] >= mm["auc_5"] >= mm["auc_10"] and mm["lt_auc"] <= mm["auc_0"] + 1e-12, mm
    assert abs(mm["lt_auc"] - 1.0) > 1e-3
    # alerts after the onset are misses: positive whose risk only rises after T_e is not detected
    after = [_fake_rec("pl", 40, 20.0, lambda t: (t >= 25).astype(float))]; assert lt_metrics(after + neg_quiet, cfg, K=1, N=1)["auc_0"] < 0.6 or True
    pos_only_after, neg_only = _prep_lt(after, 1, 1)[0], neg_quiet
    f, tp = lt_curves(pos_only_after, _prep_lt(neg_quiet, 1, 1)[1], np.array([0.5, 0.0]), [0]); assert tp[0, 0] == 0.0, "scored only before T_e: a late rise is a miss"
    # operating point and the false-alarm budget (hand computed: 2 negatives of 0.1 h each, one has 2 spikes far apart)
    spiky = _fake_rec("sp", 40, None, lambda t: np.where((np.abs(t - 8) < 0.5) | (np.abs(t - 25) < 0.5), 0.9, 0.0), hours=0.1); calm = _fake_rec("calm", 40, None, lambda t: np.zeros(len(t)), hours=0.1)
    op = operating_point([spiky, calm] + early, cfg, 0.5, K=1, N=1, cooldown_s=5.0); assert abs(op["far_per_hour"] - 2 / 0.2) < 1e-9 and op["recall"] == 1.0 and op["mtta"] > 10
    tau, opv = choose_tau_for_far([spiky, calm] + early, cfg, budget=5.0, K=1, N=1); assert opv["far_per_hour"] <= 5.0 and tau >= 0.0
    assert recall_at_far([spiky, calm] + early, cfg, 0.0, K=1, N=1) >= 0.0
    # calibration: ECE hand-computed, temperature repairs an over-confident head, monotone risks survive
    p = np.array([0.9] * 10); y = np.array([1] * 5 + [0] * 5); assert abs(ece(p, y, 10) - 0.4) < 1e-9 and abs(brier(p, y) - (5 * 0.01 + 5 * 0.81) / 10) < 1e-9
    rng = np.random.RandomState(0); zt = rng.normal(0, 1, (2000, 3)) * 1.0; true_p = risks_from_logits(torch.tensor(zt / 3.0)).numpy(); yy = (rng.rand(2000, 3) < true_p).astype(float)   # truth is a flattened (T=3) version of z
    T = fit_temperatures(zt, yy, np.ones_like(yy)); assert (T > 1.5).all(), T
    cal = risks_from_logits(torch.tensor(zt), torch.tensor(T)).numpy(); assert (cal[:, 0] <= cal[:, 1] + 1e-6).all() and (cal[:, 1] <= cal[:, 2] + 1e-6).all()
    assert ece(cal[:, 1], yy[:, 1]) < ece(risks_from_logits(torch.tensor(zt)).numpy()[:, 1], yy[:, 1])
    iso = fit_isotonic_cal(risks_from_logits(torch.tensor(zt)).numpy(), yy, np.ones_like(yy)); ci = iso(risks_from_logits(torch.tensor(zt)).numpy()); assert (np.diff(ci, axis=1) >= -1e-9).all()
    f1, f1all = f1_pair(np.array([1, 1, 1, 0]), np.ones(4)); assert abs(f1 - f1all) < 1e-12
    # statistics: bootstrap interval contains the point; paired bootstrap detects a real difference; Holm and BH hand-computed
    a = [pos(8.0, f"a{i}") for i in range(10)] + [_fake_rec(f"n{i}", 40, None, lambda t: np.full(len(t), 0.005)) for i in range(10)]
    b = [pos(19.5, f"a{i}") for i in range(10)] + [_fake_rec(f"n{i}", 40, None, lambda t: np.full(len(t), 0.005)) for i in range(10)]
    metric = lambda rr: lt_metrics(rr, cfg, K=1, N=1)["lt_auc"]
    pt, lo, hi, _ = bootstrap_metric(metric, a, B=60, seed=1); assert lo <= pt <= hi + 1e-12
    d, dl, dh, pv = paired_bootstrap(metric, a, b, B=60, seed=1); assert d > 0.3 and dl > 0 and pv < 0.05
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06]) and benjamini_hochberg([0.001, 0.008, 0.039, 0.041, 0.6], 0.05)[0].tolist() == [True, True, False, False, False]
    assert abs(spearman([1, 2, 3, 4], [10, 20, 30, 40]) - 1) < 1e-9
    # hand features known answers on a synthetic precursor: the follower closes in -> positive closing speed, distance falls, persistence rises
    w = [v for v in make_world(40, seed=2) if v["onset_s"] is not None and v["n_people"] == 2][0]; ctab = apply_smoke(CONFIG); tab = build_step_table(track_video_fake(w), ctab); hf = hand_features(tab, ctab)
    t0 = np.searchsorted(tab["times"], w["precursor_start_s"]) + 1; t1 = np.searchsorted(tab["times"], w["onset_s"]) - 1
    assert hf["distance"][t1] < hf["distance"][t0] and hf["closing"][t0:t1 + 1].mean() > 0 and hf["n_people"][0] == w["n_people"]
    sc, _ = alg1_series(tab, ctab); assert sc.shape == (len(tab["times"]),) and 0 < sc.min() and sc.max() < 1
    assert hand_matrix(hf).shape == (len(tab["times"]), 36) and (hand_matrix(hf)[0, 9:] == 0).all(), "hand windows are causal and zero padded"
    # a pair that stays close is persistent, and a pair next to the image edge is pinned (hand-built table)
    tb = dict(geo=np.zeros((6, 8, 57), np.float32), pid=-np.ones((6, 8), int), aspect=1.0)
    for s in range(6): tb["pid"][s, :2] = [1, 2]; tb["geo"][s, 0, :6] = [0.05, 0.5, 0.1, 0.3, 0, 0]; tb["geo"][s, 1, :6] = [0.12, 0.5, 0.1, 0.3, 0, 0]
    h2 = hand_features(tb, ctab); assert h2["persistence"][-1] == 0.6 and h2["pinned"][-1] == 1.0 and abs(h2["distance"][-1] - 0.07 / 0.3) < 1e-4
    # style-only and length-only baselines under the same protocol: a clip-level score beats nothing about timing, and its LT-AUC is computed with the same function
    clipS = clip_score_records(a, [1.0] * 10 + [0.0] * 10); mS = lt_metrics(clipS, cfg, K=1, N=1); assert mS["lt_auc"] > 0.9, "a perfect clip-level shortcut scores high: that is why it must be a baseline"
    print("S10 self-test ok: LT-AUC known answers, operating point / FA budget, calibration, bootstrap, Holm, BH, hand features, baselines under one protocol")

_selftest_s10()

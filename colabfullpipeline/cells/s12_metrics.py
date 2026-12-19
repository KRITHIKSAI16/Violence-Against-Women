# %% [markdown]
# ## S12. Evaluation metrics (module M13), including Lead-Time AUC
#
# **BEFORE RUNNING THIS CELL: NOTHING TO CHANGE.**
# *Why:* plain AUC and F1 hide what matters for prevention: **how early** a correct alert comes and **how many false alarms** an operator must tolerate (the repo already showed
# F1 0.77 = "predict everything violent"). This section implements exactly the definitions of the spec:
# * **Alert policy** (6.5): alert when the K-th largest of the last N scores `a_t = max_h R_{t+h}` reaches tau (temporal coherence), with cooldown.
# * **Lead-Time AUC**: for lead requirement l >= 0, `TPR(tau,l)` = share of positive clips whose first alert comes at least l seconds before the onset T_e; `FPR(tau)` = share of
#   negative clips with any alert; `AUC_l` = area under (FPR, TPR); **`LT-AUC = (1/L_max) * integral over l in [0, L_max] of AUC_l`** on `LT_GRID` by the trapezoid rule.
#   Positives are scored only before T_e (an alert at or after the onset is a miss); negatives over their whole clip. Also reported: AUC_0, AUC_2, AUC_5, AUC_10, and L_max in {5, 10, 15}.
# * **Chance level is not exactly 0.5**: a positive is observed only until its onset, a negative for its whole length, so with random scores a longer negative alerts more often (AUC < 0.5 when negatives are longer). Compare a model with the random-score and style/length baselines under the same protocol, never with 0.5.
# * mTTA, recall at a false-alarm budget (alarms per hour of negative footage), balanced accuracy, PR-AUC, the all-positive F1, ECE / Brier, gate recall, latency, bootstrap CIs.

# %%
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression


def effective_scores(P, K, N):
    """(S,H) probabilities -> (S,) alert score e_t = K-th largest of the last min(N, t+1) values of a_t = max_h P_t,h; -inf until K values exist (K of N rule)."""
    a = np.max(P, axis=1) if P.ndim == 2 else np.asarray(P); S = len(a); e = np.full(S, -np.inf)
    for t in range(S):
        w = a[max(0, t - N + 1):t + 1]
        if len(w) >= K:
            e[t] = np.sort(w)[-K]
    return e


def alert_events(e, times, tau, cooldown_s, release=0.8):
    """Times of alert events: an alert fires when e >= tau, then is suppressed for cooldown_s and until the score has dropped below release*tau (hysteresis)."""
    out, last, armed = [], -1e18, True
    for t, v in zip(times, e):
        if not armed and v < release * tau:
            armed = True
        if armed and v >= tau and t - last >= cooldown_s:
            out.append(float(t)); last = t; armed = False
    return out


def _pos_neg(recs, tier="A"):
    pos = [r for r in recs if r["status"] == STATUS_ONSET and r["T_e"] is not None and (tier is None or r["tier"] == tier)]
    neg = [r for r in recs if r["status"] == STATUS_NEG]; return pos, neg


def _prep(P, recs, cfg, tier="A"):
    """Cummax of the effective score per clip (positives cut at the onset), which gives the first alert time for every tau by binary search."""
    K, N = cfg["ALERT"]["K"], cfg["ALERT"]["N"]; pos, neg = _pos_neg(recs, tier); pc, nc = [], []
    for r in pos:
        t = r["steps"]["times"]; e = effective_scores(P[r["clip_id"]], K, N); n = int((t < r["T_e"] - 1e-9).sum()); pc.append((np.maximum.accumulate(e[:n]) if n else np.array([-np.inf]), t[:max(n, 1)], r["T_e"]))
    for r in neg:
        e = effective_scores(P[r["clip_id"]], K, N); nc.append(np.max(e) if len(e) else -np.inf)
    return pc, np.array(nc)


def lt_curves(pc, nmax, taus, grid):
    """TPR(tau, l) for every l in grid and FPR(tau). pc: [(cummax e (positives only before onset), times, T_e)], nmax: max score per negative clip."""
    leads = np.full((len(pc), len(taus)), -np.inf)
    for i, (cm, t, Te) in enumerate(pc):
        idx = np.searchsorted(cm, taus, side="left"); ok = idx < len(cm); leads[i, ok] = Te - t[np.minimum(idx[ok], len(t) - 1)]
    fpr = (nmax[None, :] >= taus[:, None]).mean(1) if len(nmax) else np.zeros(len(taus)); tpr = np.stack([(leads >= l - 1e-9).mean(0) for l in grid]) if len(pc) else np.zeros((len(grid), len(taus)))
    return fpr, tpr, leads


def auc_from_curve(fpr, tpr):
    o = np.lexsort((tpr, fpr)); f, t = np.r_[0.0, fpr[o], 1.0], np.r_[0.0, tpr[o], tpr[o][-1] if len(o) else 0.0]
    return float(np.trapezoid(t, f)) if hasattr(np, "trapezoid") else float(np.trapz(t, f))


def _trap(y, x):
    return float(np.trapezoid(y, x)) if hasattr(np, "trapezoid") else float(np.trapz(y, x))


def lt_auc_from(pc, nmax, grid, n_tau=300):
    allv = np.concatenate([cm[np.isfinite(cm)] for cm, _, _ in pc] + [nmax[np.isfinite(nmax)]]) if (pc or len(nmax)) else np.array([0.0])
    taus = np.unique(np.r_[-np.inf, np.quantile(allv, np.linspace(0, 1, n_tau)) if allv.size else [0.0], allv.max() + 1e-6 if allv.size else 1.0])
    fpr, tpr, leads = lt_curves(pc, nmax, taus, grid); aucs = np.array([auc_from_curve(fpr, tpr[i]) for i in range(len(grid))])
    return aucs, taus, fpr, tpr


def lt_metrics(P, recs, cfg, tier="A", with_steps=True):
    """Lead-Time AUC and friends. P: {clip_id: (S,H) probabilities}."""
    grid = np.array(sorted(set(cfg["EVAL"]["LT_GRID"]) | {15}), float); pc, nmax = _prep(P, recs, cfg, tier)
    if not pc or not len(nmax):
        return dict(lt_auc=float("nan"), auc_l={}, auc0=float("nan"), n_pos=len(pc), n_neg=len(nmax), auc_h=[float("nan")] * len(cfg["HORIZONS"]), prauc_h=[float("nan")] * len(cfg["HORIZONS"]))
    aucs, taus, fpr, tpr = lt_auc_from(pc, nmax, grid); auc_l = dict(zip(grid.tolist(), aucs.tolist()))
    def lt(Lmax):
        g = grid[grid <= Lmax]; a = np.array([auc_l[x] for x in g]); return _trap(a, g) / max(g[-1] - g[0], 1e-9)
    out = dict(lt_auc=lt(cfg["EVAL"]["L_MAX"]), lt_auc_Lmax={5: lt(5), 10: lt(10), 15: lt(15)}, auc_l={k: auc_l[k] for k in (0.0, 2.0, 5.0, 10.0) if k in auc_l}, auc0=auc_l[0.0], n_pos=len(pc), n_neg=len(nmax))
    if with_steps:
        out["auc_h"], out["prauc_h"] = [], []
        for hi in range(len(cfg["HORIZONS"])):
            y = np.concatenate([r["y"][r["mask"][:, hi] > 0, hi] for r in recs if r["tier"] in ("A", None) or tier is None]); s = np.concatenate([P[r["clip_id"]][r["mask"][:, hi] > 0, hi] for r in recs if r["tier"] in ("A", None) or tier is None])
            out["auc_h"].append(float(roc_auc_score(y, s)) if len(set(y)) > 1 else float("nan")); out["prauc_h"].append(float(average_precision_score(y, s)) if len(set(y)) > 1 else float("nan"))
    return out


def operating_point(P, recs, cfg, tau, tier="A"):
    """Recall (alert before onset), mTTA, false alarms per hour of negative footage, clip-level balanced accuracy and F1 (with the all-positive F1) at one threshold."""
    A = cfg["ALERT"]; pos, neg = _pos_neg(recs, tier); leads, hit = [], []
    for r in pos:
        t = r["steps"]["times"]; e = effective_scores(P[r["clip_id"]], A["K"], A["N"]); ev = [x for x in alert_events(e, t, tau, A["cooldown_s"]) if x < r["T_e"] - 1e-9]
        hit.append(bool(ev)); leads.append(r["T_e"] - ev[0] if ev else 0.0)
    n_alarm, hours, neg_alert = 0, 0.0, []
    for r in neg:
        t = r["steps"]["times"]; e = effective_scores(P[r["clip_id"]], A["K"], A["N"]); ev = alert_events(e, t, tau, A["cooldown_s"]); n_alarm += len(ev); hours += float(t[-1]) / 3600.0; neg_alert.append(bool(ev))
    tp, fn = int(sum(hit)), int(len(hit) - sum(hit)); fp, tn = int(sum(neg_alert)), int(len(neg_alert) - sum(neg_alert))
    rec_, spec = tp / max(tp + fn, 1), tn / max(tn + fp, 1); prec = tp / max(tp + fp, 1); f1 = 2 * prec * rec_ / max(prec + rec_, 1e-9); prev = len(pos) / max(len(pos) + len(neg), 1)
    det = [l for l, h in zip(leads, hit) if h]
    return dict(tau=float(tau), recall=rec_, specificity=spec, balanced_acc=(rec_ + spec) / 2, youden=rec_ + spec - 1, f1=f1, all_positive_f1=2 * prev / (1 + prev), mTTA_detected=float(np.mean(det)) if det else 0.0,
                mTTA_all=float(np.mean(leads)) if leads else 0.0, fa_per_hour=n_alarm / max(hours, 1e-9), n_alarms=n_alarm, neg_hours=hours, n_pos=len(pos), n_neg=len(neg))


def choose_tau(P_val, val_recs, cfg, budget=None, tier="A"):
    """Smallest threshold whose false-alarm rate on VALIDATION negatives is within the budget (never the F1-maximising one)."""
    budget = cfg["ALERT"]["FA_PER_HOUR_BUDGET"] if budget is None else budget; pc, nmax = _prep(P_val, val_recs, cfg, tier)
    A = cfg["ALERT"]; vals = np.unique(np.concatenate([effective_scores(P_val[r["clip_id"]], A["K"], A["N"]) for r in val_recs if r["status"] == STATUS_NEG] + [np.array([0.0])])); vals = vals[np.isfinite(vals)]
    cand = np.unique(np.r_[np.quantile(vals, np.linspace(0, 1, 120)), vals.max() + 1e-6]) if len(vals) else np.array([0.5])
    for tau in cand:
        if operating_point(P_val, val_recs, cfg, tau, tier)["fa_per_hour"] <= budget:
            return float(tau)
    return float(cand[-1])


# ---------- calibration ----------
def ece(p, y, bins=15):
    """Expected calibration error with equal-width bins, and the reliability table (bin confidence, accuracy, count)."""
    p, y = np.asarray(p, float), np.asarray(y, float); edges = np.linspace(0, 1, bins + 1); tot, rows = 0.0, []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & ((p < hi) if hi < 1 else (p <= hi))
        if m.any():
            tot += m.mean() * abs(p[m].mean() - y[m].mean()); rows.append((float(p[m].mean()), float(y[m].mean()), int(m.sum())))
    return float(tot), rows


def fit_temperature(logit, y):
    """1-D maximum-likelihood temperature T > 0 for sigmoid(logit / T) on validation data only (Guo et al. 2017)."""
    logit, y = np.asarray(logit, float), np.asarray(y, float)
    nll = lambda lt: float(np.mean(np.logaddexp(0, -(2 * y - 1) * logit / np.exp(lt))))
    return float(np.exp(minimize_scalar(nll, bounds=(-3, 3), method="bounded").x))


def fit_platt(logit, y):
    """Slope and bias (a, b) of sigmoid(a * logit + b) by maximum likelihood on validation data: temperature scaling plus a prior-shift correction. Needed because the task
    loss balances positives and negatives, which pushes every horizon head toward ~0.5 on quiet steps; a pure temperature cannot move that base rate."""
    logit, y = np.asarray(logit, float), np.asarray(y, float)
    from scipy.optimize import minimize
    nll = lambda w: float(np.mean(np.logaddexp(0, -(2 * y - 1) * (w[0] * logit + w[1]))) + 1e-4 * (w[0] - 1) ** 2)
    r = minimize(nll, x0=[1.0, 0.0], method="L-BFGS-B", bounds=[(0.05, 5.0), (-8.0, 8.0)]); return float(r.x[0]), float(r.x[1])


def calibrate(Lg_val, recs_val, Lg_test, cfg):
    """Per-horizon calibrator fitted on validation logits, applied to test logits -> probabilities {clip_id: (S,H)}. Monotone across horizons is restored with a running max
    (separate temperatures per horizon could otherwise break R2 <= R5 <= R10)."""
    kind = cfg["EVAL"]["CALIBRATION"]; H = len(cfg["HORIZONS"]); fits = []
    for hi in range(H):
        y = np.concatenate([r["y"][r["mask"][:, hi] > 0, hi] for r in recs_val]); lg = np.concatenate([Lg_val[r["clip_id"]][r["mask"][:, hi] > 0, hi] for r in recs_val])
        if kind == "temperature":
            T = fit_temperature(lg, y) if len(set(y)) > 1 else 1.0; fits.append(lambda x, T=T: 1 / (1 + np.exp(-x / T)))
        elif kind == "platt":
            a, b = fit_platt(lg, y) if len(set(y)) > 1 else (1.0, 0.0); fits.append(lambda x, a=a, b=b: 1 / (1 + np.exp(-(a * x + b))))
        elif kind == "isotonic" and len(set(y)) > 1:
            ir = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(1 / (1 + np.exp(-lg)), y); fits.append(lambda x, ir=ir: ir.predict(1 / (1 + np.exp(-x))))
        else:
            fits.append(lambda x: 1 / (1 + np.exp(-x)))
    out = {}
    for cid, L in Lg_test.items():
        p = np.stack([fits[hi](L[:, hi]) for hi in range(H)], 1); out[cid] = np.maximum.accumulate(p, axis=1)
    return out


def calibration_report(P, recs, cfg):
    rep = []
    for hi, h in enumerate(cfg["HORIZONS"]):
        y = np.concatenate([r["y"][r["mask"][:, hi] > 0, hi] for r in recs]); p = np.concatenate([P[r["clip_id"]][r["mask"][:, hi] > 0, hi] for r in recs]); e, rows = ece(p, y)
        rep.append(dict(horizon_s=h, ece=e, brier=float(np.mean((p - y) ** 2)), base_rate=float(y.mean()), n=int(len(y))))
    return rep


# ---------- gate recall, latency ----------
def gate_recall(recs, gate_by_step, window_s=10.0):
    """Share of onsets with a gate trigger inside [T_e - window_s, T_e): an onset the gate never triggers on is unrecoverable (the cost of PO4). gate_by_step {clip_id: bool (S,)}."""
    pos, _ = _pos_neg(recs, None); hit = 0
    for r in pos:
        t = r["steps"]["times"]; g = gate_by_step[r["clip_id"]]; hit += bool((g & (t >= r["T_e"] - window_s) & (t < r["T_e"])).any())
    return hit / max(len(pos), 1)


@torch.no_grad()
def measure_latency(model, batch, reps=5):
    """ms per step of one causal forward pass (batch of B clips) and peak GPU memory in MB (0 on CPU)."""
    model.eval(); b = to_device(batch, DEVICE); model.to(DEVICE); model(b)
    if DEVICE == "cuda":
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for _ in range(reps):
        model(b)
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    ms = (time.time() - t0) / reps * 1000 / (b["valid"].shape[0] * b["valid"].shape[1]); return dict(ms_per_step=ms, peak_mb=(torch.cuda.max_memory_allocated() / 1e6 if DEVICE == "cuda" else 0.0))


# ---------- statistics ----------
def cluster_boot_indices(recs, B, seed):
    """Resample clips by near-duplicate group (so copies of one video cannot make a result look more certain)."""
    g = collections.defaultdict(list)
    for i, r in enumerate(recs):
        g[r["dup_group"]].append(i)
    keys = list(g); rng = np.random.RandomState(seed)
    return [np.concatenate([g[keys[j]] for j in rng.randint(0, len(keys), len(keys))]) for _ in range(B)]


def bootstrap_metric(metric, P, recs, B=None, seed=0):
    """metric(P, recs) -> float. Returns (point, lo, hi) with a 95% cluster-bootstrap interval."""
    B = B or CONFIG["EVAL"]["BOOTSTRAP"]; pt = metric(P, recs); vals = []
    for ii in cluster_boot_indices(recs, B, seed):
        v = metric(P, [recs[i] for i in ii])
        if np.isfinite(v):
            vals.append(v)
    return (pt, *np.percentile(vals, [2.5, 97.5])) if vals else (pt, float("nan"), float("nan"))


def paired_bootstrap(metric, P_a, P_b, recs, B=None, seed=0):
    """Difference metric(A) - metric(B) on the SAME resamples: (mean diff, lo, hi, two-sided p)."""
    B = B or CONFIG["EVAL"]["BOOTSTRAP"]; d = []
    for ii in cluster_boot_indices(recs, B, seed):
        sub = [recs[i] for i in ii]; x = metric(P_a, sub) - metric(P_b, sub)
        if np.isfinite(x):
            d.append(x)
    d = np.array(d); p = 2 * min((d <= 0).mean(), (d >= 0).mean()) if len(d) else float("nan"); return float(d.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), float(min(p, 1.0))


def holm(pvals):
    """Holm-Bonferroni adjusted p-values for a family of comparisons (the ablation family)."""
    p = np.asarray(pvals, float); o = np.argsort(p); adj = np.empty(len(p)); run = 0.0
    for rank, i in enumerate(o):
        run = max(run, (len(p) - rank) * p[i]); adj[i] = min(run, 1.0)
    return adj.tolist()


def spearman(a, b):
    from scipy.stats import spearmanr
    return float(spearmanr(a, b).correlation)


def lt_metric(cfg):
    return lambda P, recs: lt_metrics(P, recs, cfg, with_steps=False)["lt_auc"]


# ---------- tests with known answers ----------
def _fake_rec(cid, S, T_e, tier="A"):
    t = ((np.arange(S) + 1) * 0.5).astype(np.float32); return dict(clip_id=cid, steps=dict(times=t), status=STATUS_ONSET if T_e is not None else STATUS_NEG, T_e=T_e, tier=tier, dup_group=cid, weight=1.0,
                                                                  y=np.zeros((S, 3), np.float32), mask=np.ones((S, 3), np.float32))


def _selftest_s12():
    cfg = copy.deepcopy(CONFIG); cfg["ALERT"].update(K=1, N=1, cooldown_s=5); cfg["EVAL"].update(LT_GRID=list(range(11)), L_MAX=10); S = 60                       # 30 s clips, onset at 20 s
    pos = [_fake_rec(f"p{i}", S, 20.0) for i in range(6)]; neg = [_fake_rec(f"n{i}", S, None) for i in range(6)]; recs = pos + neg
    def scores(first_alert_s):
        P = {}
        for r in pos:
            p = np.zeros((S, 3)); p[r["steps"]["times"] >= first_alert_s - 1e-9] = 0.9; P[r["clip_id"]] = p
        for r in neg:
            P[r["clip_id"]] = np.zeros((S, 3))
        return P
    early = lt_metrics(scores(0.5), recs, cfg, with_steps=False); assert abs(early["lt_auc"] - 1.0) < 1e-9 and early["auc0"] == 1.0, early                   # perfect and early: lead 19.5 s >= 10 s
    late = lt_metrics(scores(17.0), recs, cfg, with_steps=False)                                                                                           # first alert at 17 s: lead exactly 3 s
    assert late["auc0"] == 1.0 and abs(late["auc_l"][2.0] - 1.0) < 1e-9 and abs(late["auc_l"][5.0] - 0.5) < 1e-9 and abs(late["lt_auc"] - 0.675) < 1e-9, late
    # hand computation: AUC_l = 1 for l <= 3; for l >= 4 only the always-alert threshold (tau = -inf) reaches that lead, a point on the diagonal, so AUC_l = 0.5.
    # trapezoid: l 0..3 -> 3.0, l 3..4 -> 0.75, l 4..10 -> 3.0; total 6.75 / 10 = 0.675.  (0.5 is the floor of LT-AUC: the diagonal is "alert on everything")
    after = lt_metrics(scores(21.0), recs, cfg, with_steps=False); assert abs(after["auc0"] - 0.5) < 0.02 and abs(after["lt_auc"] - 0.5) < 0.02, "an alert after the onset is a miss: chance level"
    assert early["lt_auc"] > late["lt_auc"] > after["lt_auc"]
    # same plain AUC, different lead: AUC_0 cannot tell early from late, LT-AUC can (RQ2)
    assert early["auc0"] == late["auc0"] and early["lt_auc"] - late["lt_auc"] > 0.3
    # chance: random scores give AUC_0 near 0.5 and LT-AUC below it
    rng = np.random.RandomState(0); big_pos = [_fake_rec(f"P{i}", S, 20.0) for i in range(60)]; big_neg = [_fake_rec(f"N{i}", S, None) for i in range(60)]; Pr = {r["clip_id"]: rng.rand(S, 3) for r in big_pos + big_neg}
    ch = lt_metrics(Pr, big_pos + big_neg, cfg, with_steps=False); assert 0.25 < ch["auc0"] < 0.6 and 0.25 < ch["lt_auc"] < 0.6, ch      # NOT 0.5: positives are scored for 20 s, negatives for 30 s, so a negative has more chances to cross a threshold (exposure bias of the protocol)
    # negatives that alert constantly: FPR = 1, so no discrimination
    Pn = scores(0.5); Pn.update({r["clip_id"]: np.full((S, 3), 0.9) for r in neg}); assert lt_metrics(Pn, recs, cfg, with_steps=False)["auc0"] <= 0.55
    # K of N and cooldown / hysteresis
    e1 = effective_scores(np.array([[0, 0, 0.9], [0, 0, 0], [0, 0, 0], [0, 0, 0.9], [0, 0, 0.9], [0, 0, 0]]), 2, 3); assert (e1[:3] < 0.5).all() and e1[4] >= 0.9, e1          # a lone spike must not alert, two of three do
    t = np.arange(40) * 0.5; e = np.where((t > 2) & (t < 4), 0.9, 0.0); assert len(alert_events(e, t, 0.5, 5.0)) == 1
    e = np.zeros(40); e[[5, 6, 7, 8, 30]] = 0.9; assert len(alert_events(e, t, 0.5, 5.0)) == 2 and len(alert_events(e, t, 0.5, 100.0)) == 1
    # operating point: recall, mTTA, FA/h, all-positive F1
    op = operating_point(scores(10.0), recs, cfg, 0.5); assert op["recall"] == 1.0 and abs(op["mTTA_detected"] - 10.0) < 1e-9 and op["fa_per_hour"] == 0 and abs(op["all_positive_f1"] - 2 * 0.5 / 1.5) < 1e-9 and op["balanced_acc"] == 1.0
    Pf = scores(10.0); Pf["n0"] = np.full((S, 3), 0.9); opf = operating_point(Pf, recs, cfg, 0.5); assert opf["n_alarms"] == 1 and abs(opf["fa_per_hour"] - 1 / (6 * 30 / 3600)) < 1e-6
    tau = choose_tau(Pf, recs, cfg, budget=100.0); assert operating_point(Pf, recs, cfg, tau)["fa_per_hour"] <= 100.0 and choose_tau(Pf, recs, cfg, budget=0.0) > 0.9
    # calibration: ECE small for a calibrated sample, large when overconfident; temperature scaling repairs it using validation only
    rng = np.random.RandomState(1); p_true = rng.rand(20000); y = (rng.rand(20000) < p_true).astype(float); assert ece(p_true, y)[0] < 0.02
    lg = np.log(p_true / (1 - p_true)) * 3.0; p_over = 1 / (1 + np.exp(-lg)); e_over = ece(p_over, y)[0]; T = fit_temperature(lg, y); assert e_over > 0.1 and abs(T - 3.0) < 0.4 and ece(1 / (1 + np.exp(-lg / T)), y)[0] < 0.03, (e_over, T)
    rv = [dict(clip_id="v", y=(y[:300].reshape(100, 3)).astype(np.float32), mask=np.ones((100, 3), np.float32))]; Lv = {"v": lg[:300].reshape(100, 3)}; c3 = copy.deepcopy(cfg); c3["EVAL"]["CALIBRATION"] = "temperature"
    cal = calibrate(Lv, rv, {"t": np.sort(np.random.RandomState(2).randn(50, 3) * 3, axis=1)}, c3)["t"]; assert (cal[:, 0] <= cal[:, 1] + 1e-12).all() and (cal[:, 1] <= cal[:, 2] + 1e-12).all() and ((cal >= 0) & (cal <= 1)).all()
    # Platt repairs a base-rate shift that temperature cannot: logits centred on 0 (balanced training) but a true base rate of 10%
    rng = np.random.RandomState(5); lgb = rng.randn(40000) * 2; yb = (rng.rand(40000) < 1 / (1 + np.exp(-(lgb - 2.2)))).astype(float); a_, b_ = fit_platt(lgb, yb)
    assert abs(a_ - 1.0) < 0.15 and abs(b_ + 2.2) < 0.3 and ece(1 / (1 + np.exp(-(a_ * lgb + b_))), yb)[0] < 0.02 < ece(1 / (1 + np.exp(-lgb / fit_temperature(lgb, yb))), yb)[0], (a_, b_)
    c4 = copy.deepcopy(cfg); c4["EVAL"]["CALIBRATION"] = "isotonic"; assert calibrate(Lv, rv, {"t": np.zeros((5, 3))}, c4)["t"].shape == (5, 3)
    # gate recall
    g = {r["clip_id"]: (r["steps"]["times"] > 15) for r in pos}; assert gate_recall(recs, g) == 1.0 and gate_recall(recs, {r["clip_id"]: r["steps"]["times"] > 25 for r in pos}) == 0.0
    # bootstrap and Holm
    m = lt_metric(cfg); pt, lo, hi = bootstrap_metric(m, scores(0.5), recs, B=40); assert pt == 1.0 and lo <= pt <= hi
    d, dlo, dhi, p = paired_bootstrap(m, scores(0.5), scores(17.0), recs, B=60); assert d > 0.25 and dlo > 0 and p < 0.05
    ps = holm([0.01, 0.04, 0.03, 0.5]); assert ps[0] == 0.04 and all(a >= b for a, b in zip(ps, [0.01, 0.04, 0.03, 0.5])) and max(ps) <= 1.0
    assert abs(spearman([1, 2, 3, 4], [2, 1, 4, 3]) - 0.6) < 1e-9
    return early["lt_auc"], late["lt_auc"], after["lt_auc"], ch["auc0"], ch["lt_auc"], e_over, T

_r = _selftest_s12()
print(f"S12 OK  LT-AUC: perfect early {_r[0]:.2f}, 3 s lead {_r[1]:.3f} (hand-computed 0.675), after the onset {_r[2]:.2f}; random scores AUC_0 {_r[3]:.2f} / LT-AUC {_r[4]:.2f} (chance is below 0.5 when negatives are longer than the pre-onset part of positives); ECE of an overconfident model {_r[5]:.2f} repaired by T={_r[6]:.1f}")

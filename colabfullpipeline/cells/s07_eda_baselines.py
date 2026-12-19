# %% [markdown]
# ## S7. EDA and shortcut probes (module M5)
#
# **BEFORE RUNNING THIS CELL: NOTHING TO CHANGE.**
# *Why:* the repo's central finding is that filming style (resolution, fps, camera motion, brightness) separates Normal from violent clips with AUC 0.99 while
# behaviour features sit at chance on static-camera clips. Before any model is trusted, this section measures how much of the label is explained by
# **style alone**, by **length alone**, and by a **shuffled label** (must be ~0.5). It also reports missingness per block and dataset.
# Every probe is a repeated, stratified, group-wise cross-validation (near-duplicate clips share a fold).

# %%
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, average_precision_score


def make_model(kind="logreg", seed=0):
    if kind == "gbm":
        return HistGradientBoostingClassifier(max_depth=3, max_iter=80, learning_rate=0.08, random_state=seed)
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=500, class_weight="balanced"))


def grouped_cv_scores(X, y, groups, kind="logreg", n_splits=5, repeats=3, seed=0, w=None):
    """Out-of-fold scores averaged over `repeats` shuffles; a clip is never scored by a model that saw its group. Returns (n,) float."""
    X, y = np.asarray(X, float), np.asarray(y, int); oof = np.zeros(len(y)); cnt = np.zeros(len(y))
    for r in range(repeats):
        for tr, te in StratifiedGroupKFold(n_splits=min(n_splits, max(2, int(min(np.bincount(y))))), shuffle=True, random_state=seed + r).split(X, y, groups):
            if len(set(y[tr])) < 2:
                continue
            m = make_model(kind, seed + r); m.fit(X[tr], y[tr]) if w is None else m.fit(X[tr], y[tr], **({"logisticregression__sample_weight": w[tr]} if kind == "logreg" else {"sample_weight": w[tr]}))
            oof[te] += m.predict_proba(X[te])[:, 1]; cnt[te] += 1
    return oof / np.maximum(cnt, 1)


def bootstrap_auc(y, s, B=500, seed=0, groups=None):
    """AUC with a 95% bootstrap interval over clips (clusters when groups are given)."""
    y, s = np.asarray(y), np.asarray(s); rng = np.random.RandomState(seed); auc0 = roc_auc_score(y, s) if len(set(y)) > 1 else float("nan"); vals = []
    idx_by = {} if groups is None else collections.defaultdict(list)
    if groups is not None:
        for i, g in enumerate(groups):
            idx_by[g].append(i)
        keys = list(idx_by)
    for _ in range(B):
        ii = rng.randint(0, len(y), len(y)) if groups is None else np.concatenate([idx_by[keys[j]] for j in rng.randint(0, len(keys), len(keys))])
        if len(set(y[ii])) > 1:
            vals.append(roc_auc_score(y[ii], s[ii]))
    lo, hi = (np.percentile(vals, [2.5, 97.5]) if vals else (float("nan"),) * 2)
    return float(auc0), float(lo), float(hi)


def clip_behavior_features(rec):
    """Clip-level behaviour summary from the step tensors (whole clip: this is the 'is violence in this video' view, not a forecast)."""
    e = rec["steps"]["edges"][:, 0, 1, :]; f = lambda nm: e[:, EDGE_COLS.index(nm)]
    return np.array([f("weight").max(), f("weight").mean(), f("closing").max(), f("d3").min(), f("behind_ij").max(), f("follow_ij").mean(), f("contact").max(), f("reach_ij").max(),
                     rec["steps"]["adj"].max(), rec["steps"]["blocks"]["persistence_escalation"][:, 0].max()])


def missingness_table(recs):
    rows = []
    for ds in sorted({r["dataset"] for r in recs}):
        sub = [r for r in recs if r["dataset"] == ds]
        rows.append(dict(dataset=ds, n=len(sub), **{nm: round(float(np.mean([r["steps"]["avail"][nm].mean() for r in sub])), 2) for nm in BLOCK_DIMS}))
    return rows


def same_resolution_subset(recs, bin_h=60, min_each=3):
    """Clip indices whose height bin contains at least `min_each` clips of EACH class: a style-matched comparison (the repo's same-resolution check)."""
    bins = collections.defaultdict(lambda: [[], []])
    for i, r in enumerate(recs):
        bins[int(round(np.exp(r["style"]["log_h"]) / bin_h))][int(r["klass"] == "violent")].append(i)
    return sorted(i for b in bins.values() if len(b[0]) >= min_each and len(b[1]) >= min_each for i in b[0] + b[1])


def shortcut_probes(recs, seed=0, repeats=3, B=300):
    """AUC (violent vs normal, clip level, grouped CV) for: style only, length only, behaviour only, style + behaviour, shuffled labels; plus behaviour on static-camera
    and same-resolution subsets. Always report next to any model (the verdict claims behaviour only if the model beats style and length on the matched subset)."""
    idx = [i for i, r in enumerate(recs) if r["klass"] in ("violent", "normal")]; R = [recs[i] for i in idx]
    y = np.array([r["klass"] == "violent" for r in R], int); g = np.array([r["dup_group"] for r in R]); Xs = style_matrix(R); Xl = np.array([[r["n_steps"]] for r in R], float)
    Xb = np.array([clip_behavior_features(r) for r in R]); out = {}
    def probe(name, X, yy=y, gg=g, sel=None):
        sel = np.arange(len(yy)) if sel is None else np.asarray(sel, int)
        if len(sel) == 0 or len(set(yy[sel])) < 2 or min(np.bincount(yy[sel])) < 3:
            out[name] = dict(auc=None, lo=None, hi=None, n=int(len(sel))); return
        s = grouped_cv_scores(X[sel], yy[sel], gg[sel], "logreg", repeats=repeats, seed=seed); a, lo, hi = bootstrap_auc(yy[sel], s, B, seed, gg[sel])
        out[name] = dict(auc=round(a, 3), lo=round(lo, 3), hi=round(hi, 3), n=int(len(sel)))
    probe("style_only", Xs); probe("length_only", Xl); probe("behavior_only", Xb); probe("style+behavior", np.c_[Xs, Xb])
    ysh = np.random.RandomState(seed + 99).permutation(y); probe("shuffled_labels(behavior)", Xb, yy=ysh)
    static = [i for i, r in enumerate(R) if r["style"]["cam_moving"] < 0.5]; probe("behavior_only|static_camera", Xb, sel=static)
    same = [idx.index(i) for i in same_resolution_subset(recs)]; probe("behavior_only|same_resolution", Xb, sel=same); probe("style_only|same_resolution", Xs, sel=same)
    out["all_positive_f1"] = round(2 * y.mean() / (1 + y.mean()), 3); out["share_violent"] = round(float(y.mean()), 3)
    return out


def _selftest_s7():
    cfg = CONFIG
    # (a) behaviour carries the signal, style does not: the probes must say so
    r0 = synth_records(50, 50, cfg, seed=3, style_leak=0.0); p0 = shortcut_probes(r0, repeats=2, B=100)
    assert p0["style_only"]["auc"] < 0.7 and p0["behavior_only"]["auc"] > 0.85, p0
    assert abs(p0["shuffled_labels(behavior)"]["auc"] - 0.5) < 0.2, p0["shuffled_labels(behavior)"]
    # (b) style carries everything: style_only ~ 1 and the probe reports it
    r1 = synth_records(50, 50, cfg, seed=3, style_leak=1.0, signal=0.0); p1 = shortcut_probes(r1, repeats=2, B=100)
    assert p1["style_only"]["auc"] > 0.95 and p1["behavior_only"]["auc"] < 0.75, p1
    # (c) length shortcut is visible to the length probe
    r2 = synth_records(50, 50, cfg, seed=3, style_leak=0.0, signal=0.0, len_leak=3.0, S_range=(30, 36)); assert shortcut_probes(r2, repeats=2, B=100)["length_only"]["auc"] > 0.9
    mt = missingness_table(r0); assert {m["dataset"] for m in mt} == {"A", "B"} and [m for m in mt if m["dataset"] == "B"][0]["audio"] == 0.0 and [m for m in mt if m["dataset"] == "A"][0]["audio"] == 1.0
    assert abs(p0["all_positive_f1"] - 2 * 0.5 / 1.5) < 0.01
    lo, hi = bootstrap_auc(np.array([0, 0, 1, 1] * 10), np.array([0.1, 0.2, 0.8, 0.9] * 10))[1:]; assert hi >= lo and hi <= 1.0
    return p0, p1

_p0, _p1 = _selftest_s7()
print("S7 OK  shortcut probes on the synthetic worlds (leak off -> behaviour wins, leak on -> style wins):")
for nm in ("style_only", "length_only", "behavior_only", "shuffled_labels(behavior)"):
    print(f"   {nm:28s} no leak {_p0[nm]['auc']:.2f} [{_p0[nm]['lo']:.2f},{_p0[nm]['hi']:.2f}]   full style leak {_p1[nm]['auc']:.2f}")
print("   all-positive F1 (what 'predict everything violent' scores):", _p0["all_positive_f1"])


# %% [markdown]
# ## S8. Baselines (modules M6, M7)
#
# **BEFORE RUNNING THIS CELL: NOTHING TO CHANGE (OPTIONAL: EVAL.N_BLOCK_BASELINES IN S1 CAPS HOW MANY PER-BLOCK BASELINES RUN; None = ALL).**
# *Why:* a model is only interesting if it beats the cheap alternatives that exploit shortcuts or the raw Algorithm 1 score. Every baseline emits the same thing as
# the final model: per clip, a risk score per step and horizon (S, H), so S12 can score them all with the same alert policy and Lead-Time AUC.
# `style_only` and `length_only` give each clip ONE score for every step: if they look good under Lead-Time AUC, the metric is rewarding the shortcut.

# %%
def step_feature_matrix(rec, cfg, blocks=None, graph=True):
    """(S, D) features of the strongest pair (slots 0,1) and the enabled blocks at each step, plus trailing means over 3 s and 10 s (causal)."""
    st = rec["steps"]; S = len(st["times"]); blocks = blocks if blocks is not None else [b for b, v in cfg["BLOCKS"].items() if v and b in BLOCK_DIMS]
    base = ([st["edges"][:, 0, 1, :], st["nodes"][:, :2, :].reshape(S, -1)[:, :len(NODE_COLS)], st["adj"][:, 0, 1:2]] if graph else []) + [st["blocks"][b] * st["avail"][b][:, None] for b in blocks]
    X = np.concatenate(base, axis=1); cs = np.cumsum(np.vstack([np.zeros((1, X.shape[1])), X]), 0)
    def trail(w):
        w = max(1, int(round(w / cfg["STEP_S"]))); lo = np.maximum(np.arange(S) + 1 - w, 0); return (cs[np.arange(S) + 1] - cs[lo]) / (np.arange(S) + 1 - lo)[:, None]
    return np.concatenate([X, trail(3.0), trail(10.0)], axis=1).astype(np.float32)


def fit_clip_baseline(train, kind):
    """style_only / length_only: logistic regression on clip-level descriptors; a clip's score is constant over its steps."""
    y = np.array([r["klass"] == "violent" for r in train], int); X = style_matrix(train) if kind == "style_only" else np.array([[r["n_steps"]] for r in train], float)
    m = make_model("logreg"); m.fit(X, y); return lambda r: float(m.predict_proba((style_matrix([r]) if kind == "style_only" else np.array([[r["n_steps"]]], float)))[0, 1])


def baseline_alg1(rec, cfg):
    """Algorithm 1 as a detector: the strongest pair's edge weight at each step, the same score for every horizon (squashed to 0..1)."""
    w = rec["steps"]["edges"][:, 0, 1, EDGE_COLS.index("weight")]; return np.repeat(w[:, None], len(cfg["HORIZONS"]), 1)


def baseline_rule_gate(rec, cfg, p=None):
    """M9-style rule gate re-implemented on step features (NOT the original frame-level gate): FOLLOW (follow flag held 3 steps), HOVER (very close, one still),
    CORNER (blocking flag while close), APPROACH then ESCALATION (closing then a speed burst). Output is 1 on steps where a state is active, else 0."""
    p = p or dict(approach_closing=0.15, close=0.25, follow_steps=3); e = rec["steps"]["edges"][:, 0, 1, :]; col = lambda n: e[:, EDGE_COLS.index(n)]; S = len(e)
    fol = np.convolve(col("follow_ij") > 0.5, np.ones(p["follow_steps"]), "full")[:S] >= p["follow_steps"]
    hover = (col("d3") < p["close"]) & (col("speed_i") < 0.05); corner = (col("block") > 0.5) & (col("d3") < 0.3)
    app = col("closing") > p["approach_closing"]; esc = np.zeros(S, bool)
    for s in range(S):
        if app[max(0, s - 6):s].any() and col("closing")[s] > 2 * p["approach_closing"] and col("d3")[s] < 0.3:
            esc[s] = True
    flag = (fol | hover | corner | esc).astype(float); return np.repeat(flag[:, None], len(cfg["HORIZONS"]), 1)


def zero_shot_margin(video_emb, pos_text_emb, neg_text_emb, temp=0.07):
    """Zero-shot violence margin per step: softmax over (positive prompts, negative prompts) cosine similarities, returns P(positive). Embeddings are L2-normalised
    here; text embeddings come from the same encoder as the video embeddings (X-CLIP text tower), which the notebook computes once."""
    n = lambda a: a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-9); v = n(np.asarray(video_emb, float)); P, Nn = n(np.asarray(pos_text_emb, float)), n(np.asarray(neg_text_emb, float))
    sp, sn = (v @ P.T).max(1) / temp, (v @ Nn.T).max(1) / temp; m = np.maximum(sp, sn); return np.exp(sp - m) / (np.exp(sp - m) + np.exp(sn - m))


def baseline_zero_shot(rec, cfg, pos_t, neg_t):
    st = rec["steps"]
    if st["video"] is None or not st["video_avail"].any():
        return np.full((len(st["times"]), len(cfg["HORIZONS"])), np.nan)
    return np.repeat(zero_shot_margin(st["video"], pos_t, neg_t)[:, None], len(cfg["HORIZONS"]), 1) * st["video_avail"][:, None]


def oof_step_models(recs, cfg, kind="gbm", per_block=None, n_splits=4, seed=0, max_rows=40000):
    """Window-style baselines trained to predict the horizon labels from step features, out of fold by clip group. per_block=None -> all enabled blocks (window_gbm);
    per_block='camera' etc. -> a logistic regression on that block alone (per_block_logreg). Returns {clip_id: (S,H)}."""
    H = len(cfg["HORIZONS"]); blocks = None if per_block is None else [per_block]; Xs = [step_feature_matrix(r, cfg, blocks, graph=per_block is None) for r in recs]; out = {r["clip_id"]: np.zeros((len(r["steps"]["times"]), H)) for r in recs}
    cl = np.array([r["klass"] == "violent" for r in recs], int); groups = np.array([r["dup_group"] for r in recs]); rng = np.random.RandomState(seed)
    for tr, te in StratifiedGroupKFold(n_splits=min(n_splits, max(2, int(min(np.bincount(cl))))), shuffle=True, random_state=seed).split(np.zeros(len(recs)), cl, groups):
        for hi in range(H):
            X = np.concatenate([Xs[i][recs[i]["mask"][:, hi] > 0] for i in tr]); y = np.concatenate([recs[i]["y"][recs[i]["mask"][:, hi] > 0, hi] for i in tr]); w = np.concatenate([np.full(int((recs[i]["mask"][:, hi] > 0).sum()), recs[i]["weight"]) for i in tr])
            if len(set(y)) < 2:
                continue
            if len(y) > max_rows:
                sel = rng.choice(len(y), max_rows, replace=False); X, y, w = X[sel], y[sel], w[sel]
            m = make_model("gbm" if kind == "gbm" else "logreg", seed)
            m.fit(X, y, **({"sample_weight": w} if kind == "gbm" else {"logisticregression__sample_weight": w}))
            for i in te:
                out[recs[i]["clip_id"]][:, hi] = m.predict_proba(Xs[i])[:, 1]
    return out


def pooled_auc(scores, recs, hi):
    """Step-level ROC-AUC for horizon index hi over all supervised steps, plus a clip-cluster bootstrap CI."""
    y, s, g = [], [], []
    for r in recs:
        m = r["mask"][:, hi] > 0; y.append(r["y"][m, hi]); s.append(scores[r["clip_id"]][m, hi]); g += [r["dup_group"]] * int(m.sum())
    y, s = np.concatenate(y), np.concatenate(s); return bootstrap_auc(y, s, 100, 0, np.array(g)) if len(set(y)) > 1 else (float("nan"),) * 3


def run_baselines(recs, cfg, pos_t=None, neg_t=None, seed=0):
    """All baselines on one record list, out of fold. Returns {name: {clip_id: (S,H)}}."""
    out = {}; groups = np.array([r["dup_group"] for r in recs]); cl = np.array([r["klass"] == "violent" for r in recs], int)
    for kind in ("style_only", "length_only"):
        sc = {}
        for tr, te in StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=seed).split(np.zeros(len(recs)), cl, groups):
            f = fit_clip_baseline([recs[i] for i in tr], kind)
            for i in te:
                sc[recs[i]["clip_id"]] = np.full((len(recs[i]["steps"]["times"]), len(cfg["HORIZONS"])), f(recs[i]))
        out[kind] = sc
    out["alg1_score"] = {r["clip_id"]: baseline_alg1(r, cfg) for r in recs}; out["m9_rule_gate"] = {r["clip_id"]: baseline_rule_gate(r, cfg) for r in recs}
    out["window_gbm"] = oof_step_models(recs, cfg, "gbm", None, seed=seed)
    for b in [b for b, v in cfg["BLOCKS"].items() if v and b in CONTEXT_BLOCKS + OBJECT_BLOCKS + ["audio"]][:cfg["EVAL"].get("N_BLOCK_BASELINES")]:
        out[f"per_block_logreg:{b}"] = oof_step_models(recs, cfg, "logreg", b, seed=seed)
    if pos_t is not None:
        out["zero_shot_vlm_margin"] = {r["clip_id"]: baseline_zero_shot(r, cfg, pos_t, neg_t) for r in recs}
    return out


def _selftest_s8():
    cfg = copy.deepcopy(CONFIG); cfg["BLOCKS"].update(audio=True)
    recs = synth_records(40, 40, cfg, seed=5, style_leak=0.0); hi = 1                       # horizon index 1 = 5 s
    bl = run_baselines(recs, cfg, pos_t=np.eye(8)[:2], neg_t=np.eye(8)[4:6])
    res = {k: pooled_auc(v, recs, hi)[0] for k, v in bl.items() if k not in ("style_only", "length_only")}
    assert res["window_gbm"] > 0.85 and res["alg1_score"] > 0.75, res
    assert res["m9_rule_gate"] > 0.5, res["m9_rule_gate"]
    assert res["zero_shot_vlm_margin"] > 0.7, res["zero_shot_vlm_margin"]                    # video dims 0-1 carry the ramp in the synthetic world
    st = pooled_auc(bl["style_only"], recs, hi)[0]; assert 0.2 < st < 0.8, "no style leak -> style baseline near chance"
    # with a full style leak the clip-level shortcut baseline looks strong at the step level: exactly why S12 reports it next to every model
    recs2 = synth_records(40, 40, cfg, seed=5, style_leak=1.0, signal=0.0); bl2 = run_baselines(recs2, cfg)
    st2 = pooled_auc(bl2["style_only"], recs2, hi)[0]; wg2 = pooled_auc(bl2["window_gbm"], recs2, hi)[0]; assert st2 > 0.75, st2
    assert res["per_block_logreg:persistence_escalation"] > 0.7 and res["per_block_logreg:camera"] < 0.65, res          # a block alone: camera carries no signal when style does not leak
    # zero-shot margin math
    v = np.array([[1.0, 0, 0], [0, 1.0, 0]]); m = zero_shot_margin(v, np.array([[1.0, 0, 0]]), np.array([[0, 1.0, 0]])); assert m[0] > 0.99 and m[1] < 0.01
    return res, st, st2, wg2

_res, _st, _st2, _wg2 = _selftest_s8()
print("S8 OK  step-level AUC at 5 s on the synthetic world (signal present, no leak):", {k: round(v, 2) for k, v in _res.items()})
print(f"   style_only: {_st:.2f} with no leak, {_st2:.2f} with a full style leak (window_gbm there: {_wg2:.2f}) -> shortcut baselines must be printed beside every model")

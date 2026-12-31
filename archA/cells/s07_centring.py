# %% [markdown]
# ## S7. Within-clip centring and the style probe
#
# **BEFORE RUNNING THIS CELL: NOTHING TO CHANGE (CENTRING.baseline_s, prior_weight IN S1 ARE THE SETTINGS TO TUNE).**
# *Why:* the repo found that style alone separates Normal from violent clips with AUC 0.988. Raw latents would encode camera, lighting and resolution first. Every token is therefore **centred on its own past**: from each token we subtract the running mean of the same token type over the previous `baseline_s` seconds of the same segment
# (only steps strictly before the current one, only steps that were actually extracted). For the first steps, where the clip has no past, a **prior** carries the baseline: the mean token over the TRAIN videos of the same dataset and resolution bucket (a fitted parameter, never computed on val or test).
# The rule is **causal and identical in training and deployment**. ExtrAnom clips are short (median about 9 s on the local sample), so for most of them the prior carries a large share of the baseline; `prior_weight` and `baseline_s` are tunable and the audit (S3) prints how many clips are shorter than the baseline.
# The **style probe** is the check: a classifier that tries to read the source dataset or the resolution bucket from clip-level means of the centred tokens should score near chance. If it does not, fix centring before going on (build order step 2).

# %%
def causal_running_mean(x, valid, win, prior=None, prior_w=0.0):
    """Baseline for every step: (sum of valid x over the previous `win` steps + prior_w * prior) / (count + prior_w). x [S,...,D], valid [S,...] bool (strictly previous steps only).
    Persons: x [S,N,D], valid [S,N]; the baseline is shared by all persons of the step (token type level)."""
    S = x.shape[0]; D = x.shape[-1]; v = valid.astype(np.float64); xs = (x.astype(np.float64) * v[..., None]).reshape(S, -1, D).sum(1); cn = v.reshape(S, -1).sum(1)
    cs = np.concatenate([np.zeros((1, D)), np.cumsum(xs, 0)]); cc = np.concatenate([[0.0], np.cumsum(cn)]); idx = np.arange(S); lo = np.maximum(idx - win, 0)
    sm = cs[idx] - cs[lo]; ct = cc[idx] - cc[lo]                                    # steps lo .. idx-1
    pr = np.zeros(D) if prior is None else np.asarray(prior, np.float64)
    return ((sm + prior_w * pr) / np.maximum(ct + prior_w, 1e-9)[:, None]).astype(np.float32), ct

def centre_shard(shard, cfg, priors=None):
    """Return a copy of the shard with `cglob`, `cbg`, `cper` (float32), zero on steps that were not extracted. priors: dict(glob, bg, per) of [D] vectors or None."""
    win = max(int(round(cfg["CENTRING"]["baseline_s"] / cfg["STEP_S"])), 1); pw = cfg["CENTRING"]["prior_weight"] if (priors is not None and cfg["CENTRING"]["use_prior"]) else 0.0
    pr = priors or {}; passed = shard["passed"]; out = dict(shard)
    for key, ckey in (("glob", "cglob"), ("bg", "cbg")):
        x = shard[key].astype(np.float32); base, _ = causal_running_mean(x, passed, win, pr.get(key), pw); out[ckey] = np.where(passed[:, None], x - base, 0.0).astype(np.float32)
    x = shard["per"].astype(np.float32); present = (shard["pid"] >= 0) & passed[:, None]; base, _ = causal_running_mean(x, present, win, pr.get("per"), pw)
    out["cper"] = np.where(present[..., None], x - base[:, None, :], 0.0).astype(np.float32)
    return out

def fit_priors(shards, keys):
    """Mean raw token per (dataset, resolution bucket) over the given (TRAIN) shards. keys[i] = (dataset, bucket). Returns {key: dict(glob, bg, per)}."""
    acc = collections.defaultdict(lambda: dict(glob=[], bg=[], per=[]))
    for sh, k in zip(shards, keys):
        p = sh["passed"]
        if p.any():
            acc[k]["glob"].append(sh["glob"][p].astype(np.float32)); acc[k]["bg"].append(sh["bg"][p].astype(np.float32))
            pm = (sh["pid"] >= 0) & p[:, None]
            if pm.any(): acc[k]["per"].append(sh["per"][pm].astype(np.float32))
    return {k: {t: np.concatenate(v).mean(0) for t, v in d.items() if v} for k, d in acc.items()}

def clip_style_features(cshard):
    """Clip-level features for the style probe: mean and std over extracted steps of the centred global and background tokens."""
    p = cshard["passed"]
    if not p.any(): return None
    a = np.concatenate([cshard["cglob"][p], cshard["cbg"][p]], 1); return np.concatenate([a.mean(0), a.std(0)])

def style_probe(X, y, groups, seed=0, folds=4):
    """Balanced accuracy of a logistic regression that reads `y` (source dataset or resolution bucket) from clip features X, grouped CV by video group.
    Returns (balanced_accuracy, chance, n_classes). Near chance on centred tokens means style is not readable."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    X = np.asarray(X); y = np.asarray(y); classes = np.unique(y)
    if len(classes) < 2: return float("nan"), 1.0, len(classes)
    pred = np.empty_like(y)
    for tr_i, te_i in GroupKFold(min(folds, len(np.unique(groups)))).split(X, y, groups):
        if len(np.unique(y[tr_i])) < 2: pred[te_i] = y[tr_i][0]; continue
        m = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=500)); m.fit(X[tr_i], y[tr_i]); pred[te_i] = m.predict(X[te_i])
    return float(balanced_accuracy_score(y, pred)), 1.0 / len(classes), len(classes)

def _selftest_s7():
    # known answer 1: a constant offset added to a clip is removed by centring after the first steps
    cfg = apply_smoke(CONFIG); rng = np.random.RandomState(0); S, D = 30, 5
    x = rng.normal(0, 1, (S, D)).astype(np.float32); sh = dict(glob=x + 7.0, bg=x * 0 + 7.0, per=np.zeros((S, 2, D)), pid=-np.ones((S, 2), int), passed=np.ones(S, bool))
    c = centre_shard(sh, cfg); assert abs(c["cglob"][10:].mean()) < 1.0 and abs(c["cbg"][3:]).max() < 1e-4, "a constant offset must cancel"
    # exact baseline values: step t uses steps [t-win, t-1] only
    win = int(round(cfg["CENTRING"]["baseline_s"] / cfg["STEP_S"])); b, ct = causal_running_mean(x, np.ones(S, bool), win)
    assert np.allclose(b[0], 0) and ct[0] == 0 and np.allclose(b[1], x[0], atol=1e-5) and np.allclose(b[5], x[:5].mean(0), atol=1e-5) and np.allclose(b[20], x[max(20 - win, 0):20].mean(0), atol=1e-5)
    # prior takes over where there is no past
    b2, _ = causal_running_mean(x, np.ones(S, bool), win, prior=np.full(D, 3.0), prior_w=4.0); assert np.allclose(b2[0], 3.0) and np.allclose(b2[1], (x[0] + 12.0) / 5, atol=1e-5)
    # gaps: steps that were not extracted never enter the baseline
    pv = np.ones(S, bool); pv[10:15] = False; b3, ct3 = causal_running_mean(x, pv, win)
    lo = max(15 - win, 0); exp = [j for j in range(lo, 15) if pv[j]]; assert ct3[15] == len(exp) and np.allclose(b3[15], x[exp].mean(0), atol=1e-5)
    # causality: changing the future never changes centred values of the past
    sh2 = dict(sh); sh2["glob"] = sh["glob"].copy(); sh2["glob"][20:] += 50.0; c2 = centre_shard(sh2, cfg); assert np.array_equal(c["cglob"][:20], c2["cglob"][:20])
    # known answer 2: style readable from raw tokens, not from centred tokens (planted brightness / noise shortcut between datasets)
    vids = make_world(24, seed=11); enc = make_encoder(cfg); shards, keys, ds, grp = [], [], [], []
    for i, v in enumerate(vids):
        tr = track_video_fake(v); tab = build_step_table(tr, cfg); sh = extract_token_shard(v["frames"], tab, tr, cfg, enc); shards.append(sh); keys.append((v["dataset"], 0)); ds.append(v["dataset"]); grp.append(i)
    pri = fit_priors(shards, keys)
    raw = np.array([np.concatenate([s["glob"].astype(np.float32).mean(0), s["bg"].astype(np.float32).mean(0)]) for s in shards])
    cen = np.array([clip_style_features(centre_shard(s, cfg, pri[k])) for s, k in zip(shards, keys)])
    acc_raw, chance, _ = style_probe(raw, ds, grp); acc_cen, _, _ = style_probe(cen, ds, grp)
    print(f"style probe (dataset): raw tokens {acc_raw:.2f} | centred tokens {acc_cen:.2f} | chance {chance:.2f}")
    assert acc_raw > 0.9, "the planted style shortcut must be readable from raw tokens"
    assert acc_cen < acc_raw - 0.15 and acc_cen < 0.8, "centring must reduce style readability"
    print("S7 self-test ok: causal running mean (exact), prior, gaps, causality, style probe")

_selftest_s7()

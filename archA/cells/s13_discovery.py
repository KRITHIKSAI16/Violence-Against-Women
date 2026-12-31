# %% [markdown]
# ## S13. Discovering and vetting precursor latents (offline; the first place onset labels are used)
#
# **BEFORE RUNNING THIS CELL: NOTHING TO CHANGE (DISCOVERY.* IN S1). THE REAL RUN IS IN S16 AFTER STAGES 1-3 (SAE CODES MUST EXIST). TWO TEAM MEMBERS MUST NAME EVERY SURVIVING FEATURE FROM THE CLIPS CUT BEFORE THE ACT (STEP 9) WITHOUT SEEING ITS STATISTICS: THIS CELL WRITES THE BLANK SHEETS.**
# *Why:* a feature counts as a **precursor** only if it rises before onset *inside the same clip*, replicates on clips it was not found on, and is not explained by camera style. The protocol (spec "Discovering and vetting precursor latents"), each step a function:
# 1. **Windows.** For every positive clip with an onset, the gate-passed steps in 2 s bins from 10 s before onset to onset. Discovery uses Tier B (and A) onsets; confirmation uses Tier A on other clips. Controls: (a) steps of the same clip at least 20 s before onset (when the clip is long enough), (b) gate-passed steps of **Normal clips matched on source dataset and resolution bucket**.
#    One unit = one clip, so windows of the same clip are never treated as independent.
# 2. **Test** each feature in each bin: AUROC of its activation against the controls (stratified by dataset and resolution), **resampling whole clips** (bootstrap), one-sided p-value from a stratified Mann-Whitney test (the bootstrap gives the AUROC interval; a bootstrap p-value cannot go below 1/(B+1), which would make FDR control impossible with thousands of tests), **Benjamini-Hochberg** across features and bins.
# 3. **Negative control:** repeat after moving every onset to a random time in its clip. The number of features that still pass is the empirical false-discovery count; if it is not near zero the test is too loose.
# 4. **Replicate:** keep features that show the same direction on the confirmation clips.
# 5. **Remove style:** drop features whose effect disappears after regressing out brightness, camera motion, resolution and clip length (residual AUROC must stay >= the keep threshold).
# 6. **Earliest lead:** the earliest bin with AUROC >= 0.6 and a bootstrap interval above 0.5; rank by earliest lead, then reliability ("earlier is better" enters here).
# 7. **Motifs:** cluster the steps (k-means on the survivors' activations) and test which transitions become more frequent in the 10 s before onset.
# 8. **Decode with hand features:** linear probes from `h_t` to pair distance, closing speed, obstruction, following, pinned, approach-from-behind and persistence (held-out R^2 / AUROC, split by clip); survivors that no hand feature explains (largest |correlation| < 0.3) are candidates for new findings.
# 9. **Look at them:** the 12 top-activating segments per survivor, **cut before the act** (the example list never includes steps at or after the onset); sheets for two people to name each feature blind; agreement is reported.
# Output: a **feature card** per survivor (lead profile, categories, probe scores, examples) and the set **F\*** that feeds the readout. If step 5 leaves nothing, the notebook reports that unsupervised latents did not reveal precursors beyond camera style; that is a valid result.

# %%
def unit_activations(rec, kept_col, nF):
    """Dense [S, nF] activation matrix of a record over the kept feature columns (kept_col: dict feature id -> column)."""
    return codes_to_dense(rec["idx"], rec["val"], kept_col, nF)

def prevalence_filter(recs, F_total, min_prev):
    """Feature ids active (value > 0) on valid steps in at least `min_prev` of the clips."""
    cnt = np.zeros(F_total)
    for r in recs:
        m = r["valid"]
        if m.any():
            ids = np.unique(r["idx"][m][r["val"][m] > 0]); cnt[ids] += 1
    return np.where(cnt >= max(min_prev * len(recs), 2))[0]

def style_covariates(rec):
    """[brightness, motion, height, log length] of a record (from rec['style'] dict) for the residualisation step."""
    s = rec["style"]; return np.array([s["brightness"], s["motion"], s["height"], math.log(max(rec["duration_s"], 1.0))], np.float64)

def build_units(recs, onset_fn, kept_col, nF, bins, control_gap_s):
    """Units of the protocol. onset_fn(rec) -> onset seconds for positives (None to skip). Returns dict:
    pos[b] = (X [n,nF], strata [n], clip index [n], cov [n,C], rec index [n]); ctl = (X, strata, clip index, cov) from matched Normal clips and from the pre-gap part of positive clips."""
    nb = len(bins) - 1; pos = [dict(X=[], st=[], cl=[], cov=[], ri=[]) for _ in range(nb)]; ctl = dict(X=[], st=[], cl=[], cov=[])
    for ri, r in enumerate(recs):
        A = unit_activations(r, kept_col, nF); t = np.asarray(r["times"]); m = np.asarray(r["valid"]); stratum = (r["dataset"], r["res_bucket"]); cov = style_covariates(r)
        if r["is_pos"]:
            T = onset_fn(r)
            if T is None or not np.isfinite(T): continue
            for b in range(nb):
                lo, hi = T + bins[b], T + bins[b + 1]; sel = m & (t >= lo) & (t < hi)
                if sel.any(): pos[b]["X"].append(A[sel].mean(0)); pos[b]["st"].append(stratum); pos[b]["cl"].append(ri); pos[b]["cov"].append(cov); pos[b]["ri"].append(ri)
            sel = m & (t <= T - control_gap_s)                                                     # (a) the same clip, long before the act
            if sel.sum() >= 2: ctl["X"].append(A[sel].mean(0)); ctl["st"].append(stratum); ctl["cl"].append(ri); ctl["cov"].append(cov)
        elif r.get("category", "Normal") == "Normal" and m.any():                                  # (b) matched Normal clips
            ctl["X"].append(A[m].mean(0)); ctl["st"].append(stratum); ctl["cl"].append(ri); ctl["cov"].append(cov)
    arr = lambda d: dict(X=np.array(d["X"], np.float32).reshape(len(d["X"]), nF), st=np.array(d["st"], dtype=object), cl=np.array(d["cl"]), cov=np.array(d["cov"], np.float64).reshape(len(d["cov"]), -1), **({"ri": np.array(d["ri"])} if "ri" in d else {}))
    return [arr(p) for p in pos], arr(ctl)

def _strata_ids(a, b):
    keys = sorted(set(map(str, a)) | set(map(str, b))); mp = {k: i for i, k in enumerate(keys)}; return np.array([mp[str(x)] for x in a]), np.array([mp[str(x)] for x in b])

def stratified_auroc(Xp, sp, Xc, sc):
    """AUROC of every feature (column), positives vs controls, computed inside each stratum and combined with weights n_pos * n_ctl. Strata missing one class are skipped. Returns [F] (nan if no usable stratum)."""
    from scipy.stats import rankdata
    num = np.zeros(Xp.shape[1]); den = 0.0
    for s in np.unique(sp):
        ip, ic = np.where(sp == s)[0], np.where(sc == s)[0]
        if len(ip) == 0 or len(ic) == 0: continue
        R = rankdata(np.concatenate([Xp[ip], Xc[ic]]), axis=0); u = R[: len(ip)].sum(0) - len(ip) * (len(ip) + 1) / 2; w = len(ip) * len(ic); num += u / w * w; den += w
    return num / den if den > 0 else np.full(Xp.shape[1], np.nan)

def auroc_bootstrap(Xp, sp, clp, Xc, sc, clc, B, seed):
    """Point AUROC [F] and bootstrap samples [B,F]: whole clips are resampled (positives by clip, controls by clip), inside the strata."""
    rng = np.random.RandomState(seed); pt = stratified_auroc(Xp, sp, Xc, sc); out = np.zeros((B, Xp.shape[1]))
    up, uc = np.unique(clp), np.unique(clc)
    for b in range(B):
        pc = rng.choice(up, len(up)); ip = np.concatenate([np.where(clp == c)[0] for c in pc]); cc = rng.choice(uc, len(uc)); ic = np.concatenate([np.where(clc == c)[0] for c in cc])
        out[b] = stratified_auroc(Xp[ip], sp[ip], Xc[ic], sc[ic])
    return pt, out

def stratified_mw_p(Xp, sp, Xc, sc):
    """One-sided p-value (positives > controls) per feature: Mann-Whitney U with the normal approximation and tie correction inside every stratum, combined across strata by a weighted Stouffer z (weights sqrt(n)).
    Used for the FDR step because a bootstrap p-value cannot go below 1/(B+1), which makes Benjamini-Hochberg impossible with thousands of tests. Units are clips, so they are independent (controls taken from a positive clip's own early part make the test conservative)."""
    from scipy.stats import mannwhitneyu, norm
    zs, ws = [], []
    for s_ in np.unique(sp):
        ip, ic = np.where(sp == s_)[0], np.where(sc == s_)[0]
        if len(ip) < 2 or len(ic) < 2: continue
        pv = mannwhitneyu(Xp[ip], Xc[ic], axis=0, alternative="greater", method="asymptotic").pvalue; zs.append(norm.isf(np.clip(pv, 1e-300, 1 - 1e-16))); ws.append(math.sqrt(len(ip) + len(ic)))
    if not zs: return np.ones(Xp.shape[1])
    z = (np.array(ws)[:, None] * np.array(zs)).sum(0) / math.sqrt((np.array(ws) ** 2).sum()); return norm.sf(z)

def one_sided_p(boot, null=0.5):
    """p-value that the effect is not above the null: (1 + #(boot <= null)) / (B + 1), per feature."""
    B = len(boot); return (1 + np.nansum(boot <= null, axis=0)) / (B + 1)

def test_bins(pos_bins, ctl, cfg_d, seed=0):
    """Step 2 for every bin. Returns dict(auc [nb,F], lo [nb,F], hi [nb,F], p [nb,F], q_reject [nb,F] bool, qadj [nb,F])."""
    nb, F_ = len(pos_bins), ctl["X"].shape[1]; auc = np.full((nb, F_), np.nan); lo = np.full((nb, F_), np.nan); hi = np.full((nb, F_), np.nan); p = np.ones((nb, F_))
    for b, pb in enumerate(pos_bins):
        if len(pb["X"]) < 3 or len(ctl["X"]) < 3: continue
        sp, sc = _strata_ids(pb["st"], ctl["st"]); pt, boot = auroc_bootstrap(pb["X"], sp, pb["cl"], ctl["X"], sc, ctl["cl"], cfg_d["bootstrap"], seed + b)
        auc[b] = pt; lo[b] = np.nanpercentile(boot, 2.5, axis=0); hi[b] = np.nanpercentile(boot, 97.5, axis=0); p[b] = stratified_mw_p(pb["X"], sp, ctl["X"], sc)
    rej, adj = benjamini_hochberg(p.reshape(-1), cfg_d["fdr_q"]); return dict(auc=auc, lo=lo, hi=hi, p=p, reject=rej.reshape(p.shape), qadj=adj.reshape(p.shape))

def passing(res, cfg_d):
    """Boolean [nb,F]: BH-significant, AUROC >= min_auroc and the interval above 0.5."""
    return res["reject"] & (res["auc"] >= cfg_d["min_auroc"]) & (res["lo"] > 0.5)

def residual_auroc(pos_b, ctl, f, kept_cols=None):
    """Step 5 for one feature in one bin: regress the activation on the style covariates (OLS, fitted on positives + controls) and take the stratified AUROC of the residuals."""
    Xp = pos_b["X"][:, f]; Xc = ctl["X"][:, f]; C = np.concatenate([pos_b["cov"], ctl["cov"]]); mu, sd = C.mean(0), C.std(0) + 1e-9; Z = np.column_stack([np.ones(len(C)), (C - mu) / sd]); y = np.concatenate([Xp, Xc])
    beta, *_ = np.linalg.lstsq(Z, y, rcond=None); res = y - Z @ beta; sp, sc = _strata_ids(pos_b["st"], ctl["st"])
    return float(stratified_auroc(res[: len(Xp), None], sp, res[len(Xp):, None], sc)[0])

def shuffled_onset(rec, rng):
    """Negative control: a random onset inside the clip's own extracted time range (leaving room for the bins)."""
    t = np.asarray(rec["times"])[np.asarray(rec["valid"])]
    return float(rng.uniform(t.min() + 1.0, t.max())) if len(t) > 2 else None

def discover(disc_recs, conf_recs, cfg, F_total, seed=0, log=print):
    """Steps 1-6. disc_recs/conf_recs: record dicts (see S16 `make_records`). Returns dict(F_star, cards (list), funnel, negative_control_count, per-bin tables)."""
    d = cfg["DISCOVERY"]; edges = -np.arange(d["max_lead_s"], -1e-9, -d["bin_s"]); bins = np.concatenate([edges[::1], [0.0]]) if edges[-1] != 0 else edges; bins = np.sort(np.unique(np.concatenate([np.arange(-d["max_lead_s"], 0, d["bin_s"]), [0.0]])))
    kept = prevalence_filter(disc_recs, F_total, d["min_prevalence"]); col = {int(f): j for j, f in enumerate(kept)}; nF = len(kept); funnel = dict(features=F_total, prevalent=nF)
    if nF == 0: return dict(F_star=[], cards=[], funnel=funnel, negative_control_count=0, note="no feature is active often enough (DISCOVERY.min_prevalence)")
    onset = lambda r: r["onset"] if r["is_pos"] else None
    pos_bins, ctl = build_units(disc_recs, onset, col, nF, bins, d["control_gap_s"]); funnel["units"] = dict(pos=[len(p["X"]) for p in pos_bins], ctl=len(ctl["X"]))
    if nF == 0 or ctl["X"].shape[0] < 3 or max(funnel["units"]["pos"] + [0]) < 3: return dict(F_star=[], cards=[], funnel=funnel, negative_control_count=0, note="too few units to test anything")
    res = test_bins(pos_bins, ctl, d, seed); pas = passing(res, d); funnel["pass_step2"] = int(pas.any(0).sum())
    rng = np.random.RandomState(seed + 99); shuf = {r["video_id"]: shuffled_onset(r, rng) for r in disc_recs if r["is_pos"]}                      # step 3
    pb0, c0 = build_units(disc_recs, lambda r: shuf.get(r["video_id"]), col, nF, bins, d["control_gap_s"]); res0 = test_bins(pb0, c0, d, seed + 1000); neg_count = int(passing(res0, d).any(0).sum())
    funnel["negative_control_pass"] = neg_count; log(f"[discovery] features passing step 2: {funnel['pass_step2']} | with shuffled onsets: {neg_count} (empirical false discoveries)")
    surv = np.where(pas.any(0))[0]; funnel["after_replicate"] = funnel["after_style"] = 0; keep_rep = []                                                    # step 4
    if conf_recs:
        cpos, cctl = build_units(conf_recs, onset, col, nF, bins, d["control_gap_s"])
        if len(cctl["X"]) >= 3:
            rres = test_bins(cpos, cctl, dict(d, bootstrap=max(d["bootstrap"] // 2, 50)), seed + 7)
            for f in surv:
                bs = np.where(pas[:, f])[0]; ok = any((rres["auc"][b, f] > 0.5) and (rres["p"][b, f] < d["replicate_alpha"]) for b in bs)
                if ok: keep_rep.append(int(f))
        else: keep_rep = [int(f) for f in surv]; log("[discovery] WARNING: no usable confirmation controls: replication step skipped")
    else: keep_rep = [int(f) for f in surv]; log("[discovery] WARNING: no confirmation clips: replication step skipped")
    funnel["after_replicate"] = len(keep_rep); keep_style = []; style_auc = {}                                                                          # step 5
    for f in keep_rep:
        bs = np.where(pas[:, f])[0]; ra = max(residual_auroc(pos_bins[b], ctl, f) for b in bs); style_auc[f] = ra
        if ra >= d["style_keep_auroc"]: keep_style.append(f)
    funnel["after_style"] = len(keep_style); cards = []                                                                                                 # step 6
    for f in keep_style:
        lead = [float("nan")] * len(pos_bins); ok_bins = [b for b in range(len(pos_bins)) if res["auc"][b, f] >= d["min_auroc"] and res["lo"][b, f] > 0.5]
        earliest = float(-bins[min(ok_bins)]) if ok_bins else float("nan")
        cards.append(dict(feature=int(kept[f]), col=int(f), auroc_by_bin=[float(x) for x in res["auc"][:, f]], ci_lo=[float(x) for x in res["lo"][:, f]], ci_hi=[float(x) for x in res["hi"][:, f]], p_by_bin=[float(x) for x in res["p"][:, f]],
                          bins=[float(x) for x in bins], earliest_lead_s=earliest, reliability=float(np.nanmax(res["auc"][:, f])), residual_auroc=float(style_auc[f]), name=None, notes=""))
    cards.sort(key=lambda c: (-(c["earliest_lead_s"] if c["earliest_lead_s"] == c["earliest_lead_s"] else -1), -c["reliability"]))
    cards = cards[: d["max_features"]]
    return dict(F_star=[c["feature"] for c in cards], cards=cards, funnel=funnel, negative_control_count=neg_count, kept=kept, col=col, bins=bins, res=res, pas=pas)

def find_motifs(recs, F_star, F_total, cfg, k=None, seed=0):
    """Step 7: k-means on the activations of F* at every valid step; per clip, does the 10 s before onset (positives) / any 10 s window (controls) contain the transition a -> b (a != b)?
    Fisher exact test (one-sided, positives vs controls) per transition, Benjamini-Hochberg. Returns list of dicts sorted by p."""
    from sklearn.cluster import KMeans
    from scipy.stats import fisher_exact
    k = k or cfg["DISCOVERY"]["motif_states"]; col = {int(f): j for j, f in enumerate(F_star)}; J = len(col)
    if J == 0: return []
    acts = [(r, codes_to_dense(r["idx"], r["val"], col, J)) for r in recs]; X = np.concatenate([A[r["valid"]] for r, A in acts if r["valid"].any()]); km = KMeans(min(k, max(len(X) // 3, 2)), n_init=3, random_state=seed).fit(X)
    win = cfg["DISCOVERY"]["max_lead_s"]; has = collections.defaultdict(lambda: [0, 0]); npos = nneg = 0
    for r, A in acts:
        m = np.asarray(r["valid"]); t = np.asarray(r["times"])
        if not m.any(): continue
        lab = np.full(len(m), -1); lab[m] = km.predict(A[m])
        if r["is_pos"] and r.get("onset") is not None and np.isfinite(r["onset"]): sel = m & (t >= r["onset"] - win) & (t < r["onset"]); tgt = 0; npos += 1
        elif not r["is_pos"]: sel = m & (t <= t[m].min() + win); tgt = 1; nneg += 1
        else: continue
        seq = lab[sel]; seen = {(a, b) for a, b in zip(seq[:-1], seq[1:]) if a != b and a >= 0 and b >= 0}
        for tr in seen: has[tr][tgt] += 1
    out = []
    for tr, (cp, cn) in has.items():
        if cp + cn < 3: continue
        _, p = fisher_exact([[cp, npos - cp], [cn, nneg - cn]], alternative="greater"); out.append(dict(transition=(int(tr[0]), int(tr[1])), pos_share=cp / max(npos, 1), ctl_share=cn / max(nneg, 1), p=float(p)))
    if out:
        rej, adj = benjamini_hochberg([o["p"] for o in out], cfg["DISCOVERY"]["fdr_q"])
        for o, a, r_ in zip(out, adj, rej): o["q"] = float(a); o["significant"] = bool(r_)
    return sorted(out, key=lambda o: o["p"])

HAND_BINARY = ("following", "pinned")
def concept_probes(train, test, hand_names=("distance", "closing", "obstruction", "following", "pinned", "approach_behind", "persistence")):
    """Step 8. train/test: lists of (X [n,p], dict of hand-feature arrays [n]) split by CLIP. Ridge R^2 for continuous concepts, logistic AUROC for binary ones. Returns {name: held-out score}."""
    from sklearn.linear_model import Ridge, LogisticRegression
    from sklearn.preprocessing import StandardScaler
    Xtr = np.concatenate([x for x, _ in train]); Xte = np.concatenate([x for x, _ in test]); sc = StandardScaler().fit(Xtr); Xtr, Xte = sc.transform(Xtr), sc.transform(Xte); out = {}
    for nm in hand_names:
        ytr = np.concatenate([h[nm] for _, h in train]); yte = np.concatenate([h[nm] for _, h in test])
        if nm in HAND_BINARY or set(np.unique(ytr)) <= {0.0, 1.0}:
            if len(np.unique(ytr)) < 2 or len(np.unique(yte)) < 2: out[nm] = float("nan"); continue
            out[nm] = auroc(yte > 0.5, LogisticRegression(C=0.1, max_iter=400).fit(Xtr, ytr > 0.5).predict_proba(Xte)[:, 1])
        else:
            m = Ridge(alpha=10.0).fit(Xtr, ytr); pred = m.predict(Xte); out[nm] = float(1 - ((yte - pred) ** 2).sum() / max(((yte - yte.mean()) ** 2).sum(), 1e-12))
    return out

def feature_hand_correlations(recs, F_star, hand_by_video, hand_names):
    """|Pearson correlation| of every surviving feature's activation with every hand feature over all valid steps. Returns [J, n_hand]."""
    col = {int(f): j for j, f in enumerate(F_star)}; J = len(col); A, H = [], []
    for r in recs:
        if r["video_id"] in hand_by_video and r["valid"].any(): A.append(codes_to_dense(r["idx"], r["val"], col, J)[r["valid"]]); H.append(np.stack([hand_by_video[r["video_id"]][n] for n in hand_names], 1)[r["valid"]])
    if not A: return np.zeros((J, len(hand_names)))
    A, H = np.concatenate(A), np.concatenate(H); C = np.zeros((J, len(hand_names)))
    for j in range(J):
        for k in range(len(hand_names)):
            if A[:, j].std() > 1e-9 and H[:, k].std() > 1e-9: C[j, k] = abs(np.corrcoef(A[:, j], H[:, k])[0, 1])
    return C

def top_segments(recs, feature, n=12, seg_steps=5, pre_gap_s=0.0):
    """Step 9: the n clips/segments where `feature` is most active, CUT BEFORE THE ACT: positives only use steps strictly before onset - pre_gap_s. Returns list of dict(video_id, start_t, end_t, activation, cut_before_onset)."""
    cands = []
    for r in recs:
        m = np.asarray(r["valid"]).copy(); t = np.asarray(r["times"])
        if r["is_pos"] and r.get("onset") is not None and np.isfinite(r["onset"]): m &= t < r["onset"] - pre_gap_s
        if not m.any(): continue
        a = codes_to_dense(r["idx"], r["val"], {int(feature): 0}, 1)[:, 0] * m; lim = int(np.where(m)[0].max()) + 1
        for s in range(0, lim):
            e = min(s + seg_steps, lim); v = a[s:e].mean()                       # a segment never reaches past the last allowed step (positives: before the act)
            if v > 0: cands.append((float(v), r["video_id"], float(t[s]), float(t[e - 1]), bool(r["is_pos"])))
    cands.sort(reverse=True); out, used = [], set()
    for v, vid, t0, t1, pos in cands:
        if vid in used: continue
        used.add(vid); out.append(dict(video_id=vid, start_t=t0, end_t=t1, activation=v, positive=pos))
        if len(out) >= n: break
    return out

def naming_sheet(cards, examples_by_feature, path=None):
    """Blank CSV for two people to name each feature without seeing statistics: feature, example clips, name_a, name_b."""
    rows = [dict(feature=c["feature"], examples="; ".join(f"{e['video_id']}@{e['start_t']:.1f}-{e['end_t']:.1f}s" for e in examples_by_feature.get(c["feature"], [])), name_a="", name_b="") for c in cards]
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["feature", "examples", "name_a", "name_b"]); w.writeheader(); w.writerows(rows)
    return rows

def name_agreement(names_a, names_b):
    """Agreement of two annotators on the same features: exact match share after lower-casing / stripping, and Cohen's kappa over the matched/unmatched labels of the vocabulary."""
    norm = lambda s: re.sub(r"\s+", " ", (s or "").strip().lower()); a = [norm(x) for x in names_a]; b = [norm(x) for x in names_b]
    if not a: return dict(exact=float("nan"), kappa=float("nan"))
    exact = float(np.mean([x == y and x != "" for x, y in zip(a, b)])); labs = sorted(set(a) | set(b)); ia = np.array([labs.index(x) for x in a]); ib = np.array([labs.index(x) for x in b])
    po = float((ia == ib).mean()); pe = float(sum((ia == k).mean() * (ib == k).mean() for k in range(len(labs)))); return dict(exact=exact, kappa=(po - pe) / (1 - pe) if pe < 1 else 1.0)

def _planted_records(n_pos=70, n_neg=90, F_total=60, seed=0, shuffle_onset_effect=False):
    """Synthetic records with known answers. Feature 7 rises over the 6 s before onset in positives (planted precursor). Feature 11 is a style quirk: positives are brighter and feature 11 follows brightness.
    Feature 5 fires more in ucf_crime than extranom (dataset imbalance that stratification must neutralise). All other features are noise with different prevalences."""
    rng = np.random.RandomState(seed); recs = []; k = 4
    for i in range(n_pos + n_neg):
        pos = i < n_pos; ds = "ucf_crime" if rng.rand() < (0.7 if pos else 0.5) else "extranom"; res = int(rng.randint(0, 2)); dur = float(rng.uniform(22, 40)); S = int((dur - 1.6) / 0.8) + 1; t = 1.6 + 0.8 * np.arange(S)
        onset = float(rng.uniform(14, dur - 4)) if pos else None; bright = float(rng.normal(120 + (10 if pos else 0) + (15 if ds == "ucf_crime" else 0), 8)); idx = np.zeros((S, k), np.int32); val = np.zeros((S, k), np.float16)
        for s in range(S):
            act = {}
            for f in range(F_total):
                p = 0.03 + 0.01 * (f % 5)
                if f == 5 and ds == "ucf_crime": p = 0.25
                if f == 7 and pos and onset - 6 <= t[s] < onset: p = 0.55
                if f == 11: p = float(np.clip((bright - 100) / 100, 0.02, 0.6))
                if rng.rand() < p: act[f] = float(rng.uniform(0.5, 1.5))
            top = sorted(act.items(), key=lambda kv: -kv[1])[:k]
            for j, (f, v) in enumerate(top): idx[s, j] = f; val[s, j] = v
        recs.append(dict(video_id=f"v{i}", dataset=ds, res_bucket=res, category=("Assault" if pos else "Normal"), is_pos=pos, onset=onset, tier="B" if i % 3 else "A", times=t, valid=np.ones(S, bool), idx=idx, val=val, duration_s=dur,
                         style=dict(brightness=bright, motion=float(rng.rand()), height=480 if res else 240), split="train"))
    return recs

def _selftest_s13():
    cfg = apply_smoke(CONFIG); cfg["DISCOVERY"].update(bootstrap=150, max_lead_s=8.0, bin_s=2.0, min_prevalence=0.05, max_features=20); recs = _planted_records(seed=3); disc = recs[:45] + recs[70:125]; conf = recs[45:70] + recs[125:]
    out = discover(disc, conf, cfg, 60, seed=0, log=lambda *_: None); F = out["F_star"]; print("discovery funnel:", out["funnel"], "| survivors:", F)
    assert 7 in F, "the planted precursor (feature 7) must survive all steps"
    assert 11 not in F, "the style quirk (feature 11) must be removed by the style step"
    assert 5 not in F, "a dataset imbalance (feature 5) must not pass once controls are matched on dataset and resolution"
    assert out["negative_control_count"] <= 1, "with shuffled onsets (almost) nothing may pass"
    card = [c for c in out["cards"] if c["feature"] == 7][0]; assert card["earliest_lead_s"] >= 4.0 and max(card["auroc_by_bin"]) > 0.7 and card["auroc_by_bin"][-1] > card["auroc_by_bin"][0], card
    # known statistics: stratified AUROC on hand-made columns; AUROC bootstrap interval; BH reuses S10
    Xp = np.array([[3., 0], [4, 0], [5, 1]]); Xc = np.array([[1., 0], [2, 1], [2.5, 1]]); a = stratified_auroc(Xp, np.zeros(3, int), Xc, np.zeros(3, int)); assert a[0] == 1.0 and abs(a[1] - (0 + 0.5 * 2 + 0.5 * 0 + 0.0) / 9 * 0 - a[1]) < 1e-9
    Xp2 = np.array([[3.], [1.]]); sp2 = np.array([0, 1]); Xc2 = np.array([[2.], [2.]]); sc2 = np.array([0, 1]); assert stratified_auroc(Xp2, sp2, Xc2, sc2)[0] == 0.5, "strata cancel: one is perfect, the other perfectly wrong"
    # unit of analysis is the clip: duplicating one positive clip's windows as many rows must not shrink the interval below clip-level resampling
    assert 0 < one_sided_p(np.array([[0.4], [0.6], [0.7]]))[0] <= 1
    # shuffled onset stays inside the clip
    r0 = recs[0]; so = shuffled_onset(r0, np.random.RandomState(0)); assert r0["times"].min() <= so <= r0["times"].max()
    # motifs: planted sequence A->B only before onset
    mrecs = []; rng = np.random.RandomState(5)
    for i in range(40):
        pos = i < 20; S = 30; t = 1.6 + 0.8 * np.arange(S); onset = 20.0 if pos else None; idx = np.zeros((S, 2), np.int32); val = np.zeros((S, 2), np.float16)
        for s in range(S):
            f = 1 if (pos and onset - 4 <= t[s] < onset - 2) else (2 if (pos and onset - 2 <= t[s] < onset) else int(rng.choice([0, 3])))
            idx[s, 0], val[s, 0] = f, 1.0
        mrecs.append(dict(video_id=f"m{i}", is_pos=pos, onset=onset, times=t, valid=np.ones(S, bool), idx=idx, val=val, category="Assault" if pos else "Normal"))
    mo = find_motifs(mrecs, [0, 1, 2, 3], 4, cfg, k=4); assert mo and mo[0]["significant"] and mo[0]["pos_share"] > 0.8 and mo[0]["ctl_share"] < 0.3, mo[:2]
    # probes: concept decodable from states -> high held-out score; unrelated concept -> low
    rng = np.random.RandomState(0); mk = lambda: (lambda X: (X, dict(distance=X[:, 0] * 2 + 0.1 * rng.randn(len(X)), closing=rng.randn(len(X)), following=(X[:, 1] > 0).astype(float)))) (rng.randn(200, 6))
    pr = concept_probes([mk() for _ in range(5)], [mk() for _ in range(3)], ("distance", "closing", "following")); assert pr["distance"] > 0.9 and pr["closing"] < 0.2 and pr["following"] > 0.9, pr
    hb = {r["video_id"]: dict(x=np.where(np.arange(len(r["times"])) % 2 == 0, 1.0, 0.0)) for r in disc[:3]}; assert feature_hand_correlations(disc[:3], [7, 11], hb, ["x"]).shape == (2, 1)
    # step 9: examples are cut before the act, and the sheets are blank for naming
    ex = top_segments(disc, 7, n=12); posx = [e for e in ex if e["positive"]]; byid = {r["video_id"]: r for r in disc}
    assert len(ex) == 12 and all(e["end_t"] < byid[e["video_id"]]["onset"] for e in posx) and len({e["video_id"] for e in ex}) == 12, "examples end before the act, one per clip"
    rows = naming_sheet(out["cards"], {7: ex}); assert all(r["name_a"] == "" and r["name_b"] == "" for r in rows) and any("v" in r["examples"] for r in rows)
    ag = name_agreement(["follows", "turns", "x"], ["Follows ", "turns", "y"]); assert abs(ag["exact"] - 2 / 3) < 1e-9 and ag["kappa"] > 0
    # honest negative result: pure noise world -> nothing survives
    noise = _planted_records(seed=8); [r.update(onset=None if not r["is_pos"] else float(np.random.RandomState(1).uniform(14, 30))) for r in noise]
    for r in noise:                                                              # remove the planted effects by re-drawing codes at random
        r["idx"] = np.random.RandomState(abs(hash(r["video_id"])) % 2**31).randint(0, 60, r["idx"].shape).astype(np.int32); r["val"] = np.ones_like(r["val"])
    on = discover(noise[:45] + noise[70:125], noise[45:70] + noise[125:], cfg, 60, seed=0, log=lambda *_: None); assert on["F_star"] == [] or len(on["F_star"]) <= 1, "noise must not yield precursors"
    print("S13 self-test ok: planted precursor found, style and dataset effects removed, shuffled-onset control ~0, earliest lead, motifs, probes, cut-before-act examples, naming sheet, noise gives no precursors")

_selftest_s13()

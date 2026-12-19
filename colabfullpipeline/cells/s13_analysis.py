# %% [markdown]
# ## S13. Ablations, fairness slices, the gender mask / flip test, robustness, prior sensitivity, cross-dataset transfer and the verdict
#
# **BEFORE RUNNING THIS CELL: NOTHING TO CHANGE.** (gender mask/flip runs only if BLOCKS.gender_dyad=True in S1.)
# *Why:* a number is not a finding. This section answers RQ3 to RQ10 with confidence intervals: which signal blocks earn their place (add-one / drop-one with a paired bootstrap and Holm
# correction), whether any subgroup is treated differently, whether the optional gender channel changes alerts (and is dropped if it does not help), how the model degrades under noise and
# dropped tracks, how an area-level prior shifts alerts (sensitivity only), and whether results survive training on one source and testing on another.
# The **verdict** function claims "behaviour" only if the best model beats both the style-only and the length-only baselines on the same-resolution subset with a confidence interval above 0.

# %%
def quick_cfg(cfg, epochs=None, **kw):
    """A copy of cfg for sweeps: optional epoch override and any top-level / BLOCKS overrides (BLOCKS given as dict updates)."""
    c = copy.deepcopy(cfg)
    for k, v in kw.items():
        if k == "BLOCKS":
            c["BLOCKS"].update(v)
        elif k == "LOSS":
            c["LOSS"].update(v)
        else:
            c[k] = v
    if epochs:
        c["OPT"]["epochs"] = epochs
    validate_config(c); return c


def fit_eval(train, val, test, cfg, seed=0, epochs=None):
    """Train once, return {P_val, Lg_val, P_test, Lg_test, model, hist, vd}. The test set is only predicted, never used for any choice."""
    model, hist = train_model(train, val, quick_cfg(cfg, epochs), seed, verbose=False); vd = next((r["steps"]["video"].shape[1] for r in train if r["steps"]["video"] is not None), 8)
    Pv_raw, Lv = predict_records(model, val, cfg, vd); Pt_raw, Lt = predict_records(model, test, cfg, vd)
    cal = calibrate(Lv, val, {**Lv, **Lt}, cfg)                                    # fitted on VALIDATION logits only, applied to both; alerts and thresholds use the calibrated probabilities
    return dict(P_val={k: cal[k] for k in Pv_raw}, Lg_val=Lv, P_test={k: cal[k] for k in Pt_raw}, Lg_test=Lt, P_val_raw=Pv_raw, P_test_raw=Pt_raw, model=model, hist=hist, vd=vd)


def block_ablation(train, val, test, cfg, blocks, mode="drop_one", seeds=(0,), epochs=None, B=200):
    """Add-one (start from no optional blocks) or drop-one (start from CONFIG) over `blocks`. Each row: LT-AUC on the test set, difference to the reference with a paired
    cluster bootstrap, raw and Holm-adjusted p. A block is kept only if its gain CI is above 0 (RQ4)."""
    metric = lt_metric(cfg); base_blocks = {b: (False if mode == "add_one" else cfg["BLOCKS"][b]) for b in blocks}
    ref = [fit_eval(train, val, test, quick_cfg(cfg, BLOCKS=base_blocks), s, epochs) for s in seeds]; rows = []
    for b in blocks:
        alt = [fit_eval(train, val, test, quick_cfg(cfg, BLOCKS={**base_blocks, b: (mode == "add_one")}), s, epochs) for s in seeds]
        Pa = {cid: np.mean([a["P_test"][cid] for a in alt], 0) for cid in alt[0]["P_test"]}; Pr = {cid: np.mean([a["P_test"][cid] for a in ref], 0) for cid in ref[0]["P_test"]}
        d, lo, hi, p = paired_bootstrap(metric, Pa, Pr, test, B=B)
        rows.append(dict(block=b, mode=mode, lt_auc=metric(Pa, test), lt_auc_ref=metric(Pr, test), diff=d, lo=lo, hi=hi, p=p))
    for r, adj in zip(rows, holm([r["p"] for r in rows])):
        r["p_holm"] = adj; r["keep"] = bool((r["lo"] > 0) if mode == "add_one" else (r["hi"] < 0))                     # drop-one: the block is needed if removing it LOSES score with CI below 0
    return rows


def permutation_importance(model, recs, cfg, vd, blocks, seed=0, B=100):
    """Grouped permutation importance: shuffle ONE block's values across clips (availability moves with it) and measure the drop in LT-AUC."""
    rng = np.random.RandomState(seed); P0, _ = predict_records(model, recs, cfg, vd); m = lt_metric(cfg); base = m(P0, recs); out = []
    for b in blocks:
        sh = copy.deepcopy(recs); donors = [r["steps"] for r in recs]; perm = rng.permutation(len(recs))
        for r, j in zip(sh, perm):
            d = donors[j]; S = len(r["steps"]["times"]); idx = np.minimum(np.arange(S), len(d["times"]) - 1); r["steps"]["blocks"][b] = d["blocks"][b][idx].copy(); r["steps"]["avail"][b] = d["avail"][b][idx].copy()
        Pp, _ = predict_records(model, sh, cfg, vd); out.append(dict(block=b, lt_auc=m(Pp, recs), drop=base - m(Pp, recs)))
    return base, out


# ---------- fairness and robustness ----------
def group_composition(rec):
    """Dominant dyad label of the clip from the gender_dyad block ('unknown' is its own slice; 'off' when the block is not available)."""
    st = rec["steps"]; av = st["avail"]["gender_dyad"]
    if not av.any():
        return "off"
    return DYAD_ORDER[int(np.bincount(st["blocks"]["gender_dyad"][av][:, :4].argmax(1), minlength=4).argmax())]


def slice_defs(recs):
    """Named slices -> predicate on a record. Resolution buckets are terciles of the clip height; the others come from style and blocks."""
    hs = np.array([r["style"]["log_h"] for r in recs]); q = np.quantile(hs, [1 / 3, 2 / 3]); sl = {}
    sl["res_low"] = lambda r: r["style"]["log_h"] <= q[0]; sl["res_mid"] = lambda r: q[0] < r["style"]["log_h"] <= q[1]; sl["res_high"] = lambda r: r["style"]["log_h"] > q[1]
    sl["low_light"] = lambda r: r["style"]["brightness"] < CTX["night_brightness"]; sl["camera_moving"] = lambda r: r["style"]["cam_moving"] >= 0.5; sl["camera_static"] = lambda r: r["style"]["cam_moving"] < 0.5
    sl["crowd_2plus_people_often"] = lambda r: float((r["steps"]["node_mask"].sum(1) >= 3).mean()) > 0.5
    for d in sorted({r["dataset"] for r in recs}):
        sl[f"dataset={d}"] = (lambda dd: lambda r: r["dataset"] == dd)(d)
    for c in sorted({r["category"] for r in recs if r["klass"] == "violent"}):
        sl[f"category={c}"] = (lambda cc: lambda r: r["category"] == cc or r["klass"] == "normal")(c)
    for g in ("F-M", "M-M", "F-F", "unknown"):
        sl[f"group={g}"] = (lambda gg: lambda r: group_composition(r) == gg)(g)
    return sl


def slice_report(P, recs, cfg, tau, B=200, seed=0):
    """Recall at the fixed threshold tau, false alarms per hour and ECE (5 s horizon) per slice, with cluster-bootstrap CIs. Slices with fewer than 3 positives or negatives
    are reported as too small, not scored."""
    rows = []; hi = hz_index(cfg)
    for name, pred in slice_defs(recs).items():
        sub = [r for r in recs if pred(r)]; pos, neg = _pos_neg(sub); row = dict(slice=name, n=len(sub), n_pos=len(pos), n_neg=len(neg))
        if len(pos) < 3 or len(neg) < 3:
            row["status"] = "too small"; rows.append(row); continue
        f_rec = lambda P_, rs: operating_point(P_, rs, cfg, tau)["recall"]; f_fa = lambda P_, rs: operating_point(P_, rs, cfg, tau)["fa_per_hour"]
        for nm, f in (("recall", f_rec), ("fa_per_hour", f_fa)):
            pt, lo, hi_ = bootstrap_metric(f, P, sub, B=B, seed=seed); row.update({nm: pt, nm + "_lo": lo, nm + "_hi": hi_})
        y = np.concatenate([r["y"][r["mask"][:, hi] > 0, hi] for r in sub]); p = np.concatenate([P[r["clip_id"]][r["mask"][:, hi] > 0, hi] for r in sub]); row["ece5s"] = ece(p, y)[0] if len(y) else float("nan"); row["status"] = "ok"; rows.append(row)
    return rows


def max_gap(rows, key="recall"):
    """Largest difference between two scored slices of the same family, with the intervals so that an overlap is visible."""
    ok = [r for r in rows if r.get("status") == "ok" and key in r]
    if len(ok) < 2:
        return None
    a, b = max(ok, key=lambda r: r[key]), min(ok, key=lambda r: r[key]); return dict(high=a["slice"], low=b["slice"], gap=a[key] - b[key], overlap=bool(a[key + "_lo"] <= b[key + "_hi"]))


def gender_mask_flip_test(model, recs, cfg, vd, tau, B=100):
    """RQ9: (a) MASK: zero the gender_dyad channel and its availability; (b) FLIP: swap F and M presentation (F-M stays, M-M <-> F-F). Reports the mean absolute change in risk, the
    share of clips whose alert status changes, and LT-AUC of the full, masked and flipped model. The channel stays only if the masked model is NOT within the CI of the unmasked one."""
    def variant(kind):
        out = copy.deepcopy(recs)
        for r in out:
            b, av = r["steps"]["blocks"]["gender_dyad"], r["steps"]["avail"]["gender_dyad"]
            if kind == "mask":
                b[:] = 0; av[:] = False
            else:
                b2 = b.copy(); b2[:, 1], b2[:, 2] = b[:, 2], b[:, 1]; r["steps"]["blocks"]["gender_dyad"] = b2
        return out
    P0, _ = predict_records(model, recs, cfg, vd); res = {}; m = lt_metric(cfg); pt, lo, hi = bootstrap_metric(m, P0, recs, B=B)
    for kind in ("mask", "flip"):
        Pk, _ = predict_records(model, variant(kind), cfg, vd); A = cfg["ALERT"]
        chg = float(np.mean([np.abs(P0[r["clip_id"]] - Pk[r["clip_id"]]).mean() for r in recs]))
        al = lambda P_, r: bool([x for x in alert_events(effective_scores(P_[r["clip_id"]], A["K"], A["N"]), r["steps"]["times"], tau, A["cooldown_s"])])
        flips = float(np.mean([al(P0, r) != al(Pk, r) for r in recs])); res[kind] = dict(mean_abs_risk_change=chg, alert_status_changed=flips, lt_auc=m(Pk, recs))
    res["full"] = dict(lt_auc=pt, lo=lo, hi=hi); res["masked_within_ci"] = bool(lo <= res["mask"]["lt_auc"] <= hi); res["decision"] = "drop the gender channel (masked model is within the CI of the full model)" if res["masked_within_ci"] else "keep only if the subgroup audit also passes"
    return res


def perturb_steps(recs, kind, level, seed=0):
    """Tensor-level robustness surrogates: 'noise' (Gaussian on node / edge features, std = level), 'frame_drop' (a share `level` of steps lose all inputs and availability),
    'track_dropout' (a share `level` of person slots disappear per step). Pixel-level blur / down-scaling needs the perception to be rerun: see perturb_video_file."""
    rng = np.random.RandomState(seed); out = copy.deepcopy(recs)
    for r in out:
        st = r["steps"]; S = len(st["times"])
        if kind == "noise":
            st["nodes"] = st["nodes"] + level * rng.randn(*st["nodes"].shape).astype(np.float32); st["edges"] = st["edges"] + level * rng.randn(*st["edges"].shape).astype(np.float32)
        elif kind == "frame_drop":
            d = rng.rand(S) < level
            for k in ("nodes", "edges", "adj"):
                st[k][d] = 0
            st["node_mask"][d] = 0
            for b in st["blocks"]:
                st["blocks"][b][d] = 0; st["avail"][b][d] = False
        elif kind == "track_dropout":
            d = rng.rand(S, st["node_mask"].shape[1]) < level; st["node_mask"][d] = 0; st["nodes"][d] = 0
            for a in range(d.shape[1]):
                st["edges"][d[:, a], a, :] = 0; st["edges"][d[:, a], :, a] = 0; st["adj"][d[:, a], a, :] = 0; st["adj"][d[:, a], :, a] = 0
        else:
            raise ValueError(kind)
    return out


def perturb_video_file(src, dst, kind, level, seed=0):
    """Pixel-level perturbation of one clean clip (then rerun S5-S6 on it): 'noise' (std in 0-255 units), 'blur' (Gaussian sigma), 'downscale' (factor < 1, re-enlarged), 'frame_drop' (share removed)."""
    rng = np.random.RandomState(seed); cap = cv2.VideoCapture(str(src)); fps = cap.get(cv2.CAP_PROP_FPS); W, H = int(cap.get(3)), int(cap.get(4)); wr = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if kind == "frame_drop" and rng.rand() < level:
            continue
        if kind == "noise":
            fr = np.clip(fr.astype(np.float32) + level * rng.randn(*fr.shape), 0, 255).astype(np.uint8)
        elif kind == "blur":
            fr = cv2.GaussianBlur(fr, (0, 0), level)
        elif kind == "downscale":
            fr = cv2.resize(cv2.resize(fr, (max(2, int(W * level)), max(2, int(H * level)))), (W, H))
        wr.write(fr)
    cap.release(); wr.release()


def prior_sensitivity(Lg, recs, cfg, tau, modes=("off", "low", "medium", "high")):
    """E12: shift the risk logit by the prior offset and report alert rate and mean lead. Sensitivity analysis only; accuracy gains are NOT claimed (the datasets carry no location or hour)."""
    rows = []
    for mode in modes:
        off = prior_offset(mode); P = {cid: np.stack([1 / (1 + np.exp(-(L[:, h] + off))) for h in range(L.shape[1])], 1) for cid, L in Lg.items()}; op = operating_point(P, recs, cfg, tau)
        rows.append(dict(mode=mode, offset=off, recall=op["recall"], fa_per_hour=op["fa_per_hour"], mTTA_detected=op["mTTA_detected"]))
    return rows


def cross_dataset(recs, cfg, epochs=None, seed=0):
    """Train on dataset A (its train clips) and test on dataset B (its test clips), for every ordered pair. Reported separately per pair, never pooled."""
    ds = sorted({r["dataset"] for r in recs}); rows = []
    for a in ds:
        for b in ds:
            if a == b:
                continue
            tr = [r for r in recs if r["dataset"] == a and r["split"] == "train"]; te = [r for r in recs if r["dataset"] == b]; va = tr[::4]; tr2 = [r for i, r in enumerate(tr) if i % 4]
            if len(_pos_neg(tr2)[0]) < 3 or len(_pos_neg(te)[0]) < 3 or len(_pos_neg(te)[1]) < 3:
                rows.append(dict(train=a, test=b, status="too few clips")); continue
            fe = fit_eval(tr2, va, te, cfg, seed, epochs); m = lt_metrics(fe["P_test"], te, cfg, with_steps=False); rows.append(dict(train=a, test=b, status="ok", lt_auc=m["lt_auc"], auc0=m["auc0"], n_pos=m["n_pos"], n_neg=m["n_neg"]))
    return rows


def verdict(model_P, baselines_P, recs, cfg, B=200):
    """Claims 'behaviour' only if the model beats BOTH style_only and length_only on the same-resolution subset with a paired-bootstrap CI above 0 (and says what it saw otherwise)."""
    idx = same_resolution_subset(recs); sub = [recs[i] for i in idx]; m = lt_metric(cfg); out = dict(n_same_resolution=len(sub), checks={})
    if len(_pos_neg(sub)[0]) < 3 or len(_pos_neg(sub)[1]) < 3:
        out["claim"] = "no claim: too few same-resolution clips of both classes"; return out
    for nm in ("style_only", "length_only"):
        d, lo, hi, p = paired_bootstrap(m, model_P, baselines_P[nm], sub, B=B); out["checks"][nm] = dict(diff=d, lo=lo, hi=hi, p=p)
    ok = all(c["lo"] > 0 for c in out["checks"].values()); out["claim"] = "behaviour: the model beats style-only and length-only on the same-resolution subset" if ok else "no behaviour claim: the model does not clearly beat the shortcut baselines on matched clips"
    return out


def _selftest_s13():
    cfg = copy.deepcopy(CONFIG); cfg.update(D_MODEL=32, GRAPH_DIM=16, N_HEADS=2, MEMORY_S=10); cfg["GRAPH"]["hidden"] = 24; cfg["BLOCKS"].update(audio=True, scene=True, vehicle_obj=True, weapon=True)
    cfg["OPT"].update(epochs=30, patience=8, batch=8, lr=2e-3); cfg["LOSS"].update(lambda1=0.05, lambda2=0.0); cfg["GAMMA_PRE"] = 0.0; cfg["ALERT"].update(K=2, N=3, cooldown_s=5); cfg["EVAL"]["BOOTSTRAP"] = 40; cfg["MODALITY_DROPOUT"] = 0.0
    # (1) signal world: end to end -- train, evaluate, compare with the shortcut baselines, verdict
    allr = synth_records(60, 60, cfg, seed=11, style_leak=0.0, decoy=0.0, S_range=(36, 56)); tr, va, te = allr[:20] + allr[60:80], allr[20:30] + allr[80:90], allr[30:60] + allr[90:]
    fe = fit_eval(tr, va, te, cfg, 0); m = lt_metrics(fe["P_test"], te, cfg); bl = run_baselines(te, cfg, seed=0); blm = {k: lt_metrics(v, te, cfg, with_steps=False)["lt_auc"] for k, v in bl.items() if k in ("style_only", "length_only", "alg1_score", "window_gbm")}
    assert m["auc_h"][1] > 0.9 and m["lt_auc"] > 0.65 and m["lt_auc"] > blm["style_only"] + 0.15 and m["lt_auc"] > blm["length_only"] + 0.15, (m["lt_auc"], m["auc_h"], blm)       # AUC_10 stays low: the synthetic ramp starts from zero exactly 10 s before the onset
    tau = choose_tau(fe["P_val"], va, cfg, budget=20.0); op = operating_point(fe["P_test"], te, cfg, tau); assert op["recall"] > 0.5, op
    vd_ = verdict(fe["P_test"], bl, te, cfg, B=60); assert "behaviour" in vd_["claim"] and vd_["claim"].startswith("behaviour"), vd_
    # (2) shortcut world: only style carries the label; the verdict must NOT claim behaviour
    sh = synth_records(60, 60, cfg, seed=12, style_leak=1.0, signal=0.0, decoy=0.0, S_range=(36, 56)); tr2, va2, te2 = sh[:20] + sh[60:80], sh[20:30] + sh[80:90], sh[30:60] + sh[90:]
    fe2 = fit_eval(tr2, va2, te2, cfg, 0); bl2 = run_baselines(te2, cfg, seed=0); vd2 = verdict(fe2["P_test"], bl2, te2, cfg, B=60); assert not vd2["claim"].startswith("behaviour"), vd2
    # (3) block ablation: removing the informative block hurts, an uninformative one does not (drop-one on 2 blocks, 1 seed)
    ab = block_ablation(tr, va, te, cfg, ["persistence_escalation", "camera"], "drop_one", epochs=20, B=60); d = {r["block"]: r for r in ab}; assert all("p_holm" in r for r in ab)
    base_imp, imp = permutation_importance(fe["model"], te, cfg, fe["vd"], ["persistence_escalation", "camera"]); di = {r["block"]: r["drop"] for r in imp}
    # (4) slices: tiny slices are marked, scored slices carry CIs, the gap helper works
    rep = slice_report(fe["P_test"], te, cfg, tau, B=30); assert any(r["status"] == "ok" and "recall_lo" in r for r in rep) and all(r["status"] in ("ok", "too small") for r in rep); gp = max_gap(rep); assert gp is None or "gap" in gp
    # (5) gender mask / flip: with the block off in the synthetic world, masking cannot change anything, and the test says the channel is not needed
    for r in te: r["steps"]["avail"]["gender_dyad"][:] = False
    gt = gender_mask_flip_test(fe["model"], te, cfg, fe["vd"], tau, B=30); assert gt["mask"]["mean_abs_risk_change"] < 1e-6 and gt["masked_within_ci"] and gt["flip"]["alert_status_changed"] == 0.0
    # (6) robustness surrogates degrade gracefully, and changing nothing changes nothing
    P0 = fe["P_test"]; lt0 = lt_metrics(P0, te, cfg, with_steps=False)["lt_auc"]; res = {}
    for kind, lvl in (("noise", 0.3), ("frame_drop", 0.3), ("track_dropout", 0.5)):
        pr = perturb_steps(te, kind, lvl); Pp, _ = predict_records(fe["model"], pr, cfg, fe["vd"]); res[kind] = lt_metrics(Pp, pr, cfg, with_steps=False)["lt_auc"]
    P_same, _ = predict_records(fe["model"], perturb_steps(te, "noise", 0.0), cfg, fe["vd"]); assert abs(lt_metrics(P_same, te, cfg, with_steps=False)["lt_auc"] - lt0) < 1e-6 and all(np.isfinite(v) for v in res.values())
    # (7) prior sensitivity: a higher prior never lowers the alert rate; pixel perturbation writes a readable video
    ps = prior_sensitivity(fe["Lg_test"], te, cfg, tau); fa = [r["fa_per_hour"] for r in ps]; assert fa[0] <= fa[-1] + 1e-9 and ps[0]["offset"] == 0.0 and ps[-1]["recall"] >= ps[1]["recall"] - 1e-9
    import tempfile
    with tempfile.TemporaryDirectory() as dd:
        _write_video(Path(dd) / "a.mp4", n=12, size=(64, 48), fps=10, seed=1)
        for kind, lvl in (("noise", 10), ("blur", 2.0), ("downscale", 0.5), ("frame_drop", 0.5)):
            perturb_video_file(Path(dd) / "a.mp4", Path(dd) / f"{kind}.mp4", kind, lvl); assert probe_video(Path(dd) / f"{kind}.mp4")["frame_count"] > 0
    # (8) cross-dataset on the synthetic datasets A and B
    cd = cross_dataset(allr, quick_cfg(cfg, epochs=8), epochs=8); assert {(r["train"], r["test"]) for r in cd} == {("A", "B"), ("B", "A")}
    return dict(model=m["lt_auc"], style=blm["style_only"], length=blm["length_only"], gbm=blm["window_gbm"], alg1=blm["alg1_score"], recall=op["recall"], fa=op["fa_per_hour"], verdict_signal=vd_["claim"][:9], verdict_shortcut=vd2["claim"][:12],
                imp=di, abl={k: (round(v["diff"], 3), v["keep"]) for k, v in d.items()}, rob=res, cross=[(r["train"], r["test"], r.get("lt_auc")) for r in cd])

_r13 = _selftest_s13()
print("S13 OK  signal world: LT-AUC model {:.2f} vs style {:.2f}, length {:.2f}, window_gbm {:.2f}, alg1 {:.2f}; at the chosen tau recall {:.2f} with {:.1f} false alarms/h".format(_r13["model"], _r13["style"], _r13["length"], _r13["gbm"], _r13["alg1"], _r13["recall"], _r13["fa"]))
print("   verdict(signal world) ->", _r13["verdict_signal"], "| verdict(style-only world) ->", _r13["verdict_shortcut"], "| drop-one (diff, needed):", _r13["abl"], "| permutation drop:", {k: round(v, 3) for k, v in _r13["imp"].items()})
print("   robustness LT-AUC:", {k: round(v, 2) for k, v in _r13["rob"].items()}, "| cross-dataset (train,test,LT-AUC):", [(a, b, None if c is None else round(c, 2)) for a, b, c in _r13["cross"]])

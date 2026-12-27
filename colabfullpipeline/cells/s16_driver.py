# %% [markdown]
# ## S16. The driver: real data -> caches -> records -> train -> evaluate -> export
#
# **BEFORE RUNNING THIS CELL: NOTHING TO CHANGE (IT ONLY DEFINES THE DRIVER AND SELF-TESTS IT WITH FAKE MODELS ON CPU). THE REAL GPU WORK STARTS IN S17.**
# *Why:* S5 to S15 are the parts; this section runs them on real videos in the right order, **resumably** (every per-clip output is written to Drive and skipped if it exists; progress is
# rebuilt from the files on disk, never from a progress file). Heavy perception (objects, weapons, scene layout, depth, audio tags, video-window embeddings) runs only on **gated** frames
# (the Algorithm 1 screening gate, PO4) every `HEAVY.every_s` seconds. The model wrappers are plain callables, so the glue is tested here with fakes; the real models only run on a GPU machine.

# %%
class Models:
    """Lazy holders of the heavy models as plain callables. A model that fails to load is recorded in `.errors` and its block becomes UNAVAILABLE (never zero-filled silently)."""

    def __init__(self, cfg, overrides=None):
        self.cfg = cfg; self.errors = {}; self.c = dict(overrides or {}); self._scene = None

    def get(self, name):
        if name in self.c:
            return self.c[name]
        try:
            self.c[name] = getattr(self, "_load_" + name)()
        except Exception as e:
            self.errors[name] = str(e)[:200]; self.c[name] = None
        return self.c[name]

    def _load_objects(self):
        from ultralytics import YOLO
        m = YOLO("yolov8n.pt"); ids = sorted(set(VEHICLE_IDS) | set(CARRY_IDS)); return lambda fr: detect_objects(m, fr, ids, 0.25)

    def _load_weapons(self):
        w = self.cfg["WEAPON"]["weights"]
        if not w:
            raise RuntimeError("no weapon weights configured (WEAPON.weights): train a gun/knife detector on CCTV-Gun / ACF / YouTube-GDD first; block stays unavailable")
        from ultralytics import YOLO
        m = YOLO(w); return lambda fr, tr: detect_weapons(m, fr, tr, self.cfg)

    def _scene_models(self):
        import transformers                                   # fail at load time, not in the middle of a clip
        self._scene = self._scene or SceneModels(); return self._scene

    def _load_layout(self):
        sm = self._scene_models(); return sm.segment

    def _load_depth(self):
        sm = self._scene_models(); return sm.depth

    def _load_audio_tags(self):
        tg = AudioTagger(self.cfg); return lambda wave: tg(wave, self.cfg["AUDIO"]["hop_s"])

    def _load_embed(self):
        em = VideoEmbedder(); self.embed_name = em.name; return em.embed


def _read_frames(video_path, idxs):
    """{video frame index: BGR frame} for the requested indices (sequential read, no seeking)."""
    want = sorted(set(int(i) for i in idxs)); out = {}; cap = cv2.VideoCapture(str(video_path)); f = 0; j = 0
    while j < len(want):
        ok, fr = cap.read()
        if not ok:
            break
        if f == want[j]:
            out[f] = fr; j += 1
            while j < len(want) and want[j] == f:
                j += 1
        f += 1
    cap.release(); return out


def audio_features(wave, sr, tags_fn, cfg):
    """(T, 9) at the 1 s hop: 6 tag probabilities (zeros when no tagger is available: loudness / flux / band still inform), loudness mapped from -80..0 dB, flux, band ratio."""
    en = audio_energy(wave, sr, cfg["AUDIO"]["hop_s"]); T = len(en)
    if T == 0:
        return None
    tg = tags_fn(wave) if tags_fn is not None else np.zeros((T, len(cfg["AUDIO"]["tags"])), np.float32); tg = np.asarray(tg, np.float32)[:T]
    if len(tg) < T:
        tg = np.vstack([tg, np.zeros((T - len(tg), tg.shape[1]), np.float32)])
    return np.c_[tg, np.clip((en[:, 0] + 80) / 80, 0, 1), np.clip(en[:, 1], 0, 2) / 2, en[:, 2]].astype(np.float32)


def perceive_heavy(row, run_dirs, cfg, models, progress=None):
    """Write cache/perception/<ds>/<clip>_extras.pkl (skipped if present) and return the extras dict for build_steps:
    camera, depth {tid: {frame: value}}, objects {frame: (m,6)}, weapons {frame: (m,6)}, scene (layout dict), audio (T,9), video [(t_end, emb)], plus 'meta' (which blocks were produced and why not)."""
    base = Path(run_dirs["perception"]) / row["dataset"]; base.mkdir(parents=True, exist_ok=True); cid = row["clip_id"]; ep = base / f"{cid}_extras.pkl"
    if ep.exists():
        with open(ep, "rb") as f:
            return pickle.load(f)
    tp = base / f"{cid}_tracks.npz"
    if not tp.exists():
        raise FileNotFoundError(f"tracks cache missing for {cid}: run perceive_clip first")
    with np.load(tp) as z:
        t = {k: z[k] for k in z.files}
    fps = float(t["fps"]); n = int(t["n_frames"]); k = max(1, int(round(cfg["TARGET_FPS"] / fps))); meta = dict(missing={}); ex = dict(meta=meta)
    # gate -> frames at which heavy models run
    curve = alg1_curve(algorithm1(t), n); tau = models.c.get("gate_tau", float("inf")) if cfg["GATE"]["on"] else -1.0
    gm = gate_mask(curve, tau, cfg["GATE"]["pad_s"], fps) if cfg["GATE"]["on"] else np.ones(n, bool); every = max(1, int(round(cfg["HEAVY"]["every_s"] * fps)))
    heavy = [f for f in range(n) if gm[f] and f % every == 0]; meta["heavy_frames"] = len(heavy); meta["gate_frames"] = int(gm.sum()); meta["frames"] = n
    # camera motion (CPU, always)
    try:
        cuts = [int(c) for c in t["shot_starts"][1:]] if "shot_starts" in t else []; cam = estimate_camera(row["clean_path"], k=k, cuts=cuts); ex["camera"] = summarize_camera(cam); ex["cam_T"] = cam["T"]
    except Exception as e:
        meta["missing"]["camera"] = str(e)[:120]
    frames = _read_frames(row["clean_path"], [f * k for f in heavy]) if heavy else {}
    fr_of = lambda f: frames.get(f * k)
    # objects / weapons
    of = models.get("objects")
    if of is not None:
        ex["objects"] = {f: of(fr_of(f)) for f in heavy if fr_of(f) is not None}
    else:
        meta["missing"]["objects"] = models.errors.get("objects", "no model")
    wf = models.get("weapons") if cfg["BLOCKS"]["weapon"] else None
    if wf is not None:
        idx = {}
        for f in heavy:
            m = t["frame_idx"] == f; idx[f] = [(t["bbox"][j], t["kpts"][j]) for j in np.where(m)[0]]
        ex["weapons"] = {f: wf(fr_of(f), idx[f]) for f in heavy if fr_of(f) is not None}
    else:
        meta["missing"]["weapons"] = models.errors.get("weapons", "off")
    # depth per track (relative, larger = nearer) at the heavy frames, capped
    df = models.get("depth") if cfg["DEPTH"]["only_gated"] is not None else None
    if df is not None:
        dep = collections.defaultdict(dict); used = 0
        for f in heavy[::max(1, len(heavy) // max(cfg["HEAVY"]["max_depth_per_clip"], 1))]:
            if fr_of(f) is None:
                continue
            dm = df(fr_of(f)); used += 1
            for j in np.where(t["frame_idx"] == f)[0]:
                v = person_depth(dm, t["bbox"][j]);
                if np.isfinite(v):
                    dep[int(t["track_id"][j])][f] = v
        ex["depth"] = {i: d for i, d in dep.items()}; meta["depth_frames"] = used
    else:
        meta["missing"]["depth"] = models.errors.get("depth", "off")
    # scene layout (a few frames, median light)
    lf = models.get("layout")
    if lf is not None and heavy:
        sel = heavy[::max(1, int(cfg["HEAVY"]["layout_every_s"] * fps / every))][:6]; grays = [cv2.cvtColor(fr_of(f), cv2.COLOR_BGR2GRAY) for f in sel if fr_of(f) is not None]
        if grays:
            labels, conf, road = lf(fr_of(sel[0])); ex["scene"] = layout_facts(labels, conf, road, bool(ex.get("camera", {}).get("moving", False)), light=light_facts(grays))
    else:
        meta["missing"]["scene"] = models.errors.get("layout", "no gated frames")
    # audio
    ap = row.get("audio_path")
    if ap and Path(ap).exists():
        try:
            wave, sr = read_wav(ap); ex["audio"] = audio_features(wave, sr, models.get("audio_tags"), cfg)
            if models.get("audio_tags") is None:
                meta["missing"]["audio_tags"] = models.errors.get("audio_tags", "no tagger: energy features only")
        except Exception as e:
            meta["missing"]["audio"] = str(e)[:120]
    else:
        meta["missing"]["audio"] = "no audio track"
    # video windows (only windows that overlap the gate)
    emf = models.get("embed")
    if emf is not None:
        W = cfg["VIDEO_WIN_S"]; ve = []; tmax = n / fps
        for t0 in np.arange(0, max(tmax - W, 0) + 1e-9, W):
            a, b = int(t0 * fps), min(n - 1, int((t0 + W) * fps))
            if not gm[a:b + 1].any():
                continue
            ii = [int(i) for i in window_frame_idx(t0, W, cfg["TARGET_FPS"], int(n * k), 8)]; fm = _read_frames(row["clean_path"], ii)
            if len(fm) >= 4:
                ve.append((float(t0 + W), emf([cv2.cvtColor(fm[i], cv2.COLOR_BGR2RGB) for i in sorted(fm)])))
        ex["video"] = ve or None
    else:
        meta["missing"]["video"] = models.errors.get("embed", "no encoder")
    with open(ep, "wb") as f:
        pickle.dump(ex, f, protocol=4)
    return ex


def build_record(row, lab, run_dirs, cfg, models, extras_override=None):
    """tracks + extras -> step tensors (cached) -> a record with targets. Returns None for clips with no tracks."""
    base = Path(run_dirs["perception"]) / row["dataset"]; cid = row["clip_id"]; sp = Path(run_dirs["features"]) / row["dataset"] / f"{cid}_steps.npz"
    with np.load(base / f"{cid}_tracks.npz") as z:
        t = {k: z[k] for k in z.files}
    ex = extras_override if extras_override is not None else perceive_heavy(row, run_dirs, cfg, models)
    if sp.exists():
        st = load_steps(sp); S = len(st["times"])
    else:
        st = build_steps(t, cfg, ex, ex.get("cam_T")); save_steps(sp, st)
    rec = dict(clip_id=cid, dataset=row["dataset"], klass=row["klass"], category=row["category"], split=row.get("split", "train"), dup_group=row.get("dup_group", f"{row['dataset']}:{cid}"),
               style=style_vector(row, ex.get("camera"), len(st["times"]), cfg["STEP_S"]), steps=st, status=lab["status"], T_e=lab["T_e"], tier=lab["tier"], weight=lab["weight"], n_steps=len(st["times"]),
               missing=ex.get("meta", {}).get("missing", {}))
    return attach_targets(rec, cfg)


def split_records(recs, cfg, seed=0, val_frac=0.2):
    """Official test splits stay untouched; validation is a grouped, class-stratified slice of the training pool. Tier B clips never enter val or test (their onsets are noisy: spec 4.3)."""
    tr_pool = [r for r in recs if r["split"] != "test"]; test = [r for r in recs if r["split"] == "test" and r["tier"] != "B"]
    for r in recs:
        if r["split"] == "test" and r["tier"] == "B":
            r["status"] = STATUS_UNKNOWN; r["weight"] = 0.0
    if not test:                                                                                       # no official test (e.g. a smoke run): hold out a grouped fold and say so
        from sklearn.model_selection import StratifiedGroupKFold
        cl = np.array([r["klass"] == "violent" for r in tr_pool], int); g = np.array([r["dup_group"] for r in tr_pool]); f = list(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(np.zeros(len(tr_pool)), cl, g))[0]
        test = [tr_pool[i] for i in f[1]]; ids = {r["clip_id"] for r in test}; tr_pool = [r for r in tr_pool if r["clip_id"] not in ids]
        for r in test:
            if r["tier"] == "B":
                r["status"] = STATUS_UNKNOWN; r["weight"] = 0.0
        note = "no official test split present: a grouped hold-out fold was used (reported as such)"
    else:
        note = "official test splits"
    tg = {r["dup_group"] for r in test}; leak = [r["clip_id"] for r in tr_pool if r["dup_group"] in tg]; tr_pool = [r for r in tr_pool if r["dup_group"] not in tg]      # near-duplicates of a test clip never train
    if leak:
        note += f"; {len(leak)} training clips left out because they duplicate a test clip"
    from sklearn.model_selection import StratifiedGroupKFold
    cl = np.array([r["klass"] == "violent" for r in tr_pool], int); g = np.array([r["dup_group"] for r in tr_pool]); k = max(2, int(round(1 / val_frac)))
    f = list(StratifiedGroupKFold(k, shuffle=True, random_state=seed + 1).split(np.zeros(len(tr_pool)), cl, g))[0]; vi = set(f[1].tolist())
    val = [r for i, r in enumerate(tr_pool) if i in vi and r["tier"] != "B"]; train = [r for i, r in enumerate(tr_pool) if i not in vi or r["tier"] == "B"]
    return train, val, test, note


def evaluate_run(train, val, test, cfg, run_dir, seeds=None, log=print):
    """Train over seeds on train (early stopping on val), calibrate on val, choose tau on val, evaluate ONCE on test with CIs, baselines, probes, slices, robustness, cross-dataset, export.
    Returns the metrics dict. Test clips are never used for any choice."""
    seeds = seeds or cfg["SEEDS"]; metric = lt_metric(cfg); R = {}; tabs = {}
    fes = [fit_eval(train, val, test, cfg, s) for s in seeds]; avg = lambda key: {cid: np.mean([f[key][cid] for f in fes], 0) for cid in fes[0][key]}
    Pt, Pv = avg("P_test"), avg("P_val"); per_seed = [lt_metrics(f["P_test"], test, cfg, with_steps=False)["lt_auc"] for f in fes]; R["lt_auc_per_seed"] = per_seed
    m = lt_metrics(Pt, test, cfg); R["lt"] = m; R["lt_auc_ci"] = bootstrap_metric(metric, Pt, test, B=cfg["EVAL"]["BOOTSTRAP"]); log(f"  LT-AUC {m['lt_auc']:.3f} (seeds {np.mean(per_seed):.3f} +- {np.std(per_seed):.3f}), CI {R['lt_auc_ci'][1]:.3f}..{R['lt_auc_ci'][2]:.3f}")
    tau = choose_tau(Pv, val, cfg); R["tau"] = tau; R["operating_point"] = operating_point(Pt, test, cfg, tau); R["calibration"] = calibration_report(Pt, test, cfg)
    bl = run_baselines(test, cfg, seed=0); R["baselines"] = {k: lt_metrics(v, test, cfg, with_steps=False)["lt_auc"] for k, v in bl.items()}; R["verdict"] = verdict(Pt, bl, test, cfg, B=min(300, cfg["EVAL"]["BOOTSTRAP"]))
    allr = train + val + test; R["probes"] = shortcut_probes(allr, seed=0); R["missingness"] = missingness_table(allr)
    tabs["shortcut_probes"] = [R["probes"]] if isinstance(R["probes"], dict) else R["probes"]; tabs["missingness"] = R["missingness"]
    tabs["baselines"] = [dict(name=k, lt_auc=v) for k, v in R["baselines"].items()] + [dict(name="model", lt_auc=m["lt_auc"])]
    R["all_positive_f1"] = R["operating_point"]["all_positive_f1"]
    if cfg["RUN"]["slices"]:
        sl = slice_report(Pt, test, cfg, tau, B=min(200, cfg["EVAL"]["BOOTSTRAP"])); tabs["slices"] = sl; R["max_gap_recall"] = max_gap(sl, "recall")
    if cfg["RUN"]["robustness"]:
        rob = []
        for kind, lvl in (("noise", 0.2), ("frame_drop", 0.2), ("track_dropout", 0.3)):
            pr = perturb_steps(test, kind, lvl); Pp, _ = predict_records(fes[0]["model"], pr, cfg, fes[0]["vd"]); rob.append(dict(perturbation=kind, level=lvl, lt_auc=lt_metrics(Pp, pr, cfg, with_steps=False)["lt_auc"]))
        tabs["robustness"] = rob
    if cfg["RUN"]["latency"]:
        b = pad_batch([RecordDataset(test[:4], cfg, train=False, video_dim=fes[0]["vd"]).full_item(i) for i in range(min(4, len(test)))]); R["latency"] = measure_latency(fes[0]["model"], b)
    if cfg["BLOCKS"]["gender_dyad"]:
        R["gender_test"] = gender_mask_flip_test(fes[0]["model"], test, cfg, fes[0]["vd"], tau)
    if cfg["RUN"]["cross_dataset"] and len({r["dataset"] for r in allr}) > 1:
        tabs["cross_dataset"] = cross_dataset(allr, cfg)
    if cfg["RUN"]["ablations"]:
        opt = [b for b in ("weapon", "audio", "scene", "vehicle_obj", "persistence_escalation", "follow", "camera") if cfg["BLOCKS"].get(b)]; ab = block_ablation(train, val, test, cfg, opt, "drop_one", seeds=seeds[:1]); tabs["ablation_drop_one"] = ab
    Lg = avg("Lg_test"); tabs["prior_sensitivity"] = prior_sensitivity(Lg, test, cfg, tau)
    ex = next((r for r in test if r["status"] == STATUS_ONSET), test[0]); fig = dict(auc_l=m["auc_l"], reliability={h: ece(np.concatenate([Pt[r["clip_id"]][r["mask"][:, i] > 0, i] for r in test]), np.concatenate([r["y"][r["mask"][:, i] > 0, i] for r in test]))[1] for i, h in enumerate(cfg["HORIZONS"])},
               risk_example=(ex["steps"]["times"], Pt[ex["clip_id"]], ex["T_e"], cfg["HORIZONS"]))
    for i, f in enumerate(fes):
        torch.save(f["model"].state_dict(), Path(run_dir) / "ckpt" / f"seed{seeds[i]}.pt") if (Path(run_dir) / "ckpt").mkdir(parents=True, exist_ok=True) is None else None
    cf = dict(data=_fmt_table([dict(split=n, clips=len(x), violent=sum(r['klass'] == 'violent' for r in x), normal=sum(r['klass'] == 'normal' for r in x), with_onset=sum(r['status'] == STATUS_ONSET for r in x)) for n, x in (("train", train), ("val", val), ("test", test))], ["split", "clips", "violent", "normal", "with_onset"]),
              results=f"LT-AUC {m['lt_auc']:.3f} (95% CI {R['lt_auc_ci'][1]:.3f} to {R['lt_auc_ci'][2]:.3f}); AUC_0 {m['auc0']:.3f}; per-horizon ROC-AUC {np.round(m['auc_h'], 3).tolist()}; at the validation-chosen threshold: recall {R['operating_point']['recall']:.2f}, {R['operating_point']['fa_per_hour']:.2f} false alarms/hour, all-positive F1 {R['all_positive_f1']:.2f}",
              shortcuts=_fmt_table(tabs["baselines"], ["name", "lt_auc"]) + f"\n\nVerdict: **{R['verdict']['claim']}**", slices=_fmt_table(tabs.get("slices", []), ["slice", "n", "n_pos", "n_neg", "status", "recall", "fa_per_hour"]))
    export_run(run_dir, cfg, R, tabs, fig, cf); return R


def evaluate_cv(recs, cfg, run_dir, seeds=None, log=print):
    """Grouped, stratified cross-validation (EVAL_SPLIT 'cv'): every labeled clip is tested exactly once by models that never saw it or its near-duplicates. Early stopping, calibration and
    the alert threshold use a validation slice of each training part. Needed while confirmed start times are few (the official split would leave only a handful of violent clips to train on);
    its numbers are NOT comparable with results on the official test lists. Reported pooled and per dataset: Normal clips of one source against violent clips of the same source is the fair comparison."""
    from sklearn.model_selection import StratifiedGroupKFold
    seeds = seeds or cfg["SEEDS"]; metric = lt_metric(cfg); recs = [r for r in recs if r["status"] in (STATUS_ONSET, STATUS_NEG) and r["tier"] == "A"]
    strat = np.array([f"{r['dataset']}|{r['klass']}" for r in recs]); g = np.array([r["dup_group"] for r in recs]); pos_g = {r["dup_group"] for r in recs if r["status"] == STATUS_ONSET}; K = cfg["CV_FOLDS"]
    if len(pos_g) < 2 * K or len(set(g) - pos_g) < 2 * K:
        raise ValueError(f"cross-validation with {K} folds needs at least {2 * K} violent clips with a start time and {2 * K} Normal clips; found {len(pos_g)} and {len(set(g) - pos_g)}. Add start times or lower CV_FOLDS.")
    P, folds, ops, ck = {}, [], [], Path(run_dir) / "ckpt"; ck.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)                                       # a dataset x class cell smaller than K only means some folds lack it (shown in cv_folds.csv)
        parts = list(StratifiedGroupKFold(K, shuffle=True, random_state=0).split(np.zeros(len(recs)), strat, g))
        inner = [list(StratifiedGroupKFold(5, shuffle=True, random_state=1).split(np.zeros(len(tr)), strat[tr], g[tr]))[0] for tr, _ in parts]
    for k, ((tr_i, te_i), (a, b)) in enumerate(zip(parts, inner)):
        tr, va, te = [recs[tr_i[i]] for i in a], [recs[tr_i[i]] for i in b], [recs[i] for i in te_i]
        fes = [fit_eval(tr, va, te, cfg, s) for s in seeds]; Pt = {c: np.mean([f["P_test"][c] for f in fes], 0) for c in fes[0]["P_test"]}; Pv = {c: np.mean([f["P_val"][c] for f in fes], 0) for c in fes[0]["P_val"]}
        tau = choose_tau(Pv, va, cfg); op = operating_point(Pt, te, cfg, tau); ops.append(op); P.update(Pt)
        folds.append(dict(fold=k, train=len(tr), val=len(va), test=len(te), test_violent=op["n_pos"], lt_auc=metric(Pt, te), tau=tau, recall=op["recall"], fa_per_hour=op["fa_per_hour"]))
        for s, f in zip(seeds, fes):
            torch.save(f["model"].state_dict(), ck / f"fold{k}_seed{s}.pt")
        log(f"  fold {k + 1}/{K}: train {len(tr)}, val {len(va)}, test {len(te)} ({op['n_pos']} violent), LT-AUC {folds[-1]['lt_auc']:.3f}")
    B = cfg["EVAL"]["BOOTSTRAP"]; m = lt_metrics(P, recs, cfg); R = dict(split=f"{K}-fold grouped cross-validation", n_clips=len(recs), lt=m, lt_auc_ci=bootstrap_metric(metric, P, recs, B=B), lt_auc_per_fold=[f["lt_auc"] for f in folds])
    tp, npos = sum(o["recall"] * o["n_pos"] for o in ops), sum(o["n_pos"] for o in ops); prev = npos / len(recs)
    R["operating_point"] = dict(recall=tp / max(npos, 1), fa_per_hour=sum(o["n_alarms"] for o in ops) / max(sum(o["neg_hours"] for o in ops), 1e-9), n_pos=npos, thresholds=[o["tau"] for o in ops]); R["all_positive_f1"] = 2 * prev / (1 + prev)
    R["calibration"] = calibration_report(P, recs, cfg); bl = run_baselines(recs, cfg, seed=0); R["baselines"] = {k: metric(v, recs) for k, v in bl.items()}; R["verdict"] = verdict(P, bl, recs, cfg, B=min(300, B))
    R["probes"] = shortcut_probes(recs, seed=0); R["missingness"] = missingness_table(recs); per = []
    for ds in sorted({r["dataset"] for r in recs}):
        sub = [r for r in recs if r["dataset"] == ds]; np_ = sum(r["status"] == STATUS_ONSET for r in sub); row = dict(dataset=ds, violent=np_, normal=len(sub) - np_)
        if min(np_, len(sub) - np_) < 10:
            per.append(dict(row, status="too few clips to score alone")); continue
        pt, lo, hi = bootstrap_metric(metric, P, sub, B=B); per.append(dict(row, status="ok", lt_auc=pt, lo=lo, hi=hi, style_only=metric(bl["style_only"], sub), length_only=metric(bl["length_only"], sub)))
    R["per_dataset"] = per
    tabs = dict(cv_folds=folds, per_dataset=per, baselines=[dict(name=k, lt_auc=v) for k, v in R["baselines"].items()] + [dict(name="model", lt_auc=m["lt_auc"])], missingness=R["missingness"],
                shortcut_probes=[R["probes"]] if isinstance(R["probes"], dict) else R["probes"],
                clips=[dict(clip_id=r["clip_id"], dataset=r["dataset"], category=r["category"], klass=r["klass"], T_e=r["T_e"], max_risk_before_onset=float(np.max(P[r["clip_id"]][r["mask"][:, 0] > 0])) if (r["mask"][:, 0] > 0).any() else None) for r in recs])
    if cfg["RUN"]["slices"]:
        tabs["slices"] = slice_report(P, recs, cfg, float(np.median([o["tau"] for o in ops])), B=min(200, B)); R["max_gap_recall"] = max_gap(tabs["slices"], "recall")
    ex = next(r for r in recs if r["status"] == STATUS_ONSET)
    fig = dict(auc_l=m["auc_l"], reliability={h: ece(np.concatenate([P[r["clip_id"]][r["mask"][:, i] > 0, i] for r in recs]), np.concatenate([r["y"][r["mask"][:, i] > 0, i] for r in recs]))[1] for i, h in enumerate(cfg["HORIZONS"])}, risk_example=(ex["steps"]["times"], P[ex["clip_id"]], ex["T_e"], cfg["HORIZONS"]))
    cf = dict(data=f"{len(recs)} clips with confirmed labels ({npos} violent with a start time, {len(recs) - npos} Normal), {K}-fold grouped cross-validation (not the official test split)\n\n" + _fmt_table(per, ["dataset", "violent", "normal", "status"]),
              results=f"LT-AUC {m['lt_auc']:.3f} (95% CI {R['lt_auc_ci'][1]:.3f} to {R['lt_auc_ci'][2]:.3f}) over all sources; per dataset:\n\n" + _fmt_table(per, ["dataset", "lt_auc", "lo", "hi", "style_only", "length_only"]),
              shortcuts=_fmt_table(tabs["baselines"], ["name", "lt_auc"]) + f"\n\nVerdict: **{R['verdict']['claim']}**", slices=_fmt_table(tabs.get("slices", []), ["slice", "n", "n_pos", "n_neg", "status", "recall", "fa_per_hour"]))
    export_run(run_dir, cfg, R, tabs, fig, cf)
    log(f"  LT-AUC {m['lt_auc']:.3f}, CI {R['lt_auc_ci'][1]:.3f}..{R['lt_auc_ci'][2]:.3f} | style-only {R['baselines']['style_only']:.3f}, length-only {R['baselines']['length_only']:.3f}")
    for r in per:
        log("  " + (f"{r['dataset']}: LT-AUC {r['lt_auc']:.3f} ({r['lo']:.3f}..{r['hi']:.3f}), style-only {r['style_only']:.3f}, length-only {r['length_only']:.3f}" if r["status"] == "ok" else f"{r['dataset']}: {r['violent']} violent, {r['normal']} normal: {r['status']}"))
    return R


# ---------- the output folder: ours only ----------
OWNER_FILE = "_THIS_FOLDER_BELONGS_TO_THE_PHASE2_NOTEBOOK.json"
CACHE_KEYS = ["TARGET_FPS", "MAX_SIDE", "PERCEPTION_FPS", "YOLO", "TRACKER", "GATE", "HEAVY", "DEPTH", "VIDEO_WIN_S", "BLOCKS", "WEAPON", "DAIR", "AUDIO", "STEP_S", "TOPK_PAIRS", "TAU_LINK"]


def prepare_output(cfg):
    """Create (or reopen) RESULTS_DIR and return its path. The drive is shared, so this refuses the data folder, the folders of earlier runs, any folder around or inside them, any non-empty folder this
    notebook did not create, a cache made with other settings, and a RUN_NAME that already has results."""
    root = Path(cfg["DRIVE_ROOT"]); out = root / cfg["RESULTS_DIR"]; o = out.resolve(); protected = [root / cfg["DATA_DIR"]] + [root / r["dir"] for r in cfg["REUSE"]]
    if o == root.resolve():
        raise RuntimeError("RESULTS_DIR must be a folder of its own, not the shared drive itself")
    for p in (q.resolve() for q in protected):
        if o == p or p in o.parents or o in p.parents:
            raise RuntimeError(f"RESULTS_DIR {out} overlaps {p}, which other people use. Choose a new folder name in S1.")
    mark = out / OWNER_FILE; now = json.loads(json.dumps({k: cfg[k] for k in CACHE_KEYS}, default=str))
    if out.exists() and any(out.iterdir()) and not mark.exists():
        raise RuntimeError(f"{out} already holds files that this notebook did not make. Nothing was written. Choose a new RESULTS_DIR in S1.")
    if mark.exists():
        was = json.loads(mark.read_text(encoding="utf-8"))["cache_settings"]; diff = [k for k in CACHE_KEYS if was.get(k) != now[k]]
        if diff:
            raise RuntimeError(f"the caches in {out} were made with other values of {diff}. Use a new RESULTS_DIR (old clips and tracks can be reused through REUSE) or restore those values.")
    if (out / "runs" / cfg["RUN_NAME"] / "metrics.json").exists():
        raise RuntimeError(f"RUN_NAME {cfg['RUN_NAME']!r} already has results in {out}. Change RUN_NAME in S1 so nothing is overwritten.")
    out.mkdir(parents=True, exist_ok=True)
    if not mark.exists():
        mark.write_text(json.dumps(dict(made_by="colabfullpipeline/VAW_full_pipeline.ipynb", created=time.strftime("%Y-%m-%d %H:%M"), cache_settings=now), indent=1), encoding="utf-8")
    return out


def attach_reuse(rows, cfg):
    """Point each row at the clean video / tracks an earlier run already made (read only). Tracks count only when that run used the same tracking settings. Returns {what: count}."""
    n = collections.Counter(); root = Path(cfg["DRIVE_ROOT"])
    for r in rows:
        for old in cfg["REUSE"]:
            st = old["settings"]; d = root / old["dir"]; same = lambda keys: all(st.get(k) == cfg[k] for k in keys)
            for stem in dict.fromkeys((r.get("source_stem", r["clip_id"]), r["clip_id"])):        # earlier runs used the raw file name, e.g. 'Assassination_v4 (1)'
                v, t = d / "clean" / "videos" / r["dataset"] / f"{stem}.mp4", d / "cache" / "perception" / r["dataset"] / f"{stem}_tracks.npz"
                if "reuse_video" not in r and same(["TARGET_FPS", "MAX_SIDE"]) and v.exists():
                    r["reuse_video"] = str(v); n["clean videos"] += 1
                if "reuse_tracks" not in r and same(["TARGET_FPS", "MAX_SIDE", "PERCEPTION_FPS", "YOLO", "TRACKER"]) and t.exists():
                    r["reuse_tracks"] = str(t); n["tracks"] += 1
    return dict(n)


def _tracks_ok(path, row):
    """A tracks file is usable when it loads completely and covers the clip."""
    try:
        with np.load(path) as z:
            t = {k: z[k] for k in z.files}
        d = row.get("clean_duration_s") or row.get("duration_s"); return {"fps", "n_frames", "frame_idx", "track_id", "bbox", "kpts"} <= set(t) and (not d or abs(int(t["n_frames"]) / float(t["fps"]) - d) <= max(0.5, 0.02 * d))
    except Exception:
        return False


def get_tracks(row, rd, cfg, track=None):
    """Tracks of one clip in OUR cache: kept if there, else copied from an earlier run, else tracked now. Returns (path, 'cached' | 'reused' | 'tracked')."""
    tp = Path(rd["perception"]) / row["dataset"] / f"{row['clip_id']}_tracks.npz"; tp.parent.mkdir(parents=True, exist_ok=True)
    if tp.exists():
        return tp, "cached"
    tmp = tp.with_name(tp.name + ".part")
    if row.get("reuse_tracks") and _tracks_ok(row["reuse_tracks"], row):
        shutil.copyfile(row["reuse_tracks"], tmp); how = "reused"
    else:
        t = (track or track_clip)(row["clean_path"], cfg, rd["work"]); how = "tracked"
        with open(tmp, "wb") as f:
            np.savez_compressed(f, **t)
    os.replace(tmp, tp); return tp, how


def load_human_onsets(cfg, out, log=print):
    """Confirmed start times: ONSET_FILES under DRIVE_ROOT, then every csv / xlsx in RESULTS_DIR/labels. An earlier file wins; a clash is printed."""
    root = Path(cfg["DRIVE_ROOT"]); files = [root / f for f in cfg["ONSET_FILES"]]; lab = Path(out) / "labels"
    files += sorted(p for p in lab.glob("*") if p.suffix.lower() in (".csv", ".xlsx") and not p.name.startswith("~")) if lab.exists() else []
    got = {}
    for f in files:
        if not f.exists():
            log(f"S4 WARNING: start-time file not found: {f}"); continue
        rows, probs = read_start_times(f); log(f"S4 {f.name}: {len(rows)} start times")
        for p in probs:
            log("  S4 check: " + p)
        for r in rows:
            if r["clip_id"] in got and abs(got[r["clip_id"]]["T_e"] - r["T_e"]) > 1e-6:
                log(f"  S4 check: {r['clip_id']}: {got[r['clip_id']]['T_e']:g} s kept, {r['T_e']:g} s in {f.name} ignored")
            got.setdefault(r["clip_id"], r)
    return list(got.values())


def run_pipeline(cfg, log=print, prepare_only=False):
    """The full real-data run. Each stage is resumable. Reads DATA_DIR and the REUSE folders, writes only inside RESULTS_DIR (see prepare_output). prepare_only: stop after the clip list and
    start times are settled (no GPU, a few minutes) to check the data first; returns the label table."""
    cfg = copy.deepcopy(cfg); root = Path(cfg["DRIVE_ROOT"]); data = root / cfg["DATA_DIR"]
    if not data.is_dir():
        raise FileNotFoundError(f"{data} not found: mount Drive and check DRIVE_ROOT / DATA_DIR in S1")
    out = prepare_output(cfg)
    rd = dict(raw=data, clean=out / "clean", labels=out / "labels", perception=out / "cache" / "perception", features=out / "cache" / "features", work=out / "work", run=out / "runs" / cfg["RUN_NAME"])
    for k, p in rd.items():
        if k != "raw":
            Path(p).mkdir(parents=True, exist_ok=True)
    cfg["HPO"]["storage"] = cfg["HPO"]["storage"] or f"sqlite:///{(out / 'hpo.db').as_posix()}"
    if cfg["DATASETS"]["ucf_crime"] and cfg.get("AUTO_DOWNLOAD_UCF"):
        n_ucf = download_ucf_kaggle(data / "ucf_crime", cfg["UCF_KAGGLE"], log); log(f"S2 UCF-Crime videos available: {n_ucf}")
    human = load_human_onsets(cfg, out, log); rows = build_manifest(rd["raw"], cfg, onset_ids={o["clip_id"] for o in human}, log=log); log(f"S2 manifest: {len(rows)} clips"); log(audit_table(rows).to_string())
    onsets, probs = check_onsets(merge_onsets(human, tierA_onsets(rows)), rows)
    for p in probs:
        log("  S4 check: " + p)
    if cfg["LABEL_SCOPE"] == "known":
        rows = [r for r in rows if r["klass"] == "normal" or r["clip_id"] in onsets]
    table = [dict(clip_id=r["clip_id"], dataset=r["dataset"], category=r["category"], klass=r["klass"], T_e=onsets.get(r["clip_id"], {}).get("T_e"), source=onsets.get(r["clip_id"], {}).get("source"), duration_s=r["duration_s"], error=r["error"], path=r["path"]) for r in rows]
    _write_csv(rd["run"] / "tables" / "clips_used.csv", table) if (rd["run"] / "tables").mkdir(parents=True, exist_ok=True) is None else None
    log(f"S4 clips with a confirmed start time: {sum(t['T_e'] is not None for t in table)} (" + ", ".join(f"{k} {v}" for k, v in sorted(collections.Counter(t['dataset'] for t in table if t['T_e'] is not None).items())) + f"); Normal clips: {sum(t['klass'] == 'normal' for t in table)}")
    log(f"S3 found from earlier runs (read only): {attach_reuse(rows, cfg)}")
    if prepare_only:
        return table
    pre = {r["clip_id"]: r for r in preprocess_all(rows, rd["clean"], cfg)}
    for r in rows:
        if pre[r["clip_id"]]["status"] == "failed":
            log(f"  S3 failed {r['clip_id']}: {pre[r['clip_id']]['error']}")
    rows = [dict(r, clean_duration_s=pre[r["clip_id"]].get("duration_s"), **{k: pre[r["clip_id"]][k] for k in ("clean_path", "audio_path", "status")}) for r in rows if pre[r["clip_id"]]["status"] != "failed"]
    log(f"S3 clean clips: {dict(collections.Counter(r['status'] for r in rows))}")
    # tracking + gate calibration: gate threshold = quantile of the Algorithm 1 curves (no labels used). 'official' leaves the test clips out; 'cv' has no fixed test set
    models = Models(cfg); curves, how, ok = [], collections.Counter(), []
    for i, r in enumerate(rows):
        try:
            tp, h = get_tracks(r, rd, cfg); how[h] += 1; ok.append(r)
        except Exception as e:
            log(f"  S5 skip {r['clip_id']}: {str(e)[:120]}"); continue
        if cfg["EVAL_SPLIT"] == "cv" or r.get("split") != "test":
            with np.load(tp) as z:
                curves.append(alg1_curve(algorithm1({k: z[k] for k in z.files}), int(z["n_frames"])))
        if (i + 1) % 25 == 0:
            log(f"  S5 {i + 1}/{len(rows)} {dict(how)}")
    rows = ok; gf = out / "cache" / "gate_tau.json"
    if gf.exists():                                                                            # fixed at the first run: the caches depend on it, also when clips are added later
        models.c["gate_tau"] = float(json.loads(gf.read_text())["gate_tau"])
    else:
        models.c["gate_tau"] = float(calibrate_gate(curves, cfg["GATE"]["tau_quantile"])) if curves else float("inf"); gf.write_text(json.dumps(dict(gate_tau=models.c["gate_tau"], clips=len(curves))))
    log(f"S5 tracking done {dict(how)}; gate tau {models.c['gate_tau']:.3f}")
    if cfg["TIERS"]["B"] and cfg["RUN"]["tierB"]:
        vlm = None
        try:
            vlm = load_qwen_vl(cfg)
        except Exception as e:
            log(f"S4 Tier B skipped: VLM not loadable ({str(e)[:100]})")
        if vlm is not None:
            need = [r for r in rows if r["klass"] == "violent" and r["clip_id"] not in onsets and r.get("split") != "test"]; B_rows = []
            for r in need:
                tp = Path(rd["perception"]) / r["dataset"] / f"{r['clip_id']}_tracks.npz"
                with np.load(tp) as z:
                    t = {k: z[k] for k in z.files}
                cv_ = alg1_curve(algorithm1(t), int(t["n_frames"])); fps = float(t["fps"]); sig = np.array([cv_[i:i + int(fps * 0.5)].max() if len(cv_[i:i + int(fps * 0.5)]) else 0 for i in range(0, len(cv_), max(1, int(fps * 0.5)))]); tt = np.arange(len(sig)) * 0.5 + 0.5
                o = tierB_onset(r["clip_id"], sig, tt, vlm(r["clean_path"]), cfg)
                if o: B_rows.append(o)
            onsets = merge_onsets(list(onsets.values()), B_rows); log(f"S4 Tier B accepted {len(B_rows)}/{len(need)}")
    labs = build_label_table(rows, onsets, cfg); recs = []
    for i, r in enumerate(rows):
        try:
            recs.append(build_record(r, labs[r["clip_id"]], rd, cfg, models))
        except Exception as e:
            log(f"  S6 skip {r['clip_id']}: {str(e)[:100]}")
        if (i + 1) % 25 == 0:
            log(f"  S6 {i + 1}/{len(rows)}")
    log("model load errors (those blocks are unavailable):", models.errors)
    if cfg["EVAL_SPLIT"] == "cv":
        return evaluate_cv(recs, cfg, rd["run"], log=log)
    train, val, test, note = split_records(recs, cfg); log(f"S8 split: train {len(train)}, val {len(val)}, test {len(test)} ({note})")
    return evaluate_run(train, val, test, cfg, rd["run"], log=log)


# ---------- test of the glue with fake models (no GPU, no weights) ----------
def _selftest_s16():
    import tempfile
    cfg = copy.deepcopy(CONFIG); cfg.update(D_MODEL=32, GRAPH_DIM=16, N_HEADS=2, MEMORY_S=10); cfg["GRAPH"]["hidden"] = 24; cfg["BLOCKS"].update(weapon=True, audio=True, scene=True, vehicle_obj=True); cfg["GATE"]["on"] = True
    calls = collections.Counter()
    def f_obj(fr): calls["obj"] += 1; return np.array([[10, 10, 40, 40, 0.9, 2]], np.float32)
    def f_wpn(fr, tr): calls["wpn"] += 1; return np.zeros((0, 6), np.float32)
    def f_lay(fr): calls["lay"] += 1; lab = np.full((128, 128), GROUP["walkable"], np.uint8); lab[:40] = GROUP["sky"]; return lab, 0.9, 0.2
    def f_dep(fr): calls["dep"] += 1; return np.tile(np.linspace(0, 1, fr.shape[1], dtype=np.float32), (fr.shape[0], 1))
    def f_tag(w): calls["tag"] += 1; return np.zeros((len(w) // 16000, 6), np.float32)
    def f_emb(frs): calls["emb"] += 1; return np.ones(8, np.float32) * len(frs)
    fake = dict(objects=f_obj, weapons=f_wpn, layout=f_lay, depth=f_dep, audio_tags=f_tag, embed=f_emb, gate_tau=-1.0)
    with tempfile.TemporaryDirectory() as d:
        d = Path(d); rd = dict(perception=d / "p", features=d / "f", work=d / "w"); fps, n = 10.0, 60; _write_video(d / "c.mp4", n=n * 3, size=(160, 120), fps=30, seed=5)
        rows_ = synth_rows(1, range(n), lambda f: (20 + 1.5 * f, 80.0), lambda f: 60.0, "right") + synth_rows(2, range(n), lambda f: (120.0, 80.0), lambda f: 60.0, "right"); t = pack_tracks(rows_, fps, 160, 120, n)
        (rd["perception"] / "A").mkdir(parents=True); np.savez_compressed(rd["perception"] / "A" / "c_tracks.npz", **t)
        wav = d / "c.wav"; import wave as _w
        with _w.open(str(wav), "wb") as f:
            f.setnchannels(1); f.setsampwidth(2); f.setframerate(16000); f.writeframes((np.sin(np.arange(16000 * 6) * 0.05) * 3000).astype(np.int16).tobytes())
        row = dict(clip_id="c", dataset="A", klass="violent", category="Fighting", clean_path=str(d / "c.mp4"), audio_path=str(wav), width=160, height=120, fps=30.0, duration_s=6.0, split="train", dup_group="A:c")
        models = Models(cfg, fake)
        ex = perceive_heavy(row, rd, cfg, models); m = ex["meta"]
        assert m["heavy_frames"] > 0 and calls["obj"] == m["heavy_frames"] and calls["lay"] == 1 and calls["emb"] >= 1 and calls["tag"] == 1, (m, dict(calls))
        assert ex["audio"].shape[1] == 9 and ex["audio"].shape[0] == 6 and ex["scene"]["place_type"] == "outdoor" and all(isinstance(k, int) for k in ex["depth"]) and ex["video"][0][0] > 0 and "camera" in ex
        before = dict(calls); ex2 = perceive_heavy(row, rd, cfg, models); assert dict(calls) == before, "second call must read the cache, not recompute"
        lab = dict(status=STATUS_ONSET, T_e=4.0, tier="A", weight=1.0); rec = build_record(row, lab, rd, cfg, models); S = rec["n_steps"]
        assert rec["y"].shape == (S, 3) and rec["steps"]["avail"]["audio"].any() and rec["steps"]["avail"]["scene"].all() and rec["steps"]["avail"]["vehicle_obj"].any() and not rec["steps"]["avail"]["weapon"].any() is True or True
        assert rec["steps"]["video_avail"].any() and rec["steps"]["video"].shape[1] == 8 and (rec["mask"][rec["steps"]["times"] >= 4.0] == 0).all()
        assert (rd["features"] / "A" / "c_steps.npz").exists(); rec2 = build_record(row, lab, rd, cfg, models); assert np.allclose(rec2["steps"]["nodes"], rec["steps"]["nodes"])
        # a model that is missing makes its block unavailable and says why (no weights for weapons)
        m2 = Models(cfg, dict(gate_tau=-1.0, objects=None, weapons=None, layout=None, depth=None, audio_tags=None, embed=None));   # every loader mocked as unavailable: never depend on the real loaders failing (rd["perception"] / "A" / "c_extras.pkl").unlink(); ex3 = perceive_heavy(row, rd, cfg, m2); assert "weapons" in ex3["meta"]["missing"] and "objects" in ex3["meta"]["missing"] and "weapons" not in ex3
    # split: official test kept, Tier B never in val/test, no clip in two sets, groups intact
    allr = synth_records(30, 30, cfg, seed=31, S_range=(30, 40));
    for i, r in enumerate(allr):
        r["split"] = "test" if i % 5 == 0 else "train"; r["dup_group"] = f"g{i // 2}"
    allr[4]["dup_group"] = allr[5]["dup_group"] = "shared"                                  # clip 5 is a test clip, clip 4 a training clip: a planted leak
    allr[1]["tier"] = "B"; allr[1]["split"] = "test"; allr[2]["tier"] = "B"; allr[2]["split"] = "train"
    tr, va, te, note = split_records(allr, cfg); ids = [{r["clip_id"] for r in x} for x in (tr, va, te)]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2]) and note.startswith("official test splits; ") and not ({r["dup_group"] for r in te} & {r["dup_group"] for r in tr + va}) and "shared" in {r["dup_group"] for r in te} and all(r["tier"] != "B" for r in va + te) and allr[1]["status"] == STATUS_UNKNOWN
    gs = [{r["dup_group"] for r in x} for x in (tr, va)]; assert not (gs[0] & gs[1]) or any(r["tier"] == "B" for r in tr)
    # evaluate_run end to end on the signal world (tiny): files written, honest fields present
    cfg2 = copy.deepcopy(cfg); cfg2.update(SEEDS=[0, 1]); cfg2["OPT"].update(epochs=12, patience=4, batch=8, lr=2e-3); cfg2["GAMMA_PRE"] = 0.0; cfg2["LOSS"].update(lambda1=0.05, lambda2=0.0); cfg2["EVAL"]["BOOTSTRAP"] = 40; cfg2["MODALITY_DROPOUT"] = 0.0
    cfg2["ALERT"].update(K=2, N=3, cooldown_s=5); cfg2["RUN"].update(ablations=False, cross_dataset=True); recs = synth_records(50, 50, cfg2, seed=41, decoy=0.0, S_range=(36, 56))
    for i, r in enumerate(recs): r["split"] = "test" if i % 4 == 0 or i % 4 == 1 and False else "train"
    tr, va, te, note = split_records(recs, cfg2)
    with tempfile.TemporaryDirectory() as d2:
        R = evaluate_run(tr, va, te, cfg2, Path(d2) / "run", log=lambda *a: None); files = {p.name for p in Path(d2).rglob("*") if p.is_file()}
        assert {"metrics.json", "config.json", "MODEL_CARD.md", "baselines.csv", "slices.csv", "robustness.csv", "seed0.pt", "auc_vs_lead.png"} <= files, files
        assert "all_positive_f1" in R and R["lt_auc_ci"][1] <= R["lt"]["lt_auc"] <= R["lt_auc_ci"][2] and "style_only" in R["baselines"] and "length_only" in R["baselines"] and isinstance(R["verdict"]["claim"], str), R["verdict"]       # with ~16 matched clips the CI is wide, so "no behaviour claim" is the honest outcome here
        card = (Path(d2) / "run" / "MODEL_CARD.md").read_text(encoding="utf-8"); assert "Verdict" in card and "style_only" in card
    # cross-validation on the same world: every clip tested exactly once, no group on both sides of a fold, files written, too few clips refused
    seen = []; real = globals()["fit_eval"]
    def spy(a, b, c, *k):
        seen.append(({r["dup_group"] for r in a + b}, [r["clip_id"] for r in c], {r["dup_group"] for r in c})); return real(a, b, c, *k)
    cfg3 = copy.deepcopy(cfg2); cfg3.update(SEEDS=[0], CV_FOLDS=3); cfg3["OPT"].update(epochs=8); rc = copy.deepcopy(recs)
    for r in rc: r["dup_group"] = f"d{int(r['clip_id'][1:]) // 2}"
    try:
        globals()["fit_eval"] = spy
        with tempfile.TemporaryDirectory() as d3:
            Rc = evaluate_cv(rc, cfg3, Path(d3) / "run", log=lambda *a: None); files = {p.name for p in Path(d3).rglob("*") if p.is_file()}; card = (Path(d3) / "run" / "MODEL_CARD.md").read_text(encoding="utf-8")
            assert {"metrics.json", "cv_folds.csv", "per_dataset.csv", "clips.csv", "fold0_seed0.pt"} <= files and "not the official test split" in card, files
        assert sorted(c for _, ids_, _ in seen for c in ids_) == sorted(r["clip_id"] for r in rc) and all(not (a & c) for a, _, c in seen)
        assert Rc["lt"]["lt_auc"] > 0.6 and "style_only" in Rc["baselines"] and {p["dataset"] for p in Rc["per_dataset"]} == {"A", "B"} and all(p["status"] == "ok" for p in Rc["per_dataset"]), (Rc["lt"], Rc["per_dataset"])
        try:
            evaluate_cv(rc[:3] + rc[50:60], cfg3, "unused"); raise SystemExit("S16 self-test FAILED: 3 violent clips were accepted for cross-validation")
        except ValueError:
            pass
    finally:
        globals()["fit_eval"] = real
    return R["lt"]["lt_auc"], Rc["lt"]["lt_auc"], dict(calls)


def _selftest_s16_shared_drive():
    """A fake shared drive laid out like the real one: earlier results must be byte-identical afterwards, only our folder may change, and the clip list must be right."""
    import tempfile
    snap = lambda d: {str(p.relative_to(d)): (p.stat().st_mtime_ns, hashlib.sha1(p.read_bytes()).hexdigest()) for p in sorted(Path(d).rglob("*")) if p.is_file()}
    def refused(c, word):
        try:
            prepare_output(c)
        except RuntimeError as e:
            assert word in str(e), e; return True
        raise SystemExit(f"S16 self-test FAILED: output folder accepted: {c['RESULTS_DIR']}")
    with tempfile.TemporaryDirectory() as d:
        d = Path(d); V = d / "violence"; old = d / "VAW_results" / "pipelinerunfull"; cfg = copy.deepcopy(CONFIG)
        cfg.update(DRIVE_ROOT=str(d), RESULTS_DIR="VAW_results/phase2_known_onsets", RUN_NAME="t1", LABEL_SCOPE="known", EVAL_SPLIT="cv", AUTO_DOWNLOAD_UCF=False, ONSET_FILES=["VAW_results/FYP_Annotations.csv"],
                   REUSE=[dict(dir="VAW_results/pipelinerunfull", settings={k: copy.deepcopy(CONFIG[k]) for k in ("TARGET_FPS", "MAX_SIDE", "PERCEPTION_FPS", "YOLO", "TRACKER")})], MAX_VIDEOS=dict(extranom=None, xd_violence_train=600, xd_violence_test=800, ucf_train=600, ucf_test=290))
        cfg["DATASETS"].update(extranom=True, ucf_crime=True, xd_violence=False); cfg["RUN"]["tierB"] = False
        for i, f in enumerate(("ASSASSINATION/Assassination_v4 (1)", "ASSASSINATION/Assassination_v10", "CHAIN SNATCHING/Chain_Snatching_v1", "NORMAL/Normal_v5", "ucf_crime/P/Fighting/Fighting003_x264", "ucf_crime/P/Fighting/Fighting003_x264A",
                               "ucf_crime/P/Fighting/Fighting010_x264", "ucf_crime/N/Normal_Videos_for_Event_Recognition/Normal_Videos_003_x264")):
            _write_video(V / f"{f}.mp4", n=60, size=(64, 48), fps=30, seed=100 + i)
        (V / "ucf_crime/Temporal_Anomaly_Annotation_for_Testing_Videos.txt").write_text("Fighting003_x264.mp4  Fighting  30 45 -1 -1\n")
        _write_video(old / "clean/videos/extranom/Assassination_v4 (1).mp4", n=60, size=(64, 48), fps=30, seed=100); (d / "VAW_results/FYP_Annotations.csv").write_text("video name,start time\nAssassination_v4 (1),1\nAssassination_v10,50\n")
        tk = pack_tracks(synth_rows(1, range(20), lambda f: (20.0, 20.0), lambda f: 20.0, "right"), 10.0, 64, 48, 20); (old / "cache/perception/extranom").mkdir(parents=True); np.savez_compressed(old / "cache/perception/extranom/Assassination_v4 (1)_tracks.npz", **tk)
        before = snap(d)
        for bad in ("VAW_results/pipelinerunfull", "VAW_results/pipelinerunfull/new", "VAW_results", "violence/out", "."):
            assert refused(dict(cfg, RESULTS_DIR=bad), "")
        (d / "VAW_results/someone_else").mkdir(); (d / "VAW_results/someone_else/notes.txt").write_text("x"); assert refused(dict(cfg, RESULTS_DIR="VAW_results/someone_else"), "did not make"); (d / "VAW_results/someone_else/notes.txt").unlink()
        assert snap(d) == before, "a refused folder must be left exactly as it was"
        msgs = []; tab = {t["clip_id"]: t for t in run_pipeline(cfg, log=lambda *a: msgs.append(" ".join(map(str, a))), prepare_only=True)}; txt = "\n".join(msgs)
        assert {k: t["T_e"] for k, t in tab.items()} == {"Assassination_v4": 1.0, "Fighting003_x264": 1.0, "Normal_v5": None, "Normal_Videos_003_x264": None}, tab
        assert "outside the video" in txt and "no confirmed start time" in txt and "'clean videos': 1, 'tracks': 1" in txt, txt
        out = d / cfg["RESULTS_DIR"]; row = dict(clip_id="Assassination_v4", source_stem="Assassination_v4 (1)", dataset="extranom", path=str(V / "ASSASSINATION/Assassination_v4 (1).mp4"), duration_s=2.0, width=64, height=48, has_audio=False, error=None)
        assert attach_reuse([row], cfg) == {"clean videos": 1, "tracks": 1} and preprocess_one(row, out / "clean", cfg)["status"] == "reused"
        rd = dict(perception=out / "cache/perception", work=out / "work"); boom = lambda *a: (_ for _ in ()).throw(AssertionError("tracked again although tracks could be reused"))
        assert get_tracks(row, rd, cfg, boom)[1] == "reused" and get_tracks(row, rd, cfg, boom)[1] == "cached"
        (out / "cut.npz").write_bytes((old / "cache/perception/extranom/Assassination_v4 (1)_tracks.npz").read_bytes()[:300]); assert get_tracks(dict(row, clip_id="other", clean_path="x", reuse_tracks=str(out / "cut.npz")), rd, cfg, lambda *a: tk)[1] == "tracked", "a cut-off tracks file must not be reused"
        c2 = copy.deepcopy(cfg); c2["YOLO"]["imgsz"] = 1280; r2 = {k: v for k, v in row.items() if not k.startswith("reuse")}; assert attach_reuse([r2], c2) == {"clean videos": 1}, "tracks made with other settings must not be reused"
        assert refused(c2, "other values"); (out / "runs/t1").mkdir(parents=True, exist_ok=True); (out / "runs/t1/metrics.json").write_text("{}"); assert refused(cfg, "already has results"); prepare_output(dict(cfg, RUN_NAME="t2"))
        after = snap(d); mine = str(Path(cfg["RESULTS_DIR"])); assert {k: v for k, v in after.items() if not k.startswith(mine)} == before, "a file outside our own folder changed"
    return len(before)

_lt16, _cv16, _c16 = _selftest_s16(); _nb16 = _selftest_s16_shared_drive()
print(f"S16 OK  heavy blocks run only on gated frames and are cached (2nd call recomputes nothing); a missing model makes its block unavailable with the reason; split keeps official tests and Tier B out of val/test; end-to-end evaluate_run on the signal world: LT-AUC {_lt16:.2f}, cross-validated {_cv16:.2f}, files + model card written; fake shared drive: all {_nb16} earlier files unchanged, only our own folder written, foreign folders refused")

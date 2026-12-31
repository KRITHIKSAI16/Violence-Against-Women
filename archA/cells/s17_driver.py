# %% [markdown]
# ## S17. The run: one object, one method per stage (each caches to Drive and resumes)
#
# **BEFORE RUNNING THIS CELL: NOTHING TO CHANGE. IT ONLY DEFINES `Run` AND SELF-TESTS THE WHOLE CHAIN ON A SYNTHETIC WORLD WRITTEN TO A TEMP FOLDER. THE REAL RUN IS S18 (CELL BY CELL, SO YOU CAN TUNE BETWEEN STAGES).**
# *Why:* the pieces of S2-S16 are only a result once they are chained on the real footage in the right order, and each stage's output must be inspectable. `Run` holds the state (manifest, tables, tokens, states, sparse codes, records, discovery, readout, pipeline) and every `stage_*` method reads from Drive when its cache is current (same config hash for the sections it depends on) and otherwise computes and saves.
# **Order and what each stage is allowed to see:** audit (no model) -> perception and tokens (🔴 GPU, per video, resumable) -> centring (train priors) -> trunk (label-free: stage 1 predictor, states, stage 2 dictionary) -> **gate** (distils the trunk's surprise; the learned gate then replaces the stand-in, centring is redone and the trunk retrained once) -> records and **discovery** (the first place onset labels are read; on train videos only, split by camera into discovery and confirmation) -> readout A (train / val) -> calibration, guard, **alert threshold from the false-alarm budget** -> baselines -> explanations and their six tests -> **final test (touched once)**.
# Test videos are never used before `stage_test`; that method refuses to run twice unless `force=True`, so tuning on the test set cannot happen by accident.

# %%
SPLIT_TRAIN, SPLIT_VAL, SPLIT_TEST = "train", "val", "test"

def _json_default(o):
    if isinstance(o, (np.floating, np.integer)): return o.item()
    if isinstance(o, np.ndarray): return o.tolist()
    if isinstance(o, (set, tuple)): return list(o)
    if isinstance(o, Path): return str(o)
    return str(o)

def dump_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f: json.dump(obj, f, indent=1, default=_json_default)

def _stable_parity(x): return int(hashlib.md5(str(x).encode()).hexdigest(), 16) % 2        # python's hash() changes between processes; splits must not

class Run:
    """State and stages of architecture A. `Run(cfg).stage_audit(); .stage_perception(); ...` (see S18). `source_root` = folder with the dataset folders (default DRIVE_ROOT/DATA_DIR)."""
    def __init__(self, cfg, source_root=None, results_root=None, log=print):
        validate_config(cfg); self.cfg, self.log = cfg, log; self.root = Path(results_root or (Path(cfg["DRIVE_ROOT"]) / cfg["RESULTS_DIR"] / f"arch{cfg['ARCH']}" / cfg["RUN_NAME"])); self.root.mkdir(parents=True, exist_ok=True)
        self.src = Path(source_root or (Path(cfg["DRIVE_ROOT"]) / cfg["DATA_DIR"])); self.df = None; self.enc = None; self.tabs, self.hand, self.style = {}, {}, {}; self.store = None; self.states = {}; self.codes = {}; self.recs = {}
        self.gen = 0; self.sae = None; self.pred = None; self.encm = None; self.gate = None; self.disc = None; self.report = {}; self.test_touched = False; self.pipe = None; self.readouts = {}; self.cfg_hash = config_hash(cfg); self.hist = {}; self.test_sets = None; self.explain_cards = []; self.faith = {}
        dump_json(self.root / "config.json", cfg); log(f"[run] {cfg['RUN_NAME']} (arch {cfg['ARCH']}) -> {self.root} | config hash {self.cfg_hash}")
    # ---------- helpers ----------
    def p(self, *a): return self.root.joinpath(*a)
    def ids(self, split): return [v for v in self.df[self.df.split == split].video_id if v in self.store.paths] if self.store is not None else list(self.df[self.df.split == split].video_id)
    def _row(self, vid): return self.df.set_index("video_id").loc[vid]
    def save_report(self, key, obj): self.report[key] = obj; dump_json(self.p("report.json"), self.report); dump_json(self.p("stages", f"{key}.json"), obj)       # one file per stage output, plus the aggregate
    def save_hist(self, key, hist): self.hist[key] = hist; dump_json(self.p("histories.json"), self.hist)
    # ---------- S3: audit ----------
    def stage_audit(self):
        """Manifest, splits, onsets, duplicates, resolution; the VIRAT recommendation if Normal is thin. Nothing here touches a model."""
        cfg = self.cfg; res = Path(cfg["DRIVE_ROOT"]) / cfg["RESULTS_DIR"]; test_names = []
        for pth in (self.src / "ucf_crime" / cfg["UCF_TEST_LIST"], self.src / cfg["UCF_TEST_LIST"]):
            if pth.exists(): test_names = [Path(l.split()[0]).name for l in pth.read_text(encoding="utf-8").splitlines() if l.strip()]; break
        hp = res / cfg["HOLDOUT_LIST"]
        if hp.exists(): hold = [l.strip() for l in hp.read_text(encoding="utf-8").splitlines() if l.strip()]
        else:                                                                                           # no list given: a fixed, seeded 15% of the ExtrAnom clips, written down so it never changes
            ex = sorted(r[1] for r in scan_videos(cfg, self.src) if r[0] == "extranom"); rng = np.random.RandomState(cfg["SEEDS"][0]); ex = [Path(p_).name.split(".")[0] for p_ in ex]; hold = sorted(rng.choice(ex, size=max(int(round(0.15 * len(ex))), 1), replace=False).tolist()) if ex else []
            hp.parent.mkdir(parents=True, exist_ok=True); hp.write_text("\n".join(hold), encoding="utf-8"); self.log(f"[audit] WARNING: {cfg['HOLDOUT_LIST']} did not exist: wrote a seeded 15% ExtrAnom holdout ({len(hold)} clips) to {hp}. Replace it with the team's list BEFORE the first training run.")
        if not test_names: self.log(f"[audit] WARNING: UCF test list {cfg['UCF_TEST_LIST']} not found: UCF videos get a grouped random train/val split and NO official test set.")
        df = build_manifest(cfg, self.src, test_names=test_names, holdout_ids=hold, results_root=self.root); df, split_confirm = maybe_split_confirm(df, self.cfg, self.cfg["SEEDS"][0]); self.df = df; check_no_leakage(df); a = audit_manifest(df, self.cfg); df.to_csv(self.p("manifest.csv"), index=False); self.save_report("audit", a)
        self.log(f"[audit] {len(df)} videos | splits {df.split.value_counts().to_dict()} | Tier A onsets {int(((df.onset_tier == 'A')).sum())}, Tier B {int(((df.onset_tier == 'B')).sum())}"); return a
    # ---------- S5-S7: per-video perception + tokens (resumable) ----------
    def _perceive_one(self, row, enc):
        cfg = self.cfg; synth = str(row.path).endswith(".synth.npz"); tr = track_video_fake(load_synth(row.path)) if synth else track_video_yolo(row.path, cfg)
        tab = build_step_table(tr, cfg); frames = read_frames(row.path, cfg); passed = (tab["pid"] >= 0).sum(1) >= cfg["GATE"]["standin_min_tracks"]
        sh = extract_token_shard(frames, tab, tr, cfg, enc, step_mask=passed); sh["passed"] = passed; sh["gate"] = standin_gate_scores(sh["pid"], cfg["GATE"]["standin_min_tracks"]); sty = video_style_features(frames)
        d = {f"s_{k}": np.asarray(v) for k, v in sh.items()}; d.update({f"t_{k}": np.asarray(v) for k, v in tab.items() if isinstance(v, (np.ndarray, float, int, np.floating))}); d["style"] = sty; return d
    def stage_perception(self, limit=None):
        """🔴 GPU on real footage. Tracks, step tables, window tokens (causal), stand-in gate. One npz per video under tokens/; a dropped session resumes at the next missing video."""
        cfg = self.cfg; h = config_hash(cfg, ["FPS_EDGE", "STEP_S", "WINDOW_S", "MAX_PEOPLE", "PAIRS_KEPT", "ENCODER", "STITCH", "EDGE_MAX_SIDE"]); self.enc = self.enc or make_encoder(cfg); self.h_tok = h; t0 = time.time(); done = 0; todo = list(self.df.itertuples())[: limit]
        for i, row in enumerate(todo):
            path = self.p("tokens", f"{row.video_id}.npz")
            if not npz_up_to_date(path, h):
                try: save_npz_dict(path, self._perceive_one(row, self.enc), h); done += 1
                except Exception as e: self.log(f"[perception] SKIPPED {row.video_id}: {type(e).__name__}: {e}"); continue
            if (i + 1) % 25 == 0: self.log(f"[perception] {i + 1}/{len(todo)} ({done} new) {time.time() - t0:.0f}s")
        self.raw_paths = {r.video_id: str(self.p("tokens", f"{r.video_id}.npz")) for r in todo if Path(self.p("tokens", f"{r.video_id}.npz")).exists()}; self._load_tables(); self.log(f"[perception] {len(self.raw_paths)} videos tokenised ({done} new this session)")
    def _load_tables(self):
        for v, p in self.raw_paths.items():
            if v in self.tabs: continue
            z = load_npz_dict(p); self.tabs[v] = {k[2:]: z[k] for k in z if k.startswith("t_")}; self.style[v] = z["style"]; self.hand[v] = hand_features(self.tabs[v], self.cfg)
    # ---------- S7: centring ----------
    def stage_centre(self, passed_override=None):
        """Causal centring with train-video priors per (dataset, resolution). passed_override: dict video -> bool[S] (the learned gate). Writes centred shards under centred_g<gen>/ and builds the ShardStore."""
        cfg = self.cfg; raws = {}
        for v, p in self.raw_paths.items():
            z = load_npz_dict(p); sh = {k[2:]: z[k] for k in z if k.startswith("s_")}
            if passed_override is not None and v in passed_override: sh["passed"] = sh["passed"] & passed_override[v]
            raws[v] = sh
        info = self.df.set_index("video_id"); tr_ids = [v for v in raws if info.loc[v, "split"] == SPLIT_TRAIN]; key = lambda v: (info.loc[v, "dataset"], int(info.loc[v, "res_bucket"]))
        pri = fit_priors([raws[v] for v in tr_ids], [key(v) for v in tr_ids]) if cfg["CENTRING"]["use_prior"] else {}; paths = {}
        for v, sh in raws.items():
            c = centre_shard(sh, cfg, pri.get(key(v))); c["pmask"] = (sh["pid"] >= 0) & sh["passed"][:, None]; path = self.p(f"centred_g{self.gen}", f"{v}.npz"); save_npz_dict(path, {k: np.asarray(x) for k, x in c.items()}, self.cfg_hash); paths[v] = str(path)
        self.store = ShardStore(paths=paths, cache=cfg.get("SHARD_CACHE", 64)); self.priors = pri; n_steps = sum(int(load_npz_dict(p)["passed"].sum()) for p in list(paths.values())[:50]); self.log(f"[centre] gen {self.gen}: {len(paths)} videos centred; passed steps in the first 50: {n_steps}")
        # style probe: can clip-level centred tokens tell the datasets apart? (the shortcut check)
        X, y, g = [], [], []
        for v in raws:
            f = clip_style_features(self.store.get(v))
            if f is not None: X.append(f); y.append(str(info.loc[v, "dataset"]) + "_" + str(info.loc[v, "res_bucket"])); g.append(info.loc[v, "dup_group"])
        if len(set(y)) >= 2 and len(X) >= 12:
            try: self.save_report(f"style_probe_g{self.gen}", style_probe(np.array(X), np.array(y), np.array(g))); self.log(f"[centre] style probe (dataset + resolution from centred tokens): {self.report[f'style_probe_g{self.gen}']}")
            except Exception as e: self.log(f"[centre] style probe skipped: {e}")
    # ---------- S8, S11: trunk ----------
    def stage_trunk(self, overrides=None, sae_overrides=None):
        """Label-free. Stage 1 (predictor, checkpointed), states for every video, stage 2 (sparse dictionary, checkpointed), codes. Returns the stage-1 report (must beat copy-last and camera-average, else stop and look)."""
        cfg = self.cfg; tr_ids, va_ids = self.ids(SPLIT_TRAIN), self.ids(SPLIT_VAL) or self.ids(SPLIT_TRAIN)[-max(len(self.ids(SPLIT_TRAIN)) // 10, 1):]
        self.encm, self.pred, rep = stage1_latent(self.store, tr_ids, va_ids, cfg, ckpt=str(self.p(f"stage1_g{self.gen}.pt")), log=self.log, overrides=overrides); self.save_report(f"stage1_g{self.gen}", {k: v for k, v in rep.items() if k != "history"}); self.save_hist(f"stage1_g{self.gen}", rep["history"])
        self.encm.eval(); self.pred.eval(); self.states = {}
        for v in self.store.ids():
            st = encode_video_states(self.encm, self.pred, self.store.get(v), cfg); self.states[v] = {k: st[k] for k in ("h", "e", "u", "eperson", "valid")}
        self.sae, hh = stage2_sae(self.states, tr_ids, cfg, ckpt=str(self.p(f"sae_g{self.gen}.pt")), log=self.log, overrides=sae_overrides); self.save_report(f"sae_g{self.gen}", hh)
        self.codes = {}
        for v, st in self.states.items(): i, val, err = sae_codes(self.sae, st["h"], st["valid"]); self.codes[v] = (i, val, err)
        if not rep["beats_trivial"]: self.log("[trunk] WARNING: the predictor does not beat both trivial predictors; the states are not trustworthy yet (S8 note).")
        return rep
    # ---------- S12: gate ----------
    def stage_gate(self):
        """Distil the trunk's surprise into the tiny gate on train videos, choose its threshold for the onset-recall floor on train+val Tier A onsets, apply to all videos, then redo centring + trunk once on the gated steps."""
        cfg = self.cfg; tr_ids, va_ids = self.ids(SPLIT_TRAIN), self.ids(SPLIT_VAL); gate, rep = train_gate(self.tabs, self.states, tr_ids, va_ids or None, cfg, log=self.log); self.gate = gate; info = self.df.set_index("video_id")
        score = {v: gate_scores_for(gate, self.tabs[v])[0] for v in self.tabs}; use = [v for v in tr_ids + va_ids]
        gr = gate_report({v: score[v] for v in use}, {v: self.tabs[v]["times"] for v in use}, {v: info.loc[v, "onset_s"] for v in use}, {v: info.loc[v, "onset_tier"] for v in use}, cfg); rep.update(gr); self.save_report("gate", rep)
        self.log(f"[gate] params {rep['params']} | threshold {gr['threshold']:.3f} | onset recall {gr['onset_recall']:.2f} (floor {cfg['GATE']['recall_floor']}) | triggered share {gr['triggered_share']:.2f} | passed after pad+audit {gr['passed_share']:.2f}")
        if gr["onset_recall"] < cfg["GATE"]["recall_floor"]: self.log("[gate] WARNING: onset recall is below the floor even at the lowest threshold: the gate would hide onsets; keep the stand-in gate (S12 note).")
        elif cfg["RUN"].get("gate_rerun", True):
            rng = np.random.RandomState(0); self.gate_passed = {v: gate_segments(score[v], gr["threshold"], cfg, rng)[0] for v in score}; self.gen += 1; self.stage_centre(self.gate_passed); self.stage_trunk()
        return rep
    # ---------- records ----------
    def make_records(self):
        info = self.df.set_index("video_id"); self.recs = {}
        for v in self.store.ids():
            r = info.loc[v]; sh = self.store.get(v); i, val, _ = self.codes[v]; on = float(r.onset_s) if (bool(r.is_positive) and np.isfinite(r.onset_s)) else None; hf = self.hand[v]
            self.recs[v] = dict(video_id=v, dataset=r.dataset, res_bucket=int(r.res_bucket), category=r.category, is_pos=bool(r.is_positive), onset=on, tier=(r.onset_tier if on is not None else "none"), times=sh["times"].astype(np.float64), valid=self.states[v]["valid"], idx=i, val=val,
                                duration_s=float(r.duration_s), camera=r.camera_id, split=r.split, style=dict(brightness=float(self.style[v][0]), motion=float(np.mean(hf["mean_speed"])), height=float(r.height)), dup_group=r.dup_group)
        return self.recs
    def _disc_conf(self):
        """Train videos only, split by camera / dup group parity: discovery vs confirmation (the replication step). Positives without onset are dropped (unknown, not controls)."""
        tr = [r for r in self.recs.values() if r["split"] == SPLIT_TRAIN and not (r["is_pos"] and r["onset"] is None)]; conf_split = [r for r in self.recs.values() if r["split"] == "confirm" and not (r["is_pos"] and r["onset"] is None)]
        d = [r for r in tr if (_stable_parity(r["dup_group"]) == 0)]; c = [r for r in tr if (_stable_parity(r["dup_group"]) == 1)] + conf_split; return d, c
    # ---------- S13: discovery ----------
    def stage_discovery(self):
        """Offline, train videos only. Prevalence filter, per-lead-bin test with matched controls, shuffled-onset control, replication, style residual, FDR. Writes feature cards + the naming sheet."""
        cfg = self.cfg; self.make_records(); d, c = self._disc_conf(); self.disc = out = discover(d, c, cfg, cfg["SAE"]["features"], seed=cfg["SEEDS"][0], log=self.log); F = out["F_star"]
        if not F and cfg["SMOKE"] and cfg["RUN"].get("smoke_force_features", 0):
            cnt = collections.Counter(int(f) for r in d for f in r["idx"][r["valid"]].ravel()); F = [f for f, _ in cnt.most_common(cfg["RUN"]["smoke_force_features"])]; out["F_star"] = F; out["cards"] = [dict(feature=f, name=None, earliest_lead_s=float("nan"), reliability=float("nan"), probes={}) for f in F]
            self.log("[discovery] SMOKE ONLY: nothing survived, so the most frequent features are used to exercise the later stages. This is plumbing, never a result.")
        self.F_star = F; self.log(f"[discovery] funnel {out['funnel']} | survivors {len(F)}")
        if not F: self.log("[discovery] NO FEATURE SURVIVED. That is a finding about this data, not a bug: report it, do not lower the thresholds until something appears."); self.save_report("discovery", dict(funnel=out["funnel"], n_survivors=0)); return out
        examples = {c_["feature"]: top_segments(self.recs.values(), c_["feature"]) for c_ in out["cards"]}; naming_sheet(out["cards"], examples, str(self.p("naming_sheet.csv"))); self.cards = out["cards"]
        self.motifs = find_motifs([r for r in d], F, cfg["SAE"]["features"], cfg, seed=cfg["SEEDS"][0]) if cfg["RUN"].get("discovery", True) else None
        self.save_report("discovery", dict(funnel=out["funnel"], n_survivors=len(F), F_star=F, negative_control_pass=out["negative_control_count"], cards=out["cards"])); self.log(f"[discovery] naming sheet -> {self.p('naming_sheet.csv')} (two people name each feature BEFORE seeing statistics)"); return out
    # ---------- S14: readout ----------
    def _readout_arrays(self, ids):
        col = {int(f): j for j, f in enumerate(self.F_star)}; J = len(col); A, e, u, y = {}, {}, {}, {}
        for v in ids:
            r = self.recs[v]; i, val, _ = self.codes[v]; A[v] = codes_to_dense(i, val, col, J); e[v] = self.states[v]["e"]; u[v] = self.states[v]["u"]; y[v] = step_labels(r, self.cfg)
        return A, e, u, y
    def stage_readout(self, overrides=None, seeds=None):
        """Additive readout (and the black-box GRU for comparison) on the discovered features. Train on the gated steps of train videos, early stop on val. Tier B rows weigh `tierB_weight`; categories are balanced."""
        cfg = self.cfg; R = cfg["READOUT"]; tr, va = self.ids(SPLIT_TRAIN), self.ids(SPLIT_VAL); seeds = seeds or cfg["SEEDS"]; self.tr_ids, self.va_ids = tr, va
        cw = dict(zip(tr, category_weights([self.recs[v]["category"] for v in tr], R["category_weights"]))); w = {v: float(cw[v]) * (R["tierB_weight"] if self.recs[v]["tier"] == "B" else 1.0) for v in tr}
        A, e, u, y = self._readout_arrays(tr + va); self.rd_tr = ReadoutData([self.recs[v] for v in tr], A, e, u, cfg, y, w); self.rd_va = ReadoutData([self.recs[v] for v in va], A, e, u, cfg, y, {v: 1.0 for v in va}); self.A_by = A
        normals = self.rd_tr.A[(self.rd_tr.m.sum(1) > 0) & (self.rd_tr.y.sum(1) == 0)]; self.readouts = {}
        for s in seeds:
            self.readouts[s], hist = train_readout(self.rd_tr, self.rd_va, cfg, seed=s, ckpt=str(self.p(f"readout_g{self.gen}_s{s}.pt")), log=self.log, overrides=overrides, normal_pool=normals.numpy() if len(normals) else None)
            if s == seeds[0]: self.save_hist(f"readout_g{self.gen}", hist)
        self.gru, _ = train_readout(self.rd_tr, self.rd_va, cfg, kind="gru", seed=seeds[0], ckpt=str(self.p(f"gru_g{self.gen}.pt")), log=self.log)
        z = readout_logits(self.readouts[seeds[0]], self.rd_va).numpy(); T = fit_temperatures(z, self.rd_va.y.numpy(), self.rd_va.m.numpy()); self.temps = T
        hv = torch.tensor(np.concatenate([self.states[v]["h"][self.states[v]["valid"]] for v in tr])).to(DEVICE); hn = [self.states[v]["h"][self.states[v]["valid"]] for v in va if self.recs[v]["category"] == "Normal"]
        guard = Guard(cfg["GUARD"]["knn"], cfg["GUARD"]["raise_per_unit"]).fit(hv); guard = guard.calibrate(torch.tensor(np.concatenate(hn)).to(DEVICE), self.sae) if hn else guard
        self.pipe = RiskPipeline(cfg, self.encm, self.pred, self.sae, self.F_star, self.readouts[seeds[0]], temps=T, guard=guard); self.save_report("readout", dict(temperatures=T, n_train_rows=self.rd_tr.n, n_val_rows=self.rd_va.n)); self.log(f"[readout] temperatures per horizon {np.round(T, 3).tolist()}"); return self.pipe
    # ---------- evaluation helpers ----------
    def eval_records(self, ids, pipe=None, horizon=None):
        pipe = pipe or self.pipe; recs = [self.recs[v] for v in ids]; return make_eval_records(recs, pipe, {v: self.store.get(v) for v in ids}, self.cfg, horizon)
    def stage_threshold(self):
        """The alert threshold: lowest tau whose false alarms per hour on VALIDATION Normal footage stay within ALERT.FAR_PER_HOUR_BUDGET. Refuses to run with an empty budget."""
        budget = require_far_budget(self.cfg); self.val_eval = self.eval_records(self.va_ids); self.tau, op = choose_tau_for_far(self.val_eval, self.cfg, budget); self.save_report("threshold", dict(tau=self.tau, budget=budget, val_operating_point=op)); self.log(f"[threshold] tau {self.tau:.3f} at {op['far_per_hour']:.2f} false alarms/h on validation Normal ({op['n_neg_hours']:.2f} h); validation recall {op['recall']:.2f}, mean lead {op['mtta']:.1f}s"); return self.tau
    # ---------- baselines ----------
    def baseline_records(self, ids):
        """Every baseline under the same protocol: style-only (clip logistic regression on brightness/contrast/noise/size), length-only, Algorithm 1, hand-feature GBM, black-box GRU on the same features."""
        cfg = self.cfg; tr, out = self.tr_ids, {}; recs = [self.recs[v] for v in ids]
        ylab = lambda vv: np.array([int(self.recs[v]["is_pos"]) for v in vv]); Xs = lambda vv: np.stack([self.style[v] for v in vv]); Xl = lambda vv: np.array([[math.log(self.recs[v]["duration_s"])] for v in vv])
        if len(set(ylab(tr))) > 1:
            out["style_only"] = clip_score_records(recs, fit_clip_baseline(Xs(tr), ylab(tr), Xs(ids))); out["length_only"] = clip_score_records(recs, fit_clip_baseline(Xl(tr), ylab(tr), Xl(ids)))
        out["algorithm1"] = []
        for r in recs:
            sc, _ = alg1_series(self.tabs[r["video_id"]], cfg); r2 = dict(r); r2["risk"] = np.where(self.states[r["video_id"]]["valid"], sc, 0.0); r2["hours"] = r["duration_s"] / 3600.0; out["algorithm1"].append(r2)
        Xh = {v: hand_matrix(self.hand[v]) for v in self.tabs}; Yh = {v: step_labels(self.recs[v], cfg) for v in self.recs}; out["hand_gbm"] = [dict(r, hours=r["duration_s"] / 3600.0) for r in step_baseline_records(recs, Xh, Yh, tr, "gbm")]
        zr = []
        for r in recs:
            v = r["video_id"]; n = len(r["times"]); rd = ReadoutData([r], self.A_by_all, {v: self.states[v]["e"]}, {v: self.states[v]["u"]}, cfg); risk = np.zeros(n)
            if rd.n: z = readout_logits(self.gru, rd); risk[r["valid"]] = risks_from_logits(z, torch.tensor(self.temps, dtype=torch.float32)).numpy().max(1)
            zr.append(dict(r, risk=risk, hours=r["duration_s"] / 3600.0))
        out["blackbox_gru"] = zr; return out
    # ---------- the final test (touched once) ----------
    def stage_test(self, force=False):
        """Test videos: Lead-Time AUC (Tier A and Tier B separately, with bootstrap CIs), operating point at the validation threshold, every baseline under the same protocol, women slices. REFUSES to run twice unless force=True."""
        if self.test_touched and not force: raise RuntimeError("the test set was already used in this run; tuning on it is not allowed (pass force=True only to REPRODUCE a number)")
        self.test_touched = True; cfg = self.cfg; ids = [v for v in self.recs if self.recs[v]["split"] == SPLIT_TEST and v in self.store]; self.A_by_all = self._readout_arrays(list(self.recs))[0]; res = {}
        te = self.eval_records(ids); bl = self.baseline_records(ids); sets = dict(model=te, **bl)
        for name, rr in sets.items():
            res[name] = {t: lt_metrics(rr, cfg, tier=t) for t in ("A", "B")}
            if hasattr(self, "tau"): res[name]["operating_point_A"] = operating_point(rr, cfg, self.tau, tier="A")
        res["model"]["lt_auc_ci_A"] = bootstrap_metric(lambda rr: lt_metrics(rr, cfg, "A")["lt_auc"], te, B=cfg["EVAL"]["BOOTSTRAP"])
        for fa in cfg["EVAL"]["FAR_TARGET_RECALL"]: res["model"][f"recall_at_far_{fa}"] = recall_at_far(te, cfg, fa)
        slices = {}
        for ds, cats in cfg["WOMEN_SLICES"].items():
            for c in cats:
                sub = [r for r in te if r["dataset"] == ds and r["category"] == c] + [r for r in te if not r["is_pos"]]
                if sum(r["is_pos"] for r in sub) >= 1: slices[f"{ds}/{c}"] = dict(lt_metrics(sub, cfg, "A"), n_pos_all_tiers=int(sum(r["is_pos"] for r in sub)))
        self.test_sets = sets; self.test_ids = ids; res["women_slices"] = slices; res["note"] = "slices are report slices by crime category; gender is never an input. Small counts: read with the intervals, not the point values."; self.save_report("test", res); self.log(f"[test] model LT-AUC (Tier A) {res['model']['A'].get('lt_auc', float('nan')):.3f} vs "
            + ", ".join(f"{k} {res[k]['A'].get('lt_auc', float('nan')):.3f}" for k in bl)); return res
    # ---------- S15: explanations ----------
    def stage_explain(self, max_cards=100):
        """Cards for the test alerts and the six tests (deletion on validation positives; randomisation; seed stability; person test; coverage; human sheet)."""
        cfg = self.cfg; names = load_names(str(self.p("naming_sheet.csv"))); tr_sub = [self.recs[v] for v in self.tr_ids[:200]]; bank = bank_from_pipeline(self.pipe, tr_sub, {r["video_id"]: self.store.get(r["video_id"]) for r in tr_sub}, cfg)
        ids = [v for v in self.recs if self.recs[v]["split"] == SPLIT_TEST and v in self.store]; cards, alerts = [], []
        for v in ids:
            sh = self.store.get(v); o = self.pipe.run(sh); s = self.pipe.alert_series(o); ev = alert_events(s, self.recs[v]["times"], self.tau, cfg["ALERT"]["K"], cfg["ALERT"]["N"], cfg["ALERT"]["cooldown_s"])
            for t in ev[:2]:
                alerts.append((v, t))
                if len(cards) < max_cards: cards.append(explain_step(self.pipe, o, sh, t, cfg, names=names, cards=getattr(self, "cards", None), bank=bank, tau=self.tau, video_id=v))
        dump_json(self.p("cards.json"), cards)
        pos = np.where((self.rd_va.y[:, 1] > 0.5).numpy())[0]; W = self.rd_va.window(torch.as_tensor(pos)) if len(pos) else None; rep = {}
        if W is not None and len(pos) >= 5:
            di = deletion_insertion(self.pipe.readout, W, self.rd_va.e[pos], self.rd_va.u[pos], 1, temps=self.pipe.temps); rz = randomisation_check(self.pipe.readout, W, self.rd_va.e[pos], self.rd_va.u[pos]); st = stability_across_seeds(list(self.readouts.values()), W, self.rd_va.e[pos], self.rd_va.u[pos])
            pt = person_test(self.pipe, {v: self.store.get(v) for v in ids}, alerts[:60], cfg); rep = faithfulness_report(di, rz, st, pt, coverage_share(cards)); human_check_sheet(cards, str(self.p("human_check.csv")), cfg["EXPLAIN"]["n_human_check"])
        self.explain_cards, self.faith = cards, rep; self.save_report("faithfulness", rep); self.log(f"[explain] {len(cards)} cards -> {self.p('cards.json')}; faithfulness: " + (str({k: v.get("passed", v) if isinstance(v, dict) else v for k, v in rep.items()}) if rep else "not enough validation positives")); return cards, rep

    # ---------- S17b: results, figures, tables, HTML report ----------
    def video_series(self, v):
        """Series of one video for the report (cached): R2 / R5 / R10, the alert series (max over horizons minus the guard raise), surprise, latent speed, guard score."""
        cache = self.__dict__.setdefault("_vs", {})
        if v not in cache:
            sh = self.store.get(v); o = self.pipe.run(sh); a = self.pipe.alert_series(o); ok = o["valid"]
            cache[v] = dict(time_s=sh["times"], valid=ok, lines=[(f"R{h}", o["risk"][:, i]) for i, h in enumerate(self.cfg["READOUT"]["horizons_s"])], alert_series=np.where(ok, a, 0.0), extra=dict(surprise=o["e"], latent_speed=o["u"], guard=o["g"]), split=self._row(v).split, record=self.recs[v], risk_h=o["risk"])
        return cache[v]
    def stage_report(self, title=None):
        """Everything a paper needs, from the single test pass: tables, figures, per-video folders, report.html. Call after stage_test and stage_explain."""
        if self.test_sets is None: raise RuntimeError("run stage_test (and stage_explain) first: the report presents the single test pass")
        cfg = self.cfg; names = load_names(str(self.p("naming_sheet.csv"))); disc = dict(self.disc or {}); disc["cards"] = [dict(c, name=names.get(int(c["feature"]))) for c in (disc.get("cards") or [])]; ids = [v for sp in cfg["REPORT"]["per_video_splits"] for v in self.ids(sp)]
        P, Y, Mk = [], [], []
        for v in self.test_ids:
            s_ = self.video_series(v); y, m = step_labels(self.recs[v], cfg); ok = s_["valid"]; P.append(s_["risk_h"][ok]); Y.append(y[ok]); Mk.append(m[ok])
        step = dict(horizons=cfg["READOUT"]["horizons_s"], p=np.concatenate(P) if P else np.zeros((0, 3)), y=np.concatenate(Y) if Y else np.zeros((0, 3)), m=np.concatenate(Mk) if Mk else np.zeros((0, 3)))
        synth = bool(cfg["SMOKE"]) or any(str(p_).endswith(".synth.npz") for p_ in self.df.path)
        ctx = dict(arch="A", run_name=cfg["RUN_NAME"], cfg=cfg, out_dir=str(self.p("overall")), pv_dir=str(self.p("per_video")), synthetic=synth, test_sets=self.test_sets, K=cfg["ALERT"]["K"], N=cfg["ALERT"]["N"], cooldown=cfg["ALERT"]["cooldown_s"], tau=self.tau, val_model=self.val_eval, tiers=["A", "B"], step=step,
                   cards=self.explain_cards, faith=self.faith, discovery=disc, histories=self.hist, audit=self.report.get("audit"), video_ids=ids, video_series=self.video_series, title=title or f"VAW Phase II, architecture A: results ({cfg['RUN_NAME']})", config_hash=self.cfg_hash, git=git_short(),
                   notes=["Test videos were used once, after all tuning; the alert threshold comes from the false-alarm budget on validation Normal footage.", "Tier A onsets are human / dataset times; Tier B are pseudo onsets (a language model and a change point, never this model's own surprise)."])
        self.reporter = Reporter(ctx, log=self.log); return self.reporter.run()

def _selftest_s17():
    import tempfile
    cfg = apply_smoke(CONFIG); d = Path(tempfile.mkdtemp()); cfg["DRIVE_ROOT"] = str(d); cfg["RUN_NAME"] = "t"; cfg["ALERT"]["FAR_PER_HOUR_BUDGET"] = 20.0; cfg["RUN"].update(smoke_force_features=6, gate_rerun=True)
    cfg["TRAIN"].update(epochs=2, steps_per_epoch=8, patience=2); cfg["DISCOVERY"]["bootstrap"] = 60; cfg["EVAL"]["BOOTSTRAP"] = 30; cfg["EXPLAIN"]["n_human_check"] = 4; cfg["GATE"]["epochs"] = 6
    worlds = make_world(36, seed=77, min_s=18, max_s=26); root = Path(cfg["DRIVE_ROOT"]) / cfg["DATA_DIR"]; write_world(worlds, root); lab = Path(cfg["DRIVE_ROOT"]) / cfg["RESULTS_DIR"] / "labels"; lab.mkdir(parents=True, exist_ok=True); shutil.copy2(root / "labels" / "extranom_T.csv", lab / "extranom_T.csv")
    exw = [w["video_id"] for w in worlds if w["dataset"] == "extranom"]; (Path(cfg["DRIVE_ROOT"]) / cfg["RESULTS_DIR"] / cfg["HOLDOUT_LIST"]).write_text("\n".join(exw[:6]), encoding="utf-8")          # a test split with both positives and negatives
    R = Run(cfg, log=print)
    R.stage_audit(); assert len(R.df) == 36 and set(R.df.split) >= {"train", "val", "test"}, R.df.split.value_counts()
    R.stage_perception(); n_tok = len(R.raw_paths); assert n_tok == 36; t0 = time.time(); R.stage_perception(); assert time.time() - t0 < 30, "a second call must reuse every cached video"
    R.stage_centre(); R.stage_trunk(); R.stage_gate(); assert R.gen in (0, 1) and R.sae is not None
    out = R.stage_discovery(); assert R.F_star, "smoke forces features so that the later stages run"; assert Path(R.p("naming_sheet.csv")).exists()
    R.stage_readout(seeds=[0, 1]); assert R.pipe is not None and len(R.readouts) == 2
    cfg_nb = copy.deepcopy(cfg); R.cfg["ALERT"]["FAR_PER_HOUR_BUDGET"] = None
    try: R.stage_threshold(); raise AssertionError("an empty budget must be refused")
    except ValueError: pass
    R.cfg["ALERT"]["FAR_PER_HOUR_BUDGET"] = 20.0; tau = R.stage_threshold(); assert np.isfinite(tau)
    res = R.stage_test(); assert "model" in res and "style_only" in res and "algorithm1" in res and "hand_gbm" in res and "blackbox_gru" in res and "A" in res["model"]
    try: R.stage_test(); raise AssertionError("the test set may only be touched once")
    except RuntimeError: pass
    R.stage_test(force=True); cards, rep = R.stage_explain(max_cards=5); assert Path(R.p("report.json")).exists() and Path(R.p("cards.json")).exists()
    global _S17_RUN; _S17_RUN = R                                                                  # S17b's self-test builds the report from this run
    # resume: a new Run object on the same folder reuses the cached tokens and checkpoints
    R2 = Run(cfg, log=lambda *_: None); R2.stage_audit(); t0 = time.time(); R2.stage_perception(); assert time.time() - t0 < 30 and len(R2.raw_paths) == 36
    print("S17 self-test ok: audit, perception (cached), centring, trunk, gate (+rerun), discovery, readout, threshold (refuses empty budget), test (once), baselines, explanations; a second Run resumes from Drive")

_selftest_s17()

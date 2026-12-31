# %% [markdown]
# ## B4. `RunB`: A's `Run` plus the stages of B
#
# **BEFORE RUNNING THIS CELL: NOTHING TO CHANGE. IT ONLY DEFINES `RunB` AND SELF-TESTS THE WHOLE CHAIN (A's stages, then B's) ON A SYNTHETIC WORLD. THE REAL RUN IS B5.**
# *Why:* B needs A's trunk (tokens, centring, predictor, fast states) and adds: **memory** (slow memory, pair memory, camera score), a **slow sparse dictionary** with the same offline discovery and shuffled-onset control, the **early-warning** model, the **threshold from the false-alarm budget** on the sustained score, the **test** (once) with the **supported-lead table** and the baselines under the same protocol, and **cards**. `RunB` inherits every stage of A, so `stage_audit ... stage_gate` are the same objects and caches.
# **What is claimed:** Lead-Time AUC is reported on the full grid and on the grid up to the largest **supported** lead; per-lead recall only for supported leads; ablations (no slow features / no pair memory / no camera) when `RUN.ablations` is on; B's rows are compared with the style-only, length-only, camera-only, Algorithm 1 and hand-feature baselines **and** with A's readout, under one protocol.

# %%
class RunB(Run):
    """Architecture B. After A's stages (audit, perception, centre, trunk, gate): stage_memory, stage_slow_sae, stage_early, stage_threshold_b, stage_test_b, stage_explain_b."""
    def __init__(self, cfg, **kw): super().__init__(cfg, **kw); self.H, self.L, self.cam, self.P = {}, {}, {}, {}; self.slow_codes = {}; self.recs_b = {}; self.ew = {}; self.test_touched_b = False
    # ---------- memory (label-free) ----------
    def stage_memory(self):
        """Slow memory (trained on train states, label-free, must beat copy-last), pair memory (label-free, must beat copy-last), camera PCA + score. Stores H, L, P, cam per video."""
        cfg, M = self.cfg, self.cfg["MEMORY"]; tr, va = self.ids(SPLIT_TRAIN), self.ids(SPLIT_VAL) or self.ids(SPLIT_TRAIN)[-max(len(self.ids(SPLIT_TRAIN)) // 10, 1):]
        self.mem, rep = stage_slow_memory(self.states, tr, va, cfg, ckpt=str(self.p(f"slowmem_g{self.gen}.pt")), log=self.log); self.save_report(f"slow_memory_g{self.gen}", {k: v for k, v in rep.items() if k != "history"}); self.save_hist(f"slow_memory_g{self.gen}", rep["history"])
        for v, st in self.states.items(): self.H[v], self.L[v] = encode_slow(self.mem, st["h"], st["valid"])
        # pair memory: collect pair-state sequences from a subset of train videos, train, then summarise every video
        seqs = []; gap = M["pair_gap_steps"]
        for v in tr[: M["pair_max_videos"]]:
            sh = self.store.get(v); st = encode_video_states(self.encm, self.pred, sh, cfg)
            for k, steps, ms in pair_sequences(sh["pairs"], sh["pid"], st["valid"], gap): seqs.append(st["pair"][steps, ms].astype(np.float32))
        if len(seqs) >= 8:
            self.pm, prep = train_pair_memory(seqs, cfg, ckpt=str(self.p(f"pairmem_g{self.gen}.pt")), log=self.log); self.save_report(f"pair_memory_g{self.gen}", prep)
            for v in self.states:
                sh = self.store.get(v); st = encode_video_states(self.encm, self.pred, sh, cfg); self.P[v] = pair_memory_series(self.pm, st["pair"], sh["pairs"], sh["pid"], st["valid"], gap, M["pair_hidden"])
        else:
            self.pm = None; self.log("[memory] too few pair sequences: pair memory switched off (zeros)")
            for v in self.states: self.P[v] = np.zeros((len(self.states[v]["h"]), M["pair_hidden"]), np.float32)
        # camera baseline
        C = M["camera"]; mu, comps, pmn, pcv = fit_camera_pca([self.states[v]["h"][self.states[v]["valid"]] for v in tr if self.states[v]["valid"].any()], C["pca_dim"]); self.cam_pca = (mu, comps, pmn, pcv); win = int(round(C["window_s"] / cfg["STEP_S"]))
        for v, st in self.states.items(): z = (st["h"] - mu) @ comps.T; self.cam[v] = camera_score(z, st["valid"], win, C["shrink"], C["min_steps"], (pmn, pcv), C["prior_weight"]).astype(np.float32)
        return rep
    # ---------- slow dictionary + discovery ----------
    def stage_slow_sae(self):
        """Top-k SAE (2048, k=8) on the slow states, then the same offline discovery as A (negative control included) on the slow codes. Naming sheet for the slow features."""
        cfg = self.cfg; cfg2 = copy.deepcopy(cfg); cfg2["SAE"] = dict(cfg["MEMORY"]["SAE"]); tr = self.ids(SPLIT_TRAIN); sts = {v: dict(h=self.H[v], valid=self.states[v]["valid"]) for v in self.H}
        self.sae_slow, hh = stage2_sae(sts, tr, cfg2, ckpt=str(self.p(f"sae_slow_g{self.gen}.pt")), log=self.log); self.save_report(f"sae_slow_g{self.gen}", hh); self.slow_codes = {v: sae_codes(self.sae_slow, sts[v]["h"], sts[v]["valid"]) for v in sts}
        self.make_records(); self.recs_b = {}
        for v, r in self.recs.items(): i, val, _ = self.slow_codes[v]; self.recs_b[v] = dict(r, idx=i, val=val)
        saved = self.recs; self.recs = self.recs_b; d, c = self._disc_conf(); self.recs = saved; F_total = cfg["MEMORY"]["SAE"]["features"]
        out = discover(d, c, cfg2, F_total, seed=cfg["SEEDS"][0], log=self.log); F = out["F_star"]
        if not F and cfg["SMOKE"] and cfg["RUN"].get("smoke_force_features", 0):
            cnt = collections.Counter(int(f) for r in d for f in r["idx"][r["valid"]].ravel()); F = [f for f, _ in cnt.most_common(cfg["RUN"]["smoke_force_features"])]; out["F_star"] = F; out["cards"] = [dict(feature=f, name=None, earliest_lead_s=float("nan"), reliability=float("nan")) for f in F]; self.log("[slow-discovery] SMOKE ONLY: forced features, plumbing not a result.")
        self.F_slow = F; self.slow_cards = out["cards"]; self.slow_disc = out; self.log(f"[slow-discovery] funnel {out['funnel']} | survivors {len(F)}")
        if F:
            examples = {c_["feature"]: top_segments(list(self.recs_b.values()), c_["feature"]) for c_ in out["cards"]}; naming_sheet(out["cards"], examples, str(self.p("naming_sheet_slow.csv")))
        else: self.log("[slow-discovery] NO SLOW FEATURE SURVIVED: report it; the early-warning score can still use surprise, speed, camera and pair memory (ablation 'no slow features').")
        self.save_report("slow_discovery", dict(funnel=out["funnel"], n_survivors=len(F), F_slow=F, negative_control_pass=out["negative_control_count"], cards=out["cards"])); return out
    # ---------- early warning ----------
    def _ew_data(self, ids):
        col = {int(f): j for j, f in enumerate(self.F_slow)}; J = max(len(col), 1); A = {v: (codes_to_dense(self.slow_codes[v][0], self.slow_codes[v][1], col, J) if col else np.zeros((len(self.states[v]["h"]), 1), np.float32)) for v in ids}
        return EWData([self.recs_b[v] for v in ids], A, {v: self.states[v]["e"] for v in ids}, {v: self.states[v]["u"] for v in ids}, {v: self.cam[v] for v in ids}, {v: self.P[v] for v in ids}, self.cfg)
    def stage_early(self, seeds=None, overrides=None):
        """Train the early-warning score by MIL ranking (train videos, early stop on val ranking loss), one model per seed."""
        tr, va = self.ids(SPLIT_TRAIN), self.ids(SPLIT_VAL); seeds = seeds or self.cfg["SEEDS"]; self.ewd_tr, self.ewd_va = self._ew_data(tr), self._ew_data(va); self.ew = {}
        for s in seeds:
            self.ew[s], h_ = train_early(self.ewd_tr, self.cfg, ckpt=str(self.p(f"early_g{self.gen}_s{s}.pt")), seed=s, log=self.log, overrides=overrides, val=self.ewd_va)
            if s == seeds[0]: self.save_hist("early_warning", h_)
        self.model_b = self.ew[seeds[0]]; return self.model_b
    def sustained_records(self, ids, model=None, ablate=None, ewd=None):
        """Records under B's protocol: risk = running minimum over the last sustain_s of sigmoid(score); hours from clip length."""
        model = model or self.model_b; ewd = ewd or self._ew_data(ids); z = early_logits(model, ewd).numpy(); n = n_sustain(self.cfg); out = []
        for v in ids:
            r = self.recs_b[v]; a, b = ewd.rd.span.get(v, (0, 0)); risk = np.zeros(len(r["times"])); risk[np.where(r["valid"])[0]] = 1 / (1 + np.exp(-z[a:b])) if b > a else 0; r2 = dict(r); r2["risk_raw"] = risk; r2["risk"] = sustained_series(risk, n); r2["hours"] = r["duration_s"] / 3600.0; out.append(r2)
        return out
    def stage_threshold_b(self):
        """ALERT threshold = lowest tau whose false alarms per hour on validation Normal footage stay within the budget (sustained series); WATCH threshold between the normal median and tau."""
        budget = require_far_budget(self.cfg); cfgb = cfg_alert_b(self.cfg); self.val_recs_b = self.sustained_records(self.va_ids_b(), ewd=self.ewd_va); self.tau_b, op = choose_tau_for_far(self.val_recs_b, cfgb, budget)
        med = float(np.median(np.concatenate([r["risk_raw"][r["valid"]] for r in self.val_recs_b if not r["is_pos"]] or [np.zeros(1)]))); self.tau_watch = watch_threshold(self.tau_b, med, self.cfg["EARLY"]["watch_ratio"])
        self.save_report("threshold_b", dict(tau_alert=self.tau_b, tau_watch=self.tau_watch, budget=budget, val_operating_point=op)); self.log(f"[threshold-b] ALERT tau {self.tau_b:.3f} (sustained {self.cfg['EARLY']['sustain_s']} s), WATCH {self.tau_watch:.3f}; {op['far_per_hour']:.2f} false alarms/h on validation Normal; val recall {op['recall']:.2f}"); return self.tau_b
    def va_ids_b(self): return self.ids(SPLIT_VAL)
    # ---------- baselines under B's protocol ----------
    def baseline_records_b(self, ids):
        cfg = self.cfg; tr = self.ids(SPLIT_TRAIN); recs = [self.recs_b[v] for v in ids]; out = {}; n = n_sustain(cfg)
        ylab = lambda vv: np.array([int(self.recs_b[v]["is_pos"]) for v in vv]); Xs = lambda vv: np.stack([self.style[v] for v in vv]); Xl = lambda vv: np.array([[math.log(self.recs_b[v]["duration_s"])] for v in vv])
        if len(set(ylab(tr))) > 1: out["style_only"] = clip_score_records(recs, fit_clip_baseline(Xs(tr), ylab(tr), Xs(ids))); out["length_only"] = clip_score_records(recs, fit_clip_baseline(Xl(tr), ylab(tr), Xl(ids)))
        cam_r, alg = [], []
        for r in recs:
            v = r["video_id"]; c = self.cam[v]; sc = 1 - np.exp(-np.log1p(c)); r2 = dict(r); r2["risk"] = sustained_series(np.where(r["valid"], sc, 0.0), n); r2["hours"] = r["duration_s"] / 3600.0; cam_r.append(r2)
            sc, _ = alg1_series(self.tabs[v], cfg); r3 = dict(r); r3["risk"] = sustained_series(np.where(r["valid"], sc, 0.0), n); r3["hours"] = r["duration_s"] / 3600.0; alg.append(r3)
        out["camera_only"], out["algorithm1"] = cam_r, alg
        Xh = {v: hand_matrix(self.hand[v]) for v in self.tabs}; Yh = {v: step_labels(self.recs_b[v], cfg) for v in self.recs_b}; out["hand_gbm"] = [dict(r, risk=sustained_series(r["risk"], n), hours=r["duration_s"] / 3600.0) for r in step_baseline_records(recs, Xh, Yh, tr, "gbm")]
        if getattr(self, "pipe", None) is not None: out["A_readout"] = [dict(r, risk=sustained_series(r["risk"], n)) for r in self.eval_records(ids)]
        return out
    # ---------- the final test ----------
    def stage_test_b(self, force=False):
        """Test videos, touched once: LT-AUC (full grid and the grid up to the largest supported lead), per-lead recall at the validation threshold for supported leads, the supported-lead table, baselines, ablations, women slices."""
        if self.test_touched_b and not force: raise RuntimeError("the test set was already used in this run (pass force=True only to reproduce a number)")
        self.test_touched_b = True; cfg = self.cfg; cfgb = cfg_alert_b(cfg); ids = [v for v in self.recs_b if self.recs_b[v]["split"] == SPLIT_TEST and v in self.store]; E = cfg["EARLY"]; te = self.sustained_records(ids); res = {}
        res["supported_leads_A"] = supported_lead_table(te, E["leads_s"], E["supported_min_clips"], "A"); res["supported_leads_B"] = supported_lead_table(te, E["leads_s"], E["supported_min_clips"], "B"); Ls = max_supported_lead(res["supported_leads_A"]); res["max_supported_lead_A"] = Ls
        cfgs = copy.deepcopy(cfgb); cfgs["EVAL"]["LT_GRID"] = list(range(0, max(Ls, 1) + 1))
        def full(rr): return {t: lt_metrics(rr, cfgb, tier=t) for t in ("A", "B")}
        def sup(rr): return lt_metrics(rr, cfgs, tier="A")
        sets = dict(model=te, **self.baseline_records_b(ids))
        for name, rr in sets.items():
            res[name] = dict(full, **{}) if False else dict(full(rr)); res[name]["supported_grid_A"] = sup(rr)
            if hasattr(self, "tau_b"): res[name]["operating_point_A"] = operating_point(rr, cfgb, self.tau_b, tier="A")
        res["model"]["lt_auc_ci_A"] = bootstrap_metric(lambda rr: lt_metrics(rr, cfgb, "A")["lt_auc"], te, B=cfg["EVAL"]["BOOTSTRAP"])
        if hasattr(self, "tau_b"): res["model"]["lead_recall_supported"] = lead_recall(te, cfg, self.tau_b, [r["lead_s"] for r in res["supported_leads_A"] if r["supported"]], "A")
        if cfg["RUN"].get("ablations", False):
            res["ablations"] = {}
            for nm, ab in (("no_slow", dict(use_slow=False)), ("no_pair", dict(use_pair=False)), ("no_camera", dict(use_camera=False))):
                m, _ = train_early(self.ewd_tr, cfg, seed=cfg["SEEDS"][0], log=lambda *_: None, val=self.ewd_va, ablate=ab); res["ablations"][nm] = sup(self.sustained_records(ids, model=m))
        slices = {}
        for ds, cats in cfg["WOMEN_SLICES"].items():
            for c in cats:
                sub = [r for r in te if r["dataset"] == ds and r["category"] == c] + [r for r in te if not r["is_pos"]]
                if sum(r["is_pos"] for r in sub) >= 1: slices[f"{ds}/{c}"] = dict(lt_metrics(sub, cfgs, "A"), n_pos_all_tiers=int(sum(r["is_pos"] for r in sub)))
        self.test_sets = sets; self.test_ids = ids; self.test_res = res; res["women_slices"] = slices; res["note"] = "leads beyond the supported table are NOT claimed; slices are crime categories (gender is never an input); small counts: read with intervals."; self.save_report("test_b", res)
        self.log(f"[test-b] model LT-AUC (Tier A, full grid) {res['model']['A'].get('lt_auc', float('nan')):.3f}; on supported leads (<= {Ls} s) {res['model']['supported_grid_A'].get('lt_auc', float('nan')):.3f} vs "
                 + ", ".join(f"{k} {res[k]['supported_grid_A'].get('lt_auc', float('nan')):.3f}" for k in sets if k != "model")); return res
    # ---------- cards ----------
    def stage_explain_b(self, max_cards=60):
        """One card per ALERT: the largest additive contributions (slow features with their names, camera, pair memory, surprise, speed), a deletion check (remove the top slow feature: the score must fall more than for a random feature)."""
        cfg = self.cfg; names = load_names(str(self.p("naming_sheet_slow.csv"))); ids = [v for v in self.recs_b if self.recs_b[v]["split"] == SPLIT_TEST and v in self.store]; ewd = self._ew_data(ids); cards = []; rng = np.random.RandomState(0); n = n_sustain(cfg); drops_top, drops_rnd = [], []
        z = early_logits(self.model_b, ewd).numpy()
        for v in ids:
            a, b = ewd.rd.span.get(v, (0, 0))
            if b <= a: continue
            r = self.recs_b[v]; risk = 1 / (1 + np.exp(-z[a:b])); ev = alert_events(sustained_series(risk, n), np.asarray(r["times"])[r["valid"]], self.tau_b, 1, 1, cfg["EARLY"]["cooldown_s"])
            for t in ev[:2]:
                if len(cards) >= max_cards: break
                row = torch.tensor([a + t]); batch = ewd.batch(row); c = self.model_b.contributions(*batch); feat = c["feat"][0].detach().numpy(); order = np.argsort(-feat)[:cfg["EXPLAIN"]["top_features"]]
                reasons = [dict(feature=int(self.F_slow[j]), name=names.get(int(self.F_slow[j]), f"unnamed slow feature #{int(self.F_slow[j])}"), contribution_logit=float(feat[j])) for j in order if feat[j] > 0] if len(self.F_slow) else []
                other = {k: float(c[k][0]) for k in ("surprise", "speed", "camera", "pair")}
                if reasons:
                    a2 = batch[0].clone(); j0 = int(order[0]); a2[:, :, j0] = 0; jr = int(rng.randint(len(self.F_slow))); a3 = batch[0].clone(); a3[:, :, jr] = 0
                    with torch.no_grad(): s0 = float(self.model_b(*batch)); drops_top.append(s0 - float(self.model_b(a2, *batch[1:]))); drops_rnd.append(s0 - float(self.model_b(a3, *batch[1:])))
                sent = f"Early warning: the scene has stayed unusual for {cfg['EARLY']['sustain_s']:.0f} s." + (" Main reasons: " + " and ".join(f"`{r_['name']}` ({r_['contribution_logit']:+.1f})" for r_ in reasons[:3]) + "." if reasons else " No named slow feature drives it.") + " These are the model's reasons, not causes."
                cards.append(dict(video_id=v, step=int(t), time_s=float(np.asarray(r["times"])[r["valid"]][t]), score=float(risk[t]), state="ALERT", reasons=reasons, other_contributions=other, sentence=sent))
        dump_json(self.p("cards_b.json"), cards); dele = dict(n=len(drops_top), mean_drop_top=float(np.mean(drops_top)) if drops_top else float("nan"), mean_drop_random=float(np.mean(drops_rnd)) if drops_rnd else float("nan")); dele["passed"] = bool(drops_top and np.mean(drops_top) > np.mean(drops_rnd)); self.explain_cards_b, self.dele_b = cards, dele; self.save_report("faithfulness_b", dele)
        self.log(f"[explain-b] {len(cards)} cards; deletion check (top slow feature vs random): {dele}"); return cards, dele

    # ---------- S17b: results, figures, tables, HTML report ----------
    def stage_report(self, title=None):
        """B's report (same engine as A's): prediction metrics on the sustained score, supported-lead table, per-lead recall for supported leads, ablations, cards, per-video folders with the score, WATCH / ALERT state, camera score, surprise and speed."""
        import pandas as pd
        if self.test_sets is None: raise RuntimeError("run stage_test_b (and stage_explain_b) first: the report presents the single test pass")
        cfg, E = self.cfg, self.cfg["EARLY"]; names = load_names(str(self.p("naming_sheet_slow.csv"))); disc = dict(self.slow_disc or {}); disc["cards"] = [dict(c, name=names.get(int(c["feature"]))) for c in (disc.get("cards") or [])]; ids = [v for sp in cfg["REPORT"]["per_video_splits"] for v in self.ids(sp)]
        allr = {r["video_id"]: r for r in self.sustained_records(ids)}; n = n_sustain(cfg); wt = getattr(self, "tau_watch", None); res = self.test_res
        def vseries(v):
            r = allr[v]; st = state_series(r["risk_raw"], self.tau_b, wt if wt is not None else self.tau_b, n); ok = r["valid"]
            return dict(time_s=np.asarray(r["times"]), valid=ok, lines=[("score (raw)", r["risk_raw"]), (f"sustained {E['sustain_s']:.0f} s", r["risk"])], alert_series=r["risk"], extra=dict(state_0normal_1watch_2alert=st, camera_score=self.cam[v], surprise=self.states[v]["e"], latent_speed=self.states[v]["u"]), split=self._row(v).split, record=self.recs_b[v])
        tabs = {}; sl = pd.DataFrame([dict(lead_s=a["lead_s"], **{"clips Tier A": a["n_clips"], "supported (Tier A)": a["supported"], "clips Tier B": b["n_clips"], "supported (Tier B)": b["supported"]}) for a, b in zip(res["supported_leads_A"], res["supported_leads_B"])])
        tabs["supported_leads"] = (sl, f"Supported-lead table: number of test positives with at least L seconds before the onset; a lead is claimed only if it has at least {E['supported_min_clips']} clips (and every shorter lead does). Per-lead recall and the supported-grid Lead-Time AUC use only supported leads.")
        lr = (res["model"].get("lead_recall_supported") or {})
        if lr: tabs["lead_recall"] = (pd.DataFrame([{"lead (s)": L, "positives with that lead available": v["n"], "recall (alert at least L s before onset)": fmt(v["recall"])} for L, v in lr.items()]), "Per-lead recall of the model at the validation threshold, supported leads only.")
        if res.get("ablations"): tabs["ablations"] = (pd.DataFrame([{"variant": k, "Lead-Time AUC (supported leads, Tier A)": fmt(v.get("lt_auc")), "n pos / neg": f"{v.get('n_pos')} / {v.get('n_neg')}"} for k, v in {"full model": res["model"]["supported_grid_A"], **res["ablations"]}.items()]), "Ablations: the early-warning score retrained without the slow features, the pair memory or the camera score (same splits, same protocol).")
        if getattr(self, "dele_b", None): tabs["deletion_check"] = (pd.DataFrame([self.dele_b]), "Deletion check of the cards: mean score drop when the top slow feature is removed versus a random slow feature.")
        def f_supported():
            fig, ax = plt.subplots(figsize=(5.4, 3.4)); ax.bar([str(a["lead_s"]) for a in res["supported_leads_A"]], [a["n_clips"] for a in res["supported_leads_A"]], color=[PALETTE[0] if a["supported"] else PALETTE[6] for a in res["supported_leads_A"]]); ax.axhline(E["supported_min_clips"], color="k", ls="--", lw=1, label=f"minimum {E['supported_min_clips']} clips")
            ax.set(xlabel="lead (s)", ylabel="test positives (Tier A) with that lead", title="Which leads the data supports"); ax.legend(fontsize=7); return fig
        def f_leadrecall():
            fig, ax = plt.subplots(figsize=(5.0, 3.4)); xs = list(lr); ax.bar([str(x) for x in xs], [lr[x]["recall"] if lr[x]["recall"] == lr[x]["recall"] else 0 for x in xs], color=PALETTE[0]); ax.set(xlabel="lead (s)", ylabel="recall", ylim=(0, 1), title="Per-lead recall (supported leads)"); return fig
        extra_figs = [("supported_leads", "Number of test positive clips that have each lead available; grey bars are not supported and are not claimed.", f_supported)] + ([("lead_recall", "Recall of the model when an alert is required at least L seconds before the onset (supported leads only).", f_leadrecall)] if lr else [])
        synth = bool(cfg["SMOKE"]) or any(str(p_).endswith(".synth.npz") for p_ in self.df.path)
        ctx = dict(arch="B", run_name=cfg["RUN_NAME"], cfg=cfg, out_dir=str(self.p("overall")), pv_dir=str(self.p("per_video")), synthetic=synth, test_sets=self.test_sets, K=1, N=1, cooldown=E["cooldown_s"], tau=self.tau_b, val_model=self.val_recs_b, tiers=["A", "B"], step=None, cards=getattr(self, "explain_cards_b", []), faith=None,
                   discovery=disc, histories=self.hist, audit=self.report.get("audit"), video_ids=ids, video_series=vseries, title=title or f"VAW Phase II, architecture B: results ({cfg['RUN_NAME']})", config_hash=self.cfg_hash, git=git_short(), max_supported_lead=res.get("max_supported_lead_A"), extra_tables=tabs, extra_figs=extra_figs,
                   notes=["Test videos were used once, after all tuning. Alerts need the score above the threshold for the sustained time; the threshold comes from the false-alarm budget on validation Normal footage.", f"Leads beyond {res.get('max_supported_lead_A')} s are not supported by the test clips and are not claimed (see the supported-lead table).", "Tier A onsets are human / dataset times; Tier B are pseudo onsets, never this model's own surprise."])
        self.reporter = Reporter(ctx, log=self.log); return self.reporter.run()

def _selftest_b4():
    import tempfile
    cfg = apply_smoke(CONFIG); d = Path(tempfile.mkdtemp()); cfg["DRIVE_ROOT"] = str(d); cfg["RUN_NAME"] = "tb"; cfg["ALERT"]["FAR_PER_HOUR_BUDGET"] = 50.0; cfg["RUN"].update(smoke_force_features=4, gate_rerun=False, ablations=True)
    cfg["TRAIN"].update(epochs=2, steps_per_epoch=8, patience=2, batch=8); cfg["DISCOVERY"]["bootstrap"] = 60; cfg["EVAL"]["BOOTSTRAP"] = 30; cfg["GATE"]["epochs"] = 4; cfg["EARLY"]["steps"] = 40; cfg["MEMORY"]["pair_max_videos"] = 30
    worlds = make_world(44, seed=79, min_s=18, max_s=26); root = Path(cfg["DRIVE_ROOT"]) / cfg["DATA_DIR"]; write_world(worlds, root); lab = Path(cfg["DRIVE_ROOT"]) / cfg["RESULTS_DIR"] / "labels"; lab.mkdir(parents=True, exist_ok=True); shutil.copy2(root / "labels" / "extranom_T.csv", lab / "extranom_T.csv")
    exw = [w["video_id"] for w in worlds if w["dataset"] == "extranom"]; (Path(cfg["DRIVE_ROOT"]) / cfg["RESULTS_DIR"] / cfg["HOLDOUT_LIST"]).write_text("\n".join(exw[:7]), encoding="utf-8")
    R = RunB(cfg, log=lambda *_: None); R.stage_audit(); R.stage_perception(); R.stage_centre(); R.stage_trunk(); R.stage_gate(); R.stage_memory()
    assert len(R.H) == len(R.states) and all(R.H[v].shape == R.states[v]["h"].shape for v in R.H) and all(np.isfinite(R.cam[v]).all() for v in R.cam) and all(R.P[v].shape[0] == len(R.states[v]["h"]) for v in R.P)
    v0 = next(iter(R.H)); assert (R.H[v0][~R.states[v0]["valid"]] == 0).all()
    R.stage_slow_sae(); assert R.F_slow and Path(R.p("naming_sheet_slow.csv")).exists(); R.stage_early(seeds=[0]); assert R.model_b is not None
    cfg_none = R.cfg["ALERT"]["FAR_PER_HOUR_BUDGET"]; R.cfg["ALERT"]["FAR_PER_HOUR_BUDGET"] = None
    try: R.stage_threshold_b(); raise AssertionError("an empty budget must be refused")
    except ValueError: pass
    R.cfg["ALERT"]["FAR_PER_HOUR_BUDGET"] = cfg_none; tau = R.stage_threshold_b(); assert np.isfinite(tau) and R.tau_watch <= tau + 1e-9
    res = R.stage_test_b(); assert all(k in res for k in ("model", "style_only", "length_only", "camera_only", "algorithm1", "hand_gbm", "supported_leads_A", "ablations")) and set(res["ablations"]) == {"no_slow", "no_pair", "no_camera"}
    try: R.stage_test_b(); raise AssertionError("the test set may only be touched once")
    except RuntimeError: pass
    cards, dele = R.stage_explain_b(max_cards=5); assert Path(R.p("cards_b.json")).exists() and "passed" in dele
    global _B4_RUN; _B4_RUN = R
    print("B4 self-test ok: A stages + memory, slow dictionary + discovery, early warning, budgeted threshold (refuses empty budget), test once with supported leads + baselines + ablations, cards with a deletion check")

_selftest_b4()

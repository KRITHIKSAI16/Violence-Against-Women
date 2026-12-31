# %% [markdown]
# ## S18. The real run, cell by cell
#
# **BEFORE RUNNING ANY CELL BELOW: (1) RUNTIME MUST BE A T4 GPU. (2) `RUN_FULL` IN THE NEXT CELL MUST BE True (OR SET VAW_RUN=1). (3) `SMOKE` MUST BE False IN S1. (4) DRIVE "VAW" MOUNTED, `violence/` HOLDS THE VIDEOS AND THE LABEL CSVs ARE IN `VAW_results/labels/` (S1 lists the names). (5) SET `ALERT.FAR_PER_HOUR_BUDGET` IN S1 BEFORE THE THRESHOLD CELL (THE TEAM DECIDES IT, NO DEFAULT).**
# *Why:* each cell is one stage of the `Run` object of S17, prints what it found, and saves to Drive, so a dropped session resumes at the next cell. You can change values in `CONFIG` (S1) and re-run only the stages after the change; `R.cfg` is the same dict, so `R.cfg["SAE"]["k"] = 32` followed by `R.stage_trunk()` is how you tune from here. Cells marked **🟣 EXTRA GPU NEEDED** are written for a rented 24 GB card: **DO NOT RUN THEM ON THE FREE T4**.
# **Order that must be kept:** audit -> perception -> centre -> trunk -> gate -> discovery (name the features) -> readout -> threshold -> test (once) -> explain. Skipping the naming step is allowed, but then every card says "unnamed feature".

# %%
RUN_FULL = os.environ.get("VAW_RUN", "") == "1"                 # <- set True to run the real pipeline
R = None
if RUN_FULL:
    assert not CONFIG["SMOKE"], "S18 is the real run: set SMOKE=False in S1"
    R = Run(CONFIG); print("ready:", R.root)
else:
    print("S18: RUN_FULL is False, nothing started. Set RUN_FULL = True (or VAW_RUN=1) to run the real pipeline on DRIVE_ROOT.")

# %% [markdown]
# ### S18.1 Audit (no model, about a minute)
# **BEFORE RUNNING THIS CELL: NOTHING TO CHANGE. READ THE PRINTED RECOMMENDATIONS.** If Normal footage is thin in a resolution bucket it says so: then set `DATASETS["virat"]=True` in S1 and re-run (VIRAT is a third source, so the style probe and the cross-source test become mandatory). It also prints how many positives have at least 2 / 5 / 10 / 20 / 30 / 45 / 60 s before the onset: **the leads that are not supported are not claimed** (ExtrAnom clips are short: median 9.4 s on the sample you checked).

# %%
if R is not None:
    audit = R.stage_audit()
    print(R.df.groupby(["dataset", "category", "split"]).size().unstack(fill_value=0))

# %% [markdown]
# ### S18.2 Perception and tokens (🔴 GPU, the long step: hours on a T4, resumable per video)
# **BEFORE RUNNING THIS CELL: T4 GPU. THE FIRST CALL PRINTS WHICH ENCODER LOADED (`enc.name`); IF IT IS NOT `internvideo2_1b` READ `enc.errors` BEFORE CONTINUING. FOR A QUICK LOOK FIRST, CALL `R.stage_perception(limit=20)`.** Tracks (YOLOv8n-pose + ByteTrack), step tables, 1.6 s window tokens read only from past frames, stand-in gate. One file per video in `tokens/`; re-running skips finished videos. The throughput print tells you the real cost per video (the spec's 28 s per minute of footage is an estimate).

# %%
if R is not None:
    R.stage_perception()
    print("encoder:", getattr(R.enc, "name", "fake"), getattr(R.enc, "errors", {}))

# %% [markdown]
# ### S18.3 Centring, style probe, trunk (label-free) and the gate
# **BEFORE RUNNING THIS CELL: NOTHING TO CHANGE (TRAIN.*, MODEL.*, SAE.* IN S1; `HPO` IN S19 TUNES THEM).** Look at three printed lines: (1) the **style probe** (can a classifier tell the dataset/resolution from the centred tokens? it should be near chance); (2) stage 1: the predictor must **beat copy-last and camera-average**, otherwise the states carry no learned dynamics; (3) the SAE health (variance explained, dead share, most active feature). Only then does the gate step distil the surprise into the tiny edge gate, choose its threshold for **>= 95% onset recall**, redo centring on the gated steps and retrain the trunk once.

# %%
if R is not None:
    R.stage_centre(); rep1 = R.stage_trunk(); gate_rep = R.stage_gate()

# %% [markdown]
# ### S18.4 Discovery (the first place onset labels are read) and the naming sheet
# **BEFORE RUNNING THIS CELL: NOTHING TO CHANGE. AFTERWARDS, TWO PEOPLE FILL `naming_sheet.csv` (NAME_A, NAME_B) WITHOUT SEEING STATISTICS; A FEATURE GETS A NAME ONLY IF BOTH WROTE THE SAME ONE. A LANGUAGE MODEL MUST NOT INVENT NAMES.** The funnel prints how many features pass each step and how many pass with **shuffled onsets** (the empirical false-discovery check). **If nothing survives, that is the result: write it down, do not lower thresholds until something appears.**

# %%
if R is not None:
    disc = R.stage_discovery()
    for c in (disc.get("cards") or [])[:10]: print(f"feature {c['feature']:5d} earliest lead {c['earliest_lead_s']:.1f}s reliability {c['reliability']:.2f}")

# %% [markdown]
# ### S18.5 Readout A, calibration, guard
# **BEFORE RUNNING THIS CELL: NOTHING TO CHANGE (READOUT.* IN S1).** Trains the additive readout for every seed in `SEEDS` and a black-box GRU on the same features (for the comparison), fits one temperature per horizon on validation only, fits the out-of-distribution guard on training states. The monotone order R2 <= R5 <= R10 holds by construction.

# %%
if R is not None:
    pipe = R.stage_readout()

# %% [markdown]
# ### S18.6 Alert threshold (false-alarm budget)
# **BEFORE RUNNING THIS CELL: `CONFIG["ALERT"]["FAR_PER_HOUR_BUDGET"]` MUST BE SET (FALSE ALARMS PER HOUR, PER CAMERA, DECIDED WITH THE TEAM).** The threshold is the lowest tau whose false alarms per hour on **validation Normal footage** stay within the budget; it is never chosen by F1 and never on the test set.

# %%
if R is not None:
    R.cfg["ALERT"]["FAR_PER_HOUR_BUDGET"] = CONFIG["ALERT"]["FAR_PER_HOUR_BUDGET"]
    tau = R.stage_threshold()

# %% [markdown]
# ### S18.7 The final test (touched once)
# **BEFORE RUNNING THIS CELL: ALL TUNING MUST BE FINISHED. THIS CELL REFUSES TO RUN A SECOND TIME.** Reports Lead-Time AUC for Tier A and Tier B separately, with a bootstrap interval, the operating point at the validation threshold, every baseline under the **same protocol** (style-only, length-only, Algorithm 1, hand-feature GBM, black-box GRU), and the women-focused crime slices (a report slice by crime category; gender is never an input). A model counts only if it beats the style-only and length-only baselines **and** holds across datasets.

# %%
if R is not None:
    test = R.stage_test()
    print(json.dumps({k: v for k, v in test.items() if k in ("model", "style_only", "length_only", "algorithm1", "hand_gbm", "blackbox_gru")}, indent=1, default=_json_default)[:4000])

# %% [markdown]
# ### S18.8 Explanation cards and the six tests
# **BEFORE RUNNING THIS CELL: NOTHING TO CHANGE. AFTERWARDS TWO PEOPLE RATE `human_check.csv` (50 ALERTS).** If the deletion test fails, the cards must not be shown to anyone: `faithfulness.cards_allowed` says so.

# %%
if R is not None:
    cards, faith = R.stage_explain()
    print("cards_allowed:", faith.get("cards_allowed"))
    if cards: print(cards[0].get("sentence"))

# %% [markdown]
# ### S18.9 Results, figures, tables and the final HTML report
# **BEFORE RUNNING THIS CELL: S18.7 (THE TEST) AND S18.8 (THE CARDS) MUST BE DONE; ALL TUNING MUST BE FINISHED. THE REPORT ONLY PRESENTS THE SINGLE TEST PASS, IT DOES NOT TUNE ANYTHING.** It writes, under `<DRIVE>/<RESULTS_DIR>/archA/<RUN_NAME>/`: **`overall/`** (`report.html` = the single-file report with every figure and table, `metrics.json`, `tables/*.csv|.tex|.md`, `figures/*.png|.pdf`, `captions.md`, `per_video_summary.csv`, `config.json`, `environment.json`) and **`per_video/<video_id>/`** (`result.json`, `series.csv`, `timeline.png`) for the splits in `REPORT.per_video_splits` (default validation and test). The tables and figures are also shown below. Set `SHOW_REPORT_HTML = True` to render the whole HTML page inline. Nothing here is a result unless the run used the real data (the report says so on its first line when it did not).

# %%
SHOW_REPORT_HTML = False
if R is not None and getattr(R, "test_sets", None) is not None:
    metrics_A = R.stage_report()
    print("report:", R.p("overall", "report.html"), "| per-video:", R.p("per_video"))
    if SHOW_REPORT_HTML and _HTML is not None: _display(_HTML(R.reporter.html_text))
else:
    print("S18.9: run S18.7 and S18.8 first (the report presents the test pass).")

# %% [markdown]
# ### S18.10 Compare A and B (after both runs have produced `overall/metrics.json`)
# **BEFORE RUNNING THIS CELL: BOTH RUNS FINISHED. SET THE TWO PATHS (THE FOLDERS ARE SEPARATE: `.../archA/<run>/overall/metrics.json` AND `.../archB/<run>/overall/metrics.json`).** One row per architecture, Tier A, model rows only, same metric definitions.

# %%
PATH_A = None; PATH_B = None      # e.g. f"{CONFIG['DRIVE_ROOT']}/{CONFIG['RESULTS_DIR']}/archA/runA_001/overall/metrics.json"
if PATH_A and PATH_B and Path(PATH_A).exists() and Path(PATH_B).exists(): cmp_df = compare_runs(PATH_A, PATH_B); print(cmp_df.to_string(index=False))
else: print("S18.10: set PATH_A and PATH_B to compare the two architectures.")

# %% [markdown]
# ## S19. Hyperparameter search (free T4 is enough: it works on cached tokens and states)
# **BEFORE RUNNING THIS CELL: `HPO["on"]=True` IN S1 AND THE TRUNK STAGE ABOVE DONE. TUNE ONE STAGE AT A TIME, UPSTREAM FIRST: SET `HPO["stage"]` TO "predictor", THEN "sae", THEN "readout". NEVER TUNE ON THE TEST SET (THIS CELL DOES NOT TOUCH IT).** Each trial is a short run; the best half are re-run for the full number of epochs; among settings within one standard error of the best the simplest is kept. The study lives in SQLite on Drive, so you can stop and continue. The value of each trial is the metric of **that stage only**: predictor = validation prediction loss, sae = reconstruction error at the chosen k (pick the knee, check dead share), readout = validation loss.

# %%
if R is not None and CONFIG["HPO"]["on"]:
    st = CONFIG["HPO"]["stage"]; space = CONFIG["HPO_SPACE"][st]; store_url = CONFIG["HPO"]["storage"] or f"sqlite:///{(R.root / 'hpo.db').as_posix()}"
    def _obj(params, epochs):
        c = copy.deepcopy(R.cfg); c["TRAIN"]["epochs"] = epochs
        if st == "predictor":
            _, _, rep = stage1_latent(R.store, R.ids("train"), R.ids("val"), c, ckpt=None, log=lambda *_: None, overrides=params); return rep["best_val"]
        if st == "sae":
            _, hh = stage2_sae(R.states, R.ids("train"), c, ckpt=None, log=lambda *_: None, overrides=params); return 1.0 - hh["var_explained"] + hh["dead_frac"]
        m, h = train_readout(R.rd_tr, R.rd_va, c, seed=0, ckpt=None, log=lambda *_: None, overrides=params); return min(x["val"] for x in h)
    hpo = run_hpo(space, _obj, R.cfg, storage=store_url, study_name=f"{CONFIG['HPO']['study']}_{st}", seed=CONFIG["SEEDS"][0])
    simple = pick_simplest_within_se(hpo["rows"], lambda p: sum(abs(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else 0 for v in p.values()))
    print("best setting (simplest within one SE):", simple["params"], "value", round(simple["value"], 4), "\nCopy it into CONFIG in S1, then re-run the stages after it.")
else:
    print("S19: HPO is off (CONFIG['HPO']['on'] is False) or the run was not started.")

# %% [markdown]
# ## S20. Encoder tests and LoRA (🟣 EXTRA GPU NEEDED for the training cell)
# **S20.1 ONE-DAY ENCODER TEST: free T4 is enough. S20.2 LoRA TRAINING: 🟣 EXTRA GPU NEEDED (24 GB, hours). DO NOT RUN S20.2 ON THE FREE T4: IT WILL RUN OUT OF MEMORY OR TIME OUT.** S20.3 (the four-condition rule) is cheap but needs two completed runs.
# Do S20.1 first: if low-resolution R^2 is close to high-resolution, the encoder already sees enough and LoRA is unlikely to pay off ("frozen features were enough" is a legitimate result).

# %%
# S20.1: linear probes on the frozen person tokens, decoding the tracker's own numbers (distance, closing speed, ...), high- vs low-resolution clips. Free T4.
if R is not None and R.store is not None:
    rows = {0: [], 1: []}; hi_b = int(R.df.res_bucket.max()); lo_b = int(R.df.res_bucket.min()); X = {lo_b: [], hi_b: []}; Y = {lo_b: {k: [] for k in ("distance", "closing", "obstruction")}, hi_b: {k: [] for k in ("distance", "closing", "obstruction")}}; G = {lo_b: [], hi_b: []}
    for v in R.ids("train"):
        b = int(R._row(v).res_bucket)
        if b not in X: continue
        sh = R.store.get(v); m = sh["pmask"].any(1) & sh["passed"]
        if m.sum() == 0: continue
        pe = np.array([sh["cper"][t][sh["pmask"][t]].mean(0) for t in np.where(m)[0]]); X[b].append(pe); G[b] += [v] * len(pe)
        for k in Y[b]: Y[b][k].append(R.hand[v][k][m])
    out1 = {}
    for b in (lo_b, hi_b):
        if X[b] and len(set(G[b])) >= 4: out1[b] = one_day_test(np.concatenate(X[b]), {k: np.concatenate(v) for k, v in Y[b].items()}, np.array(G[b]))
    if len(out1) == 2: room = lora_room(out1[hi_b], out1[lo_b]); print("held-out R^2 (low res, high res):", out1, "\nLoRA has room to help:", room)
    else: print("not enough clips in both resolution buckets for the test:", {b: len(set(G[b])) for b in G})

# %% [markdown]
# ### S20.2 🟣 **EXTRA GPU NEEDED. DO NOT RUN ON THE FREE T4.** LoRA training (label-free teacher / student)
# **BEFORE RUNNING THIS CELL: (1) A RENTED GPU WITH >= 24 GB. (2) `LORA_RUN = True` BELOW. (3) S18.2 AND S18.3 DONE (THE FROZEN TRUNK IS THE FORECASTER). (4) CHECK THE PRINTED LAYER NAMES: `ENCODER.LORA.targets` AND `.block_pattern` MUST MATCH THE REAL TOWER (NAMES DIFFER BETWEEN INTERNVIDEO2, V-JEPA 2 AND X-CLIP).** Student = encoder + rank-8 adapters on the last 4 blocks, sees **degraded** windows (down/up-scale, JPEG, blur, brightness); teacher = frozen clean copy; loss = future-latent prediction against the teacher's clean tokens + `lam * ||student - teacher||^2` on clean windows. The adapter file goes to Drive; **adopting it is a separate decision (S20.3)** and needs the tokens re-extracted once and every later stage re-run.

# %%
LORA_RUN = os.environ.get("VAW_LORA", "") == "1"                # <- set True ONLY on the rented GPU
if R is not None and LORA_RUN:
    enc = R.enc; L = CONFIG["ENCODER"]["LORA"]; print("candidate layers:", lora_candidates(enc.m, tuple(L["targets"]), L["blocks"], L.get("block_pattern", r"blocks\.(\d+)\."))[:12], "...")
    teacher_m = copy.deepcopy(enc.m).eval(); student_m = copy.deepcopy(enc.m); names = apply_lora(student_m, L); student_m.to(DEVICE).train()
    sg = lambda fr: enc.grid_t(fr, student_m); sg.adapter_params = lambda: [(n, p) for n, p in student_m.named_parameters() if p.requires_grad]; tg = lambda fr: enc.grid_t(fr, teacher_m).detach()
    clips = []
    for v in R.ids("train")[:200]:                                                              # frames are re-read: the clips must fit in RAM, so use short ones
        row = R._row(v); fr = read_frames(row.path, CONFIG); tab = R.tabs[v]; W_, H_ = fr.shape[2], fr.shape[1]; bx = []
        for s in range(len(tab["times"])):
            sl = np.where(tab["pid"][s] >= 0)[0]; g = tab["geo"][s, sl]; bx.append(np.stack([g[:, 0], g[:, 1], g[:, 2] * H_ / W_, g[:, 3]], 1) if len(sl) else np.zeros((0, 4)))
        nf = int(round(CONFIG["WINDOW_S"] * CONFIG["FPS_EDGE"])); wins = [(max(int(f) - nf + 1, 0), int(f) + 1) for f in tab["frame_idx"]]
        clips.append(dict(frames=fr, wins=wins, boxes=bx, pid=tab["pid"], pmask=R.store.get(v)["pmask"], geo=tab["geo"], pairs=R.store.get(v)["pairs"]))
    hist = train_lora(sg, tg, clips, R.encm, R.pred, CONFIG, log=print)
    Path(R.root / "lora").mkdir(exist_ok=True); torch.save(adapter_state(student_m), R.root / "lora" / "adapter.pt"); dump_json(R.root / "lora" / "history.json", hist); print("adapter saved:", R.root / "lora" / "adapter.pt")
else:
    print("S20.2: LoRA training skipped (needs the rented GPU: set LORA_RUN = True or VAW_LORA=1 there).")

# %% [markdown]
# ### S20.3 The four-condition decision rule
# **BEFORE RUNNING THIS CELL: TWO FINISHED RUNS ON THE SAME SPLITS AND SEEDS: ONE WITH THE FROZEN ENCODER, ONE WITH `ENCODER.LORA.enabled=True` AND `.path` SET (BOTH MUST HAVE REACHED S18.7). FILL THE NUMBERS BELOW FROM THEIR `report.json` FILES.** Adopt only if **all four** hold: Lead-Time AUC rises with a paired-bootstrap interval above zero; the style probe is not more accurate; gate onset recall is not lower; the cross-dataset result is not worse. Otherwise stay one step down and report it.

# %%
LORA_NUMBERS = None     # e.g. dict(delta_lt=(0.03, 0.01, 0.05), style_acc=0.61, style_acc_base=0.60, gate_recall=0.96, gate_recall_base=0.95, xdata=0.70, xdata_base=0.69)
if LORA_NUMBERS: print(lora_decision_rule(LORA_NUMBERS["delta_lt"], LORA_NUMBERS["style_acc"], LORA_NUMBERS["style_acc_base"], LORA_NUMBERS["gate_recall"], LORA_NUMBERS["gate_recall_base"], LORA_NUMBERS["xdata"], LORA_NUMBERS["xdata_base"]))
else: print("S20.3: fill LORA_NUMBERS from the two runs' report.json files.")

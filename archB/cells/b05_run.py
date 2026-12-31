# %% [markdown]
# ## B5. The real run of architecture B, cell by cell
#
# **BEFORE RUNNING ANY CELL BELOW: (1) RUNTIME MUST BE A T4 GPU. (2) `RUN_FULL_B` IN THE NEXT CELL MUST BE True (OR SET VAW_RUN=1). (3) `SMOKE` MUST BE False IN S1. (4) `ALERT.FAR_PER_HOUR_BUDGET` MUST BE SET BEFORE B5.6 (THE TEAM DECIDES IT). (5) A's STAGES (AUDIT, PERCEPTION, CENTRING, TRUNK, GATE) COME FIRST: IF A's RUN FOLDER ALREADY EXISTS ON DRIVE, SET THE SAME `RUN_NAME` AND THEY LOAD FROM THE CACHE INSTEAD OF RECOMPUTING (TOKENS AND CHECKPOINTS ARE REUSED).**
# *Why:* B reuses A's trunk, so the expensive GPU work (tracking, tokens, predictor) is shared. Each cell below is one stage, prints what it found, and saves to Drive. Tune from here with `RB.cfg[...] = ...` followed by the stage again. **There is no extra-GPU cell in B**: LoRA belongs to the encoder and lives in A's run cells (S20.2); if A adopted an adapter, set `ENCODER.LORA.enabled=True` and `.path` here before B5.2 and the tokens are re-extracted once.

# %%
RUN_FULL_B = os.environ.get("VAW_RUN", "") == "1"                 # <- set True to run the real pipeline
RB = None
if RUN_FULL_B:
    assert not CONFIG["SMOKE"], "B5 is the real run: set SMOKE=False in S1"
    RB = RunB(CONFIG); print("ready:", RB.root)
else:
    print("B5: RUN_FULL_B is False, nothing started. Set RUN_FULL_B = True (or VAW_RUN=1) to run the real pipeline on DRIVE_ROOT.")

# %% [markdown]
# ### B5.1 A's stages: audit, perception and tokens (🔴 GPU, hours, resumable), centring, trunk, gate
# **BEFORE RUNNING THIS CELL: T4 GPU. READ THE AUDIT PRINTS FIRST: THE SUPPORTED LEADS (HOW MANY POSITIVE CLIPS HAVE 20 / 30 / 45 / 60 s BEFORE THE ONSET) DECIDE HOW FAR B MAY CLAIM.** This is identical to A's S18.1 to S18.3; the notes there apply (style probe near chance, predictor beats copy-last and camera-average, gate recall floor).

# %%
if RB is not None:
    RB.stage_audit(); print(RB.df.groupby(["dataset", "category", "split"]).size().unstack(fill_value=0))
    RB.stage_perception(); RB.stage_centre(); RB.stage_trunk(); RB.stage_gate()

# %% [markdown]
# ### B5.2 Memory (label-free): slow memory, pair memory, camera baseline
# **BEFORE RUNNING THIS CELL: NOTHING TO CHANGE (MEMORY.* IN B1; HPO "memory" IN B6 TUNES THEM).** The slow memory must **beat copy-last** (the last completed 4 s episode's mean) at forecasting the next 8-16 s; if it does not, the slow states carry nothing beyond A's and B's premise fails: stop and report. The same bar applies to the pair memory. The camera baseline is fitted on training states only.

# %%
if RB is not None:
    mem_rep = RB.stage_memory(); print({k: v for k, v in mem_rep.items() if k != "history"})

# %% [markdown]
# ### B5.3 Slow dictionary and discovery (the first place B reads onset labels)
# **BEFORE RUNNING THIS CELL: NOTHING TO CHANGE. AFTERWARDS TWO PEOPLE FILL `naming_sheet_slow.csv` (NAME_A, NAME_B) BLIND TO THE STATISTICS; A SLOW FEATURE IS NAMED ONLY WHEN BOTH WROTE THE SAME NAME; NO LANGUAGE MODEL MAY INVENT NAMES.** Same protocol as A (matched controls, shuffled-onset negative control, replication, style residual). **If nothing survives, that is the result**: the early-warning score then uses only surprise, speed, camera and pair memory (the "no slow features" ablation shows how much that is worth).

# %%
if RB is not None:
    sd = RB.stage_slow_sae()
    for c in (sd.get("cards") or [])[:10]: print(f"slow feature {c['feature']:5d} earliest lead {c['earliest_lead_s']:.1f}s reliability {c['reliability']:.2f}")

# %% [markdown]
# ### B5.4 Early-warning score (multiple-instance ranking)
# **BEFORE RUNNING THIS CELL: NOTHING TO CHANGE (EARLY.* IN B1).** One model per seed in `SEEDS`. Positive bags are the pre-onset windows `[T_e - pre_window_s, T_e)`; negative bags are Normal clips and the early part of positive clips. Check that every positive clip with a usable onset produced a bag (the assert tells you when not).

# %%
if RB is not None:
    RB.stage_early()

# %% [markdown]
# ### B5.5 Threshold, WATCH level and the supported-lead table
# **BEFORE RUNNING THIS CELL: `CONFIG["ALERT"]["FAR_PER_HOUR_BUDGET"]` MUST BE SET.** The ALERT threshold is the lowest tau whose false alarms per hour on **validation Normal footage** stay within the budget on the **sustained** score (above tau for 8 s in a row, then a 30 s cooldown); WATCH sits between the normal median and tau. Never on the test set.

# %%
if RB is not None:
    RB.cfg["ALERT"]["FAR_PER_HOUR_BUDGET"] = CONFIG["ALERT"]["FAR_PER_HOUR_BUDGET"]; tau_b = RB.stage_threshold_b()

# %% [markdown]
# ### B5.6 The final test (touched once) and the cards
# **BEFORE RUNNING THIS CELL: ALL TUNING MUST BE FINISHED. IT REFUSES TO RUN TWICE.** Reports Lead-Time AUC on the full grid and on the grid up to the largest **supported** lead (leads the data does not support are not claimed), per-lead recall for supported leads, the supported-lead table, every baseline under the same protocol (style-only, length-only, camera-only, Algorithm 1, hand-feature GBM, and A's readout if A was run), ablations if `RUN.ablations` is on, and the women-focused crime slices. A model counts only if it beats the style-only, length-only and camera-only baselines and holds across datasets.

# %%
if RB is not None:
    test_b = RB.stage_test_b(); print(json.dumps({k: v for k, v in test_b.items() if k in ("supported_leads_A", "max_supported_lead_A")}, indent=1, default=_json_default))
    cards_b, dele_b = RB.stage_explain_b(); print("deletion check:", dele_b)

# %% [markdown]
# ### B5.7 Results, figures, tables and the final HTML report
# **BEFORE RUNNING THIS CELL: B5.6 (THE TEST AND THE CARDS) MUST BE DONE; ALL TUNING MUST BE FINISHED. THE REPORT ONLY PRESENTS THE SINGLE TEST PASS.** Same engine and definitions as A's S18.9, written under `<DRIVE>/<RESULTS_DIR>/archB/<RUN_NAME>/` (a different folder from A): `overall/report.html`, `metrics.json`, `tables/`, `figures/`, `captions.md`, `per_video_summary.csv`, and `per_video/<video_id>/` (`result.json`, `series.csv` with the score, the 0 / 1 / 2 normal-watch-alert state, camera score, surprise and latent speed, and `timeline.png`). B adds the supported-lead table, per-lead recall for supported leads and the ablations. Set `SHOW_REPORT_HTML_B = True` to render the page inline. Compare with A using `compare_runs` (A's S18.10 shows how).

# %%
SHOW_REPORT_HTML_B = False
if RB is not None and getattr(RB, "test_sets", None) is not None:
    metrics_B = RB.stage_report()
    print("report:", RB.p("overall", "report.html"), "| per-video:", RB.p("per_video"))
    if SHOW_REPORT_HTML_B and _HTML is not None: _display(_HTML(RB.reporter.html_text))
else:
    print("B5.7: run B5.6 first (the report presents the test pass).")

# %% [markdown]
# ## B6. Hyperparameter search for B (free T4)
# **BEFORE RUNNING THIS CELL: `HPO["on"]=True` IN S1 AND THE STAGE BEFORE THE ONE YOU TUNE DONE. SET `HPO["stage"]` TO "memory", THEN "slow_sae", THEN "early" (UPSTREAM FIRST; A's STAGES "predictor", "sae", "readout" ARE TUNED IN A'S S19 CELL). NEVER ON THE TEST SET.** Random search with successive halving, resumable (SQLite on Drive), the simplest setting within one standard error of the best. The value of each trial is the metric of **that stage only**: memory = validation forecast loss, slow_sae = 1 - variance explained + dead share, early = validation ranking loss.

# %%
if RB is not None and CONFIG["HPO"]["on"] and CONFIG["HPO"]["stage"] in ("memory", "slow_sae", "early"):
    st = CONFIG["HPO"]["stage"]; space = CONFIG["HPO_SPACE"][st]; url = CONFIG["HPO"]["storage"] or f"sqlite:///{(RB.root / 'hpo_b.db').as_posix()}"
    def _objb(params, epochs):
        c = copy.deepcopy(RB.cfg); c["TRAIN"]["epochs"] = epochs
        if st == "memory":
            c["MEMORY"].update({k: v for k, v in params.items() if k in c["MEMORY"]}); _, rep = stage_slow_memory(RB.states, RB.ids("train"), RB.ids("val"), c, ckpt=None, log=lambda *_: None); return rep["best_val"]
        if st == "slow_sae":
            c["SAE"] = dict(c["MEMORY"]["SAE"], **{k: v for k, v in params.items() if k in c["MEMORY"]["SAE"]}); sts = {v: dict(h=RB.H[v], valid=RB.states[v]["valid"]) for v in RB.H}; _, hh = stage2_sae(sts, RB.ids("train"), c, ckpt=None, log=lambda *_: None); return 1.0 - hh["var_explained"] + hh["dead_frac"]
        _, h = train_early(RB.ewd_tr, c, seed=0, ckpt=None, log=lambda *_: None, overrides=params, val=RB.ewd_va); return min(x["val"] for x in h)
    hb = run_hpo(space, _objb, RB.cfg, storage=url, study_name=f"{CONFIG['HPO']['study']}_b_{st}", seed=CONFIG["SEEDS"][0]); sb = pick_simplest_within_se(hb["rows"], lambda p: sum(abs(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else 0 for v in p.values()))
    print("best setting (simplest within one SE):", sb["params"], "value", round(sb["value"], 4), "\nCopy it into CONFIG (B1 or S1), then re-run the stages after it.")
else:
    print("B6: HPO is off, or the stage is not one of memory / slow_sae / early, or the run was not started.")

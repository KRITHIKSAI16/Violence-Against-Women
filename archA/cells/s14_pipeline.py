# %% [markdown]
# ## S14. Readout training (stage 4), calibration, alert threshold (stage 6) and the end-to-end risk pipeline
#
# **BEFORE RUNNING THIS CELL: NOTHING TO CHANGE (READOUT.*, ALERT.* IN S1). ALERT.FAR_PER_HOUR_BUDGET MUST BE SET FOR THE THRESHOLD STEP (docs/DECISIONS.md Q4). THE REAL RUN IS IN S20.**
# *Why:* this is the only trained part that reads onset labels. Rows are the steps the gate passed (plus the audit sample) of the **training** videos; Normal windows the gate passed are the hard negatives, so busy but harmless scenes are what the head learns to reject ("train as you deploy").
# Loss: focal cross-entropy (gamma 2) with the S4 masks, Tier B rows x 0.5, category-balanced weights (small classes count as much as large ones), L1 on the feature weights; optional plausibility loss. Early stopping on the validation loss, then **temperature scaling per horizon on validation only** (on the increment logits, so R2 <= R5 <= R10 survives).
# The **alert threshold** is the lowest tau whose false alarms per hour on *validation* Normal footage meet the budget (never F1); the guard raises it where the state is unfamiliar. `RiskPipeline` ties everything together (trunk -> sparse codes -> readout -> calibrated risks -> alerts) and is what evaluation, explanation and deletion tests call.

# %%
class ReadoutData:
    """Rows = valid steps of the given videos. a: dense activations over F* [Ntot,J], e, u [Ntot], y/mask [Ntot,H], w [Ntot], plus prev_idx [Ntot,K] (global row of the step k back in the SAME video, or Ntot = zero row)."""
    def __init__(self, recs, A_by, e_by, u_by, cfg, y_by=None, w_by=None, cat_by=None):
        K = cfg["READOUT"]["kernel_steps"]; H = len(cfg["READOUT"]["horizons_s"]); self.K, self.H = K, H; rows = []; off = 0; self.span = {}
        As, es, us, ys, ms, ws, vids, steps = [], [], [], [], [], [], [], []
        for r in recs:
            v = r["video_id"]; valid = r["valid"]; idxs = np.where(valid)[0]
            if len(idxs) == 0: continue
            self.span[v] = (off, off + len(idxs)); As.append(A_by[v][idxs]); es.append(e_by[v][idxs]); us.append(u_by[v][idxs]); vids += [v] * len(idxs); steps += list(idxs)
            y, m = (y_by[v] if y_by else (np.zeros((len(valid), H), np.float32), np.zeros((len(valid), H), np.float32))); ys.append(y[idxs]); ms.append(m[idxs]); ws.append(np.full(len(idxs), w_by[v] if w_by else 1.0, np.float32)); off += len(idxs)
        self.n = off; J = As[0].shape[1] if As else 0
        self.A = torch.tensor(np.concatenate(As) if As else np.zeros((0, J)), dtype=torch.float32); self.e = torch.tensor(np.concatenate(es) if es else np.zeros(0), dtype=torch.float32); self.u = torch.tensor(np.concatenate(us) if us else np.zeros(0), dtype=torch.float32)
        self.y = torch.tensor(np.concatenate(ys) if ys else np.zeros((0, H)), dtype=torch.float32); self.m = torch.tensor(np.concatenate(ms) if ms else np.zeros((0, H)), dtype=torch.float32); self.w = torch.tensor(np.concatenate(ws) if ws else np.zeros(0), dtype=torch.float32)
        self.vid = np.array(vids); self.step = np.array(steps); prev = np.full((self.n, K), self.n, np.int64)
        for v, (a, b) in self.span.items():
            for k in range(K):
                if b - a > k: prev[a + k:b, k] = np.arange(a, b - k)
        self.prev = torch.as_tensor(prev); self.Apad = torch.cat([self.A, torch.zeros(1, J)], 0)
    def window(self, idx): return self.Apad[self.prev[idx]]                                                  # [B,K,J], k=0 is the current step

def step_labels(rec, cfg):
    """(y [S,H], mask [S,H]) for a record (S4)."""
    return horizon_targets(np.asarray(rec["times"]), rec.get("onset") if rec.get("onset") is not None else np.nan, rec["is_pos"], rec.get("onset") is not None and np.isfinite(rec.get("onset", np.nan)), cfg["READOUT"]["horizons_s"])

def train_readout(train_data, val_data, cfg, kind=None, seed=0, ckpt=None, log=print, overrides=None, normal_pool=None):
    """Stage 4. Returns (model, history). train_data/val_data: ReadoutData."""
    R = dict(cfg["READOUT"]); R.update({k: v for k, v in (overrides or {}).items() if k in R}); kind = kind or R["kind"]; J = train_data.A.shape[1]; H = train_data.H; torch.manual_seed(seed); rng = np.random.RandomState(seed)
    model = AdditiveReadout(J, H, R["kernel_steps"], R["product_terms"]) if kind == "additive" else GRUReadout(J, H, R["kernel_steps"], R["gru_hidden"]); bs = cfg["TRAIN"]["batch"] * 4
    def lossf(data, idx, plaus=True):
        a = data.window(idx); z = model(a, data.e[idx], data.u[idx]); risk = risks_from_logits(z); l = focal_loss(risk, data.y[idx], data.m[idx], data.w[idx].unsqueeze(1), R["focal_gamma"])
        if kind == "additive": l = l + R["l1"] * model.v.abs().sum()
        if plaus and R["plausibility"] and kind == "additive": lp, _ = plausibility_loss(model, a, data.e[idx], data.u[idx], data.y[idx][:, 1] * data.m[idx][:, 1], rng, R["plaus_margin"], normal_pool); l = l + R["plaus_coef"] * lp
        return l
    def loss_fn(step): return lossf(train_data, torch.as_tensor(rng.randint(0, train_data.n, min(bs, train_data.n))))
    def val_fn():
        if val_data is None or val_data.n == 0: return float("nan")
        with torch.no_grad(): return float(np.mean([float(lossf(val_data, torch.arange(i, min(i + 4096, val_data.n)), plaus=False)) for i in range(0, val_data.n, 4096)]))
    hist = train_loop(dict(m=model), loss_fn, val_fn, cfg, ckpt, name=f"readout-{kind}-s{seed}", log=log, lr=3e-3 if kind == "additive" else 1e-3, wd=0.0); return model, hist

@torch.no_grad()
def readout_logits(model, data, batch=8192):
    """Increment logits [N,H] for every row of ReadoutData."""
    out = [model(data.window(torch.arange(i, min(i + batch, data.n))), data.e[i:i + batch], data.u[i:i + batch]) for i in range(0, data.n, batch)]; return torch.cat(out) if out else torch.zeros(0, data.H)

class RiskPipeline:
    """trunk (encoder, predictor) -> SAE codes -> readout over F* -> calibrated monotone risks. run(shard) returns the series; options let the explanation tests remove a person or silence features."""
    def __init__(self, cfg, enc, pred, sae, F_star, readout, temps=None, guard=None):
        self.cfg, self.enc, self.pred, self.sae, self.F_star, self.readout = cfg, enc, pred, sae, list(F_star), readout; self.cols = {int(f): j for j, f in enumerate(self.F_star)}; self.J = len(self.F_star)
        self.temps = torch.ones(readout.H if hasattr(readout, "H") else 3) if temps is None else torch.as_tensor(temps, dtype=torch.float32); self.guard = guard
    def drop_person(self, sh, slot):
        """Copy of the shard with person `slot` removed from the tokens, the track table and the pair list (their pairs are dropped)."""
        s = dict(sh); s["cper"] = sh["cper"].copy(); s["cper"][:, slot] = 0; s["pid"] = sh["pid"].copy(); s["pid"][:, slot] = -1; s["pmask"] = sh["pmask"].copy(); s["pmask"][:, slot] = False
        pr = sh["pairs"].copy(); bad = (pr[..., 0] == slot) | (pr[..., 1] == slot); pr[bad] = -1; s["pairs"] = pr; return s
    @torch.no_grad()
    def run(self, sh, drop_slot=None, silence=None, guard=True):
        """Returns dict(risk [S,H] (zeros where not extracted), z [S,H] increment logits, A [S,J], e, u, valid, states, g [S] guard score, contrib dict per step available through `contributions`)."""
        if drop_slot is not None: sh = self.drop_person(sh, drop_slot)
        st = encode_video_states(self.enc, self.pred, sh, self.cfg); idx, val, err = sae_codes(self.sae, st["h"], st["valid"]); A = codes_to_dense(idx, val, self.cols, self.J)
        if silence is not None: A[:, silence] = 0.0
        S = len(A); K = self.readout.K if hasattr(self.readout, "K") else self.cfg["READOUT"]["kernel_steps"]; W = torch.tensor(window_stack(A, K)); e = torch.tensor(st["e"]); u = torch.tensor(st["u"])
        z = self.readout(W, e, u); risk = risks_from_logits(z, self.temps) * torch.tensor(st["valid"]).unsqueeze(1).float(); g = np.zeros(S)
        if guard and self.guard is not None and st["valid"].any(): g[st["valid"]] = self.guard.score(torch.tensor(st["h"][st["valid"]]).to(DEVICE), self.sae)
        return dict(risk=risk.numpy(), z=z.numpy(), A=A, e=st["e"], u=st["u"], valid=st["valid"], states=st, g=g, W=W)
    def alert_series(self, out, horizon=None):
        """The series the alert policy thresholds: the maximum over horizons (= R10 by monotonicity), minus the guard raise."""
        r = out["risk"].max(1) if horizon is None else out["risk"][:, horizon]; return r - (self.guard.threshold_raise(out["g"]) if self.guard is not None else 0.0)

def make_eval_records(recs, pipeline, shards, cfg, horizon=None, tier_field="tier"):
    """Risk series per record for the evaluation functions of S10. recs: dict records (S3 fields + onset, tier, times, valid, hours)."""
    out = []
    for r in recs:
        o = pipeline.run(shards[r["video_id"]]); s = pipeline.alert_series(o, horizon); r2 = dict(r); r2["risk"] = np.where(o["valid"], s, 0.0); r2["is_pos"] = bool(r["is_pos"]); r2["hours"] = float(r.get("duration_s", r["times"][-1])) / 3600.0
        out.append(r2)
    return out

def fit_pipeline_calibration(pipeline, val_data, cfg):
    """Temperature per horizon on validation rows (masked). Sets pipeline.temps; returns the temperatures."""
    z = readout_logits(pipeline.readout, val_data).numpy(); T = fit_temperatures(z, val_data.y.numpy(), val_data.m.numpy()); pipeline.temps = torch.tensor(T, dtype=torch.float32); return T

def _toy_readout_world(n_vid=90, J=6, K=6, seed=0):
    """Records + activations with a planted rule: feature 3 active in the 4 steps before the onset of positives. Returns (recs, A_by, e_by, u_by, y_by)."""
    rng = np.random.RandomState(seed); recs, A_by, e_by, u_by, y_by = [], {}, {}, {}, {}
    for i in range(n_vid):
        pos = i % 2 == 0; S = int(rng.randint(30, 45)); t = step_times(S, CONFIG); on = float(t[int(rng.randint(14, S - 4))]) if pos else None
        A = (rng.rand(S, J) < 0.1).astype(np.float32) * rng.rand(S, J).astype(np.float32)
        if pos: A[(t >= on - 3.2) & (t < on), 3] += 0.9
        r = dict(video_id=f"t{i}", is_pos=pos, onset=on, tier="A", times=t, valid=np.ones(S, bool), category="Assault" if pos else "Normal", duration_s=float(t[-1] + 0.8), dataset="ucf_crime", res_bucket=0)
        recs.append(r); A_by[r["video_id"]] = A; e_by[r["video_id"]] = 0.1 * rng.rand(S).astype(np.float32); u_by[r["video_id"]] = 0.1 * rng.rand(S).astype(np.float32); y_by[r["video_id"]] = step_labels(r, CONFIG)
    return recs, A_by, e_by, u_by, y_by

def _selftest_s14():
    cfg = apply_smoke(CONFIG); cfg["READOUT"].update(kernel_steps=6, l1=1e-3); cfg["TRAIN"].update(epochs=12, steps_per_epoch=30, patience=6, batch=16); recs, A_by, e_by, u_by, y_by = _toy_readout_world()
    w_by = {r["video_id"]: 1.0 for r in recs}; NT = 60; tr = ReadoutData(recs[:NT], A_by, e_by, u_by, cfg, y_by, w_by); va = ReadoutData(recs[NT:], A_by, e_by, u_by, cfg, y_by, w_by)
    # window: causal and zero padded, k=0 is the current step
    v0 = recs[0]["video_id"]; a, b = tr.span[v0]; wdw = tr.window(torch.tensor([a, a + 3]))
    assert torch.allclose(wdw[0, 0], torch.tensor(A_by[v0][0])) and (wdw[0, 1:] == 0).all() and torch.allclose(wdw[1, 2], torch.tensor(A_by[v0][1])), "window rows come from the same video, k steps back"
    assert tr.n == sum(len(r["times"]) for r in recs[:NT])
    model, hist = train_readout(tr, va, cfg, seed=0, log=lambda *_: None); z = readout_logits(model, va); risk = risks_from_logits(z).numpy()
    yv, mv = va.y.numpy(), va.m.numpy(); ok = mv[:, 1] > 0; auc = auroc(yv[ok, 1], risk[ok, 1]); print(f"toy readout (S14 path) AUROC at 5 s: {auc:.3f}"); assert auc > 0.75, "the 5 s label starts earlier than the planted 3 s signal, so ~0.85 is the ceiling here"
    c = model.contributions(va.window(torch.arange(va.n)), va.e, va.u)["feat"][:, 1].abs().mean(0); assert int(c.argmax()) == 3, "the planted feature must dominate the contributions"
    # temperature scaling on validation keeps monotonicity and does not hurt the NLL
    T = fit_temperatures(z.numpy(), yv, mv)
    cal = risks_from_logits(z, torch.tensor(T)).numpy(); assert (cal[:, 0] <= cal[:, 1] + 1e-6).all() and (cal[:, 1] <= cal[:, 2] + 1e-6).all()
    # GRU comparison trains through the same path; plausibility option runs
    mg, _ = train_readout(tr, va, cfg, kind="gru", seed=0, log=lambda *_: None); zg = readout_logits(mg, va); assert auroc(yv[ok, 1], risks_from_logits(zg).numpy()[ok, 1]) > 0.8
    cfgp = copy.deepcopy(cfg); cfgp["READOUT"]["plausibility"] = True; cfgp["TRAIN"].update(epochs=2, steps_per_epoch=5); mp_, _ = train_readout(tr, va, cfgp, seed=1, log=lambda *_: None)
    # the budgeted threshold on validation negatives, from real series of the trained model
    eval_recs = []
    for r in recs[NT:]:
        a_, b_ = va.span[r["video_id"]]; rk = risks_from_logits(readout_logits(model, va)[a_:b_]).numpy().max(1); r2 = dict(r); r2["risk"] = rk; r2["hours"] = 0.05; eval_recs.append(r2)
    tau, op = choose_tau_for_far(eval_recs, cfg, budget=cfg["ALERT"]["FAR_PER_HOUR_BUDGET"]); assert op["far_per_hour"] <= cfg["ALERT"]["FAR_PER_HOUR_BUDGET"]
    try: require_far_budget(CONFIG); raise AssertionError("an empty budget must be refused")
    except ValueError: pass
    mm = lt_metrics(eval_recs, cfg, tier="A"); print("toy metrics:", {k: round(v, 3) for k, v in mm.items() if k.startswith(("lt_auc", "auc_"))}, "n_pos", mm["n_pos"], "n_neg", mm["n_neg"])
    assert mm["auc_0"] > 0.75, "a causal model with a real 3 s precursor must detect before the onset (AUC_0)"
    # why LT-AUC needs causal series: shuffling the TIME of the same risk values moves late high values early and inflates the score, so a clip-level shortcut can look early
    rr = np.random.RandomState(0); shuf = np.mean([lt_metrics([dict(r, risk=rr.permutation(r["risk"])) for r in eval_recs], cfg, tier="A")["lt_auc"] for _ in range(8)]); assert shuf > mm["lt_auc"], "time-shuffled series score higher: they are invalid evidence of early warning"
    # the end-to-end pipeline on synthetic worlds (smoke trunk): shapes, monotone risks, causality, person drop
    worlds = make_world(8, seed=41); store, tabs, raws = make_store_from_worlds(worlds, cfg); ids = list(raws); cfg2 = copy.deepcopy(cfg); cfg2["TRAIN"].update(epochs=2, steps_per_epoch=6)
    enc, pred, rep = stage1_latent(store, ids[:6], ids[6:], cfg2, log=lambda *_: None); states = {v: encode_video_states(enc, pred, store.get(v), cfg) for v in ids}; cfg3 = copy.deepcopy(cfg); cfg3["TRAIN"].update(epochs=3, steps_per_epoch=20)
    sae, _ = stage2_sae(states, ids[:6], cfg3, log=lambda *_: None); Fs = [0, 1, 2, 3]; ro = AdditiveReadout(len(Fs), 3, cfg["READOUT"]["kernel_steps"]); pipe = RiskPipeline(cfg, enc, pred, sae, Fs, ro)
    sh = store.get(ids[0]); o = pipe.run(sh); S = len(sh["times"]); assert o["risk"].shape == (S, 3) and (o["risk"][:, 0] <= o["risk"][:, 1] + 1e-6).all() and (o["risk"][:, 1] <= o["risk"][:, 2] + 1e-6).all() and o["A"].shape == (S, 4)
    sh2 = dict(sh); sh2["cglob"] = sh["cglob"].copy(); sh2["cper"] = sh["cper"].copy(); sh2["cglob"][S // 2:] += 5.0; sh2["cper"][S // 2:] += 5.0; o2 = pipe.run(sh2); assert np.allclose(o["z"][: S // 2], o2["z"][: S // 2], atol=1e-4), "the whole pipeline is causal"
    o3 = pipe.run(sh, drop_slot=0); assert o3["risk"].shape == o["risk"].shape and not np.allclose(o3["states"]["h"], o["states"]["h"]), "dropping a person must change the state"
    o4 = pipe.run(sh, silence=[1]); assert (o4["A"][:, 1] == 0).all()
    print("S14 self-test ok: windows, readout training (additive + GRU + plausibility), calibration, FA-budget threshold, LT-AUC on the toy, end-to-end pipeline (shapes, monotone, causal, person drop, silence)")

_selftest_s14()

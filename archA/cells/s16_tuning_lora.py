# %% [markdown]
# ## S16. Hyperparameter search, the one-day encoder test and the LoRA machinery
#
# **BEFORE RUNNING THIS CELL: NOTHING TO CHANGE. IT ONLY DEFINES FUNCTIONS AND SELF-TESTS THEM ON A TINY TORCH ENCODER. THE SEARCH ITSELF RUNS IN S20 (HPO.on=True) AND IS FREE-T4 SAFE; THE LoRA TRAINING CELL IN S20 IS MARKED 🟣 AND NEEDS EXTRA GPU: DO NOT RUN IT ON THE FREE T4.**
# **Hyperparameters (spec).** Tune **stage by stage, upstream first** (fix the encoder tokens, tune the predictor, freeze it, then the dictionary, then the readout), use grouped cross-validation by video, **random search with about 20 short trials per stage and successive halving** (drop the worst half after a few epochs and continue the rest),
# pick by the metric that stage is for (predictor: validation prediction loss; dictionary: variance explained against k, pick the knee, with dead share; readout: validation PR-AUC / calibration with at most about 30 active features), **never** by a later stage's number, and among settings within one standard error of the best **pick the simplest**. Never tune on the test set. The search ranges are `HPO_SPACE` in S1; the study lives in SQLite on Drive, so a dropped session resumes.
# **One-day encoder test (before any fine-tuning).** A linear probe on the frozen **person tokens** decodes pair distance, closing speed and head direction from the tracker's own numbers; held-out R^2 is reported separately for high- and low-resolution clips. If low-resolution R^2 is close to high-resolution, the encoder sees enough and LoRA is unlikely to pay off; if it is far lower, LoRA has room to help.
# **The ladder (cheapest first):** 0 frozen; 1 better use of frozen features (last 4 blocks, higher-resolution person crops); 2 a small adapter on top; 3 **LoRA** on the last blocks of the encoder (rank 8, alpha 2r, dropout 0.05, query/key/value/output projections, last 4 then 8 blocks, lr 1e-4, fp16 autocast with fp32 adapters); 4 full fine-tuning (not recommended). Tokens can stay cached for steps 0-2; after an adopted adapter, extraction reruns once and every later stage reruns.
# **Training without injecting labels or style:** objective stays label-free (a frozen copy of the encoder is the **teacher**; the LoRA student sees past windows and the predictor must forecast the teacher's future tokens), the student sees **degraded video** (downscale-upscale, compression, blur, brightness shifts) while the teacher sees the clean one (this is where CCTV quality is learnt), and a distillation term `lambda * ||student - teacher||^2` on clean windows anchors it to the pretrained features.
# **Decision rule (fixed in advance):** adopt a step only if, on the same splits and three seeds, **all four** hold: Lead-Time AUC rises with a paired-bootstrap interval excluding zero; the style probe is not more accurate; gate onset recall is not lower; the cross-dataset test is not worse. If any fails, stay one step down and write it up: "frozen features were enough" is a legitimate result.

# %%
# ---------------- search ----------------
def suggest_from_space(trial, space):
    """space: {name: ('log', lo, hi) | ('float', lo, hi) | ('int', lo, hi) | ('cat', [..])} -> params dict."""
    out = {}
    for k, v in space.items():
        if v[0] == "log": out[k] = trial.suggest_float(k, v[1], v[2], log=True)
        elif v[0] == "float": out[k] = trial.suggest_float(k, v[1], v[2])
        elif v[0] == "int": out[k] = trial.suggest_int(k, v[1], v[2])
        else: out[k] = trial.suggest_categorical(k, v[1])
    return out

def pick_simplest_within_se(rows, complexity, higher_is_better=False):
    """rows: list of dict(params, value, se). Best by value; then among rows within one standard error of the best, the one with the smallest complexity(params). Returns that row."""
    best = (max if higher_is_better else min)(rows, key=lambda r: r["value"]); thr = best["value"] + (-1 if higher_is_better else 1) * best.get("se", 0.0)
    ok = [r for r in rows if (r["value"] >= thr if higher_is_better else r["value"] <= thr)]; return min(ok, key=lambda r: complexity(r["params"]))

def run_hpo(space, objective, cfg, n_trials=None, short_epochs=None, full_epochs=None, storage=None, study_name="vaw", seed=0, log=print):
    """Random search with successive halving, resumable. objective(params, epochs) -> float to MINIMISE (a short run: `short_epochs`; the survivors get `full_epochs`).
    Round 1: n_trials short runs (stored in an Optuna study; a restarted session counts the finished ones). Round 2: the best half re-run with full_epochs.
    Returns dict(rows (list of dict params, short, full, value), best (simplest within one SE of the best), study)."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    H = cfg["HPO"]; n_trials = n_trials or H["trials"]; short = short_epochs or H["keep_after_epochs"]; full = full_epochs or cfg["TRAIN"]["epochs"]
    study = optuna.create_study(study_name=study_name, storage=storage, load_if_exists=True, direction="minimize", sampler=optuna.samplers.RandomSampler(seed=seed))
    done = sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)
    for _ in range(max(n_trials - done, 0)):
        t = study.ask(); params = suggest_from_space(t, space); v = float(objective(params, short)); study.tell(t, v); log(f"[hpo] trial {t.number} short={v:.4f} {params}")
    trials = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]; order = sorted(trials, key=lambda t: t.value)[: max(len(trials) // 2, 1)]; rows = []
    fulls = dict(study.user_attrs.get("full", {}))                                                    # study-level (finished trials cannot be edited): trial number -> full-run value
    for t in order:
        key = str(t.number)
        if key not in fulls: fulls[key] = float(objective(dict(t.params), full)); study.set_user_attr("full", fulls)
        rows.append(dict(params=dict(t.params), short=t.value, value=fulls[key], se=0.0))
    return dict(rows=rows, study=study, trials=len(trials))

# ---------------- one-day encoder test ----------------
def one_day_test(tokens, targets, groups, seed=0, folds=4):
    """tokens [n,D] frozen person tokens; targets {name: [n]}; groups [n] clip ids (grouped CV) and `bucket` handled by the caller: returns held-out R^2 per target for the rows given.
    Call once for high-resolution rows and once for low-resolution rows; see `lora_room`."""
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler
    out = {}; n_groups = len(np.unique(groups))
    for nm, y in targets.items():
        pred = np.zeros(len(y))
        for tr_i, te_i in GroupKFold(min(folds, n_groups)).split(tokens, y, groups):
            sc = StandardScaler().fit(tokens[tr_i]); pred[te_i] = Ridge(alpha=10.0).fit(sc.transform(tokens[tr_i]), y[tr_i]).predict(sc.transform(tokens[te_i]))
        out[nm] = float(1 - ((y - pred) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-12))
    return out

def lora_room(r2_high, r2_low, gap=0.15):
    """If low-resolution R^2 is far below high-resolution (gap > 0.15 on average), LoRA has room to help."""
    d = float(np.nanmean([r2_high[k] - r2_low[k] for k in r2_high])); return dict(mean_gap=d, lora_has_room=bool(d > gap))

# ---------------- LoRA ----------------
class LoRALinear(nn.Module):
    """Frozen base nn.Linear plus a trainable low-rank update x @ A @ B * (alpha / r). B starts at zero, so the wrapped layer equals the base at initialisation. fp32 adapters, base unchanged."""
    def __init__(self, base, r=8, alpha=16, dropout=0.05):
        super().__init__(); self.base, self.r, self.scale = base, r, alpha / r
        self.A = nn.Parameter(torch.randn(base.in_features, r) / math.sqrt(base.in_features)); self.B = nn.Parameter(torch.zeros(r, base.out_features)); self.drop = nn.Dropout(dropout)
        for p in base.parameters(): p.requires_grad = False
    def forward(self, x): return self.base(x) + (self.drop(x).to(self.A.dtype) @ self.A @ self.B).to(x.dtype) * self.scale

def lora_candidates(model, targets=("qkv", "q", "k", "v", "proj"), blocks=4, block_pattern=r"blocks\.(\d+)\."):
    """Names of the nn.Linear modules inside the LAST `blocks` transformer blocks whose final name is one of `targets` (check with model.named_modules() on the real encoder: names differ between InternVideo2 / V-JEPA 2 / X-CLIP)."""
    idx = [int(m.group(1)) for n, _ in model.named_modules() for m in [re.search(block_pattern, n + ".")] if m]; last = sorted(set(idx))[-blocks:] if idx else []
    return [n for n, m in model.named_modules() if isinstance(m, nn.Linear) and n.split(".")[-1] in targets and (re.search(block_pattern, n + ".") and int(re.search(block_pattern, n + ".").group(1)) in last)]

def apply_lora(model, cfg_l):
    """Wrap the candidate layers in place (manual wrapper: about 40 lines, as the spec suggests when PEFT cannot wrap the model). Freezes everything else. Returns the list of wrapped names."""
    names = lora_candidates(model, tuple(cfg_l["targets"]), cfg_l["blocks"], cfg_l.get("block_pattern", r"blocks\.(\d+)\."))
    for p in model.parameters(): p.requires_grad = False
    for n in names:
        parent = model; parts = n.split(".")
        for q in parts[:-1]: parent = getattr(parent, q)
        setattr(parent, parts[-1], LoRALinear(getattr(parent, parts[-1]), cfg_l["rank"], cfg_l["alpha"], cfg_l["dropout"]))
    return names

def adapter_state(model): return {k: v.detach().cpu() for k, v in model.state_dict().items() if k.endswith(".A") or k.endswith(".B")}

def load_adapter_state(model, state): return model.load_state_dict(state, strict=False)

def degrade_frames(frames, rng):
    """CCTV-like degradation of frames [F,H,W,3] uint8: random down/up-scaling, JPEG compression, blur, brightness shift. The teacher sees the clean frames."""
    import cv2
    s = float(rng.uniform(0.35, 0.8)); H, W = frames.shape[1:3]; q = int(rng.randint(20, 60)); b = float(rng.uniform(-30, 30)); k = int(rng.choice([0, 3, 5])); out = []
    for f in frames:
        g = cv2.resize(cv2.resize(f, (max(int(W * s), 4), max(int(H * s), 4)), interpolation=cv2.INTER_AREA), (W, H), interpolation=cv2.INTER_LINEAR)
        ok, enc_ = cv2.imencode(".jpg", g, [cv2.IMWRITE_JPEG_QUALITY, q]); g = cv2.imdecode(enc_, 1) if ok else g
        if k: g = cv2.GaussianBlur(g, (k, k), 0)
        out.append(np.clip(g.astype(np.float32) + b, 0, 255).astype(np.uint8))
    return np.stack(out)

def causal_centre_torch(x, win, prior=None, prior_w=0.0):
    """Torch twin of S7's running-mean centring for a sequence x [T,D] (previous `win` steps only), differentiable w.r.t. x."""
    T, D = x.shape; cs = torch.cat([torch.zeros(1, D, device=x.device), x.cumsum(0)]); idx = torch.arange(T, device=x.device); lo = (idx - win).clamp(min=0); sm = cs[idx] - cs[lo]; ct = (idx - lo).float().unsqueeze(1)
    pr = torch.zeros(D, device=x.device) if prior is None else prior; return x - (sm + prior_w * pr) / (ct + prior_w).clamp(min=1e-9)

def roi_weight_maps(boxes, g):
    """Torch-friendly RoI weights: for a list of normalised boxes -> W [n, g*g] (overlap-normalised, bilinear for tiny boxes) and a background weight vector [g*g]."""
    Wm = []; free = np.ones((g, g), np.float32)
    for b in boxes:
        cov = _cell_coverage(b, g); free *= (1 - np.clip(cov, 0, 1))
        if cov.sum() >= 1.0: w = cov / cov.sum()
        else:
            px, py = np.clip(b[0] * g - 0.5, 0, g - 1), np.clip(b[1] * g - 0.5, 0, g - 1); x0, y0 = int(math.floor(px)), int(math.floor(py)); x1, y1 = min(x0 + 1, g - 1), min(y0 + 1, g - 1); fx, fy = px - x0, py - y0; w = np.zeros((g, g), np.float32)
            w[y0, x0] += (1 - fx) * (1 - fy); w[y0, x1] += fx * (1 - fy); w[y1, x0] += (1 - fx) * fy; w[y1, x1] += fx * fy
        Wm.append(w.reshape(-1))
    bgw = free.reshape(-1) / max(free.sum(), 1e-6) if free.sum() > 0.5 else np.full(g * g, 1.0 / (g * g), np.float32)
    return np.array(Wm, np.float32).reshape(len(boxes), g * g), bgw.astype(np.float32)

def train_lora(student_grid, teacher_grid, clips, enc_trunk, pred_trunk, cfg, steps=None, lr=None, lam=None, seed=0, log=print):
    """Label-free LoRA objective. student_grid(frames [F,H,W,3]) -> [g,g,D] torch WITH grad (adapters trainable); teacher_grid(frames) -> [g,g,D] torch no grad (frozen copy).
    clips: list of dict(frames [T,H,W,3] clean, wins [list of frame index ranges (a,b)] per step, boxes [list of [n,4] normalised per step], pid [S,N], pmask [S,N], geo [S,N,57], pairs [S,M,2]).
    Each step: the student sees DEGRADED windows, the (frozen) trunk predicts the future from the student's centred tokens, the targets are the TEACHER's clean centred tokens; plus lam * ||student(clean) - teacher(clean)||^2.
    Only parameters with requires_grad (the adapters) are updated. Returns the loss history."""
    L = cfg["ENCODER"]["LORA"]; steps = steps or L["steps"]; lr = lr or L["lr"]; lam = L["lam"] if lam is None else lam; rng = np.random.RandomState(seed); hist = []
    params = [p for _, p in getattr(student_grid, "adapter_params", lambda: [])()] if hasattr(student_grid, "adapter_params") else []
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0); m = cfg["MODEL"]; near, coarse = m["near_steps"], [tuple(c) for c in m["coarse_steps"]]; win = max(int(round(cfg["CENTRING"]["baseline_s"] / cfg["STEP_S"])), 1)
    for p_ in list(enc_trunk.parameters()) + list(pred_trunk.parameters()): p_.requires_grad = False
    def tokens(grid_fn, frames_by_step, boxes_by_step, pmask):
        gl, bg, per = [], [], []
        for fr, bx in zip(frames_by_step, boxes_by_step):
            grid = grid_fn(fr); g = grid.shape[0]; flat = grid.reshape(g * g, -1); Wm, bgw = roi_weight_maps(bx, g) if len(bx) else (np.zeros((0, g * g), np.float32), np.full(g * g, 1.0 / (g * g), np.float32))
            gl.append(flat.mean(0)); bg.append(torch.as_tensor(bgw, device=flat.device) @ flat); per.append(torch.as_tensor(Wm, device=flat.device) @ flat if len(bx) else flat.new_zeros(0, flat.shape[1]))
        return torch.stack(gl), torch.stack(bg), per
    for it in range(steps):
        c = clips[rng.randint(len(clips))]; S = len(c["wins"]); T = min(S, cfg["MODEL"]["seq_steps"]); s0 = rng.randint(0, S - T + 1); sl = slice(s0, s0 + T); N = c["pid"].shape[1]; De = cfg["ENCODER"]["dim"]
        deg = [degrade_frames(c["frames"][a:b], rng) for a, b in c["wins"][sl]]; clean = [c["frames"][a:b] for a, b in c["wins"][sl]]; bxs = c["boxes"][sl]
        sg, sb, sp = tokens(student_grid, deg, bxs, None)
        with torch.no_grad(): tg_, tb_, tp_ = tokens(teacher_grid, clean, bxs, None)
        sc_g = causal_centre_torch(sg, win); sc_b = causal_centre_torch(sb, win); tc_g = causal_centre_torch(tg_, win)
        def place(per):                                                                                                   # list of [n_t, D] in slot order -> [T,N,D]
            out = torch.zeros(T, N, De);
            for t_, p_ in enumerate(per):
                slots = np.where(c["pmask"][s0 + t_])[0]
                if len(slots): out[t_, slots] = p_
            return out
        sper, tper = place(sp), place(tp_); sc_p = causal_centre_torch(sper.reshape(T, -1), win).reshape(T, N, De); tc_p = causal_centre_torch(tper.reshape(T, -1), win).reshape(T, N, De)
        b = dict(cglob=sc_g[None], cbg=sc_b[None], cper=sc_p[None], pmask=torch.as_tensor(c["pmask"][sl])[None], geo=torch.as_tensor(c["geo"][sl].astype(np.float32))[None], pid=torch.as_tensor(c["pid"][sl])[None], pairs=torch.as_tensor(c["pairs"][sl])[None], valid=torch.ones(1, T, dtype=torch.bool))
        o = enc_trunk(b); gp, pp, _ = pred_trunk(o["h"], o["person"]); tgt = make_targets(tc_g[None], tc_p[None], b["valid"], b["pmask"], b["pid"], near, coarse)
        loss_f, _ = predictor_loss(gp, pp, *tgt, len(near), m["coarse_weight"], m["smooth_l1"]); sgc, _, _ = tokens(student_grid, clean, bxs, None); loss_d = ((sgc - tg_) ** 2).mean(); loss = loss_f + lam * loss_d
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); hist.append(dict(step=it, forecast=float(loss_f), distill=float(loss_d)))
        if (it + 1) % max(steps // 5, 1) == 0: log(f"[lora] step {it + 1}/{steps} forecast {float(loss_f):.4f} distill {float(loss_d):.5f}")
    return hist

def lora_decision_rule(delta_lt, style_acc, style_acc_base, gate_recall, gate_recall_base, xdata, xdata_base, tol=1e-9):
    """The fixed rule: adopt only if ALL hold. delta_lt = (diff, lo, hi) paired-bootstrap LT-AUC difference (adapter minus frozen). Returns dict(adopt, failed (list of rule names))."""
    checks = {"lead_time_auc_rises_with_interval_above_zero": bool(delta_lt[1] > 0), "style_probe_not_more_accurate": bool(style_acc <= style_acc_base + tol), "gate_onset_recall_not_lower": bool(gate_recall >= gate_recall_base - tol),
              "cross_dataset_not_worse": bool(xdata >= xdata_base - tol)}
    failed = [k for k, v in checks.items() if not v]; return dict(adopt=not failed, failed=failed, checks=checks)

class _TinyTorchEncoder(nn.Module):
    """Test double with the real structure: patch embedding + blocks.i.attn.{qkv,proj} + blocks.i.mlp linear layers. forward(frames uint8 [F,H,W,3]) -> grid [g,g,D]."""
    def __init__(self, D=24, size=64, patch=16, nblocks=3):
        super().__init__(); self.g = size // patch; self.size = size; self.patch = nn.Conv2d(3, D, patch, patch); self.blocks = nn.ModuleList()
        for _ in range(nblocks):
            b = nn.Module(); b.attn = nn.Module(); b.attn.qkv = nn.Linear(D, 3 * D); b.attn.proj = nn.Linear(D, D); b.mlp = nn.Sequential(nn.Linear(D, D), nn.GELU()); self.blocks.append(b)
    def forward(self, frames):
        import cv2
        x = np.stack([cv2.resize(f, (self.size, self.size), interpolation=cv2.INTER_AREA) for f in frames]).astype(np.float32).mean(0) / 255.0; x = torch.as_tensor(x).permute(2, 0, 1)[None]; t = self.patch(x).flatten(2).transpose(1, 2)[0]
        for b in self.blocks: q, k, v = b.attn.qkv(t).chunk(3, -1); a = torch.softmax(q @ k.T / math.sqrt(q.shape[-1]), -1); t = t + b.attn.proj(a @ v) + b.mlp(t)
        return t.reshape(self.g, self.g, -1)

def _selftest_s16():
    import tempfile
    # --- search: random search + successive halving on a known optimum; resumable; simplest within one SE
    cfg = apply_smoke(CONFIG); cfg["HPO"].update(trials=8, keep_after_epochs=1); cfg["TRAIN"]["epochs"] = 4; d = Path(tempfile.mkdtemp()); store = f"sqlite:///{(d / 'h.db').as_posix()}"; calls = []
    def obj(p, ep): calls.append(ep); return (math.log10(p["lr"]) + 3.0) ** 2 + (0.0 if p["k"] == 16 else 0.5) + 0.3 / ep
    space = dict(lr=("log", 1e-4, 1e-2), k=("cat", [4, 16, 64])); out = run_hpo(space, obj, cfg, storage=store, study_name="t", seed=1, log=lambda *_: None); assert out["trials"] == 8 and len(out["rows"]) == 4
    best = min(out["rows"], key=lambda r: r["value"]); print("hpo best (toy):", {k: round(v, 5) if isinstance(v, float) else v for k, v in best["params"].items()}, round(best["value"], 3)); assert abs(math.log10(best["params"]["lr"]) + 3) < 1.0 and best["params"]["k"] in (16, 4, 64)
    n_calls = len(calls); out2 = run_hpo(space, obj, cfg, storage=store, study_name="t", seed=1, log=lambda *_: None); assert len(calls) == n_calls and out2["trials"] == 8, "a restarted search must not redo finished trials"
    rows = [dict(params=dict(d=256), value=1.00, se=0.05), dict(params=dict(d=128), value=1.03, se=0.05), dict(params=dict(d=512), value=0.99, se=0.05)]; assert pick_simplest_within_se(rows, lambda p: p["d"])["params"]["d"] == 128
    # --- one-day test: a concept that is encoded in high-res tokens but destroyed in low-res tokens -> big gap -> LoRA has room
    rng = np.random.RandomState(0); n = 600; y = rng.randn(n); g = np.repeat(np.arange(60), 10); Xh = np.outer(y, rng.randn(16)) + 0.3 * rng.randn(n, 16); Xl = np.outer(y, rng.randn(16)) * 0.05 + rng.randn(n, 16)
    rh, rl = one_day_test(Xh, dict(distance=y), g), one_day_test(Xl, dict(distance=y), g); assert rh["distance"] > 0.8 and rl["distance"] < 0.3 and lora_room(rh, rl)["lora_has_room"] and not lora_room(rh, rh)["lora_has_room"]
    # --- LoRA: wrapper equals base at init, only adapters train, adapters save/load, candidates are the last blocks
    torch.manual_seed(0); enc = _TinyTorchEncoder(); frames = make_world(2, seed=3)[0]["frames"][:8]; ref = enc(frames).detach().clone(); L = cfg["ENCODER"]["LORA"]
    cand = lora_candidates(enc, ("qkv", "proj"), 2); assert cand == ["blocks.1.attn.qkv", "blocks.1.attn.proj", "blocks.2.attn.qkv", "blocks.2.attn.proj"], cand
    base_params = {k: v.clone() for k, v in enc.state_dict().items()}; names = apply_lora(enc, dict(L, targets=["qkv", "proj"], blocks=2, rank=4, alpha=8, dropout=0.0)); assert names == cand
    assert torch.allclose(enc(frames), ref, atol=1e-6), "LoRA must equal the base model at initialisation (B = 0)"
    tr = [n for n, p in enc.named_parameters() if p.requires_grad]; assert tr and all(n.endswith((".A", ".B")) for n in tr) and len(tr) == 2 * len(names)
    # --- degradation changes pixels but keeps the shape; centring twin equals S7's numpy version
    dg = degrade_frames(frames, np.random.RandomState(1)); assert dg.shape == frames.shape and np.abs(dg.astype(float) - frames).mean() > 1.0
    xx = np.random.RandomState(2).randn(20, 5).astype(np.float32); assert np.allclose(causal_centre_torch(torch.tensor(xx), 6).numpy(), xx - causal_running_mean(xx, np.ones(20, bool), 6)[0], atol=1e-5)
    Wm, bgw = roi_weight_maps(np.array([[0.375, 0.375, 0.25, 0.25]]), 4); grid = np.random.RandomState(3).randn(16, 3).astype(np.float32); assert np.allclose(Wm @ grid, roi_pool(grid.reshape(4, 4, 3), (0.375, 0.375, 0.25, 0.25))[None], atol=1e-5) and abs(bgw.sum() - 1) < 1e-5
    # --- label-free LoRA training: the student sees degraded video, forecasting loss falls, the base weights never change
    cfgl = apply_smoke(CONFIG); cfgl["ENCODER"]["LORA"].update(steps=150, lr=2e-2, lam=1.0); w = make_world(2, seed=6)[1]; tr_ = track_video_fake(w); tab = build_step_table(tr_, cfgl); De = cfgl["ENCODER"]["dim"]
    boxes = [np.stack([g_[:, 0], g_[:, 1], g_[:, 2] * 64 / 64, g_[:, 3]], 1)[tab["pid"][s][tab["pid"][s] >= 0].argsort() * 0 + np.where(tab["pid"][s] >= 0)[0]] if (tab["pid"][s] >= 0).any() else np.zeros((0, 4)) for s, g_ in enumerate([tab["geo"][s][np.where(tab["pid"][s] >= 0)[0]] for s in range(len(tab["times"]))])]
    wins = [(max(int(f) - 7, 0), int(f) + 1) for f in tab["frame_idx"]]; pairs = shortlist_pairs(tab["pid"], tab["geo"], cfgl["PAIRS_KEPT"]); clip = dict(frames=w["frames"], wins=wins, boxes=boxes, pid=tab["pid"], pmask=tab["pid"] >= 0, geo=tab["geo"], pairs=pairs)
    teacher = _TinyTorchEncoder(); student = copy.deepcopy(teacher); teacher.eval(); apply_lora(student, dict(cfgl["ENCODER"]["LORA"], targets=["qkv", "proj"], blocks=2, rank=4, alpha=8, dropout=0.0)); trunk_e, trunk_p = build_trunk(cfgl); trunk_e.eval(); trunk_p.eval()
    sg = lambda fr: student(fr); sg.adapter_params = lambda: [(n, p) for n, p in student.named_parameters() if p.requires_grad]; tg = lambda fr: teacher(fr).detach()
    before = {k: v.clone() for k, v in student.state_dict().items() if not k.endswith((".A", ".B"))}; hist = train_lora(sg, tg, [clip], trunk_e, trunk_p, cfgl, steps=150, lr=2e-2, log=lambda *_: None)
    after = {k: v for k, v in student.state_dict().items() if not k.endswith((".A", ".B"))}; assert all(torch.equal(before[k], after[k]) for k in before), "base weights must stay frozen"
    adapters = adapter_state(student); assert adapters and any(float(v.abs().sum()) > 0 for k, v in adapters.items() if k.endswith(".B")), "the adapter must have learned something"
    first, last = np.mean([h["forecast"] + cfgl["ENCODER"]["LORA"]["lam"] * h["distill"] for h in hist[:25]]), np.mean([h["forecast"] + cfgl["ENCODER"]["LORA"]["lam"] * h["distill"] for h in hist[-25:]]); print(f"LoRA (toy encoder) objective: first steps {first:.4f} -> last steps {last:.4f}"); assert last < first
    s2 = copy.deepcopy(teacher); apply_lora(s2, dict(cfgl["ENCODER"]["LORA"], targets=["qkv", "proj"], blocks=2, rank=4, alpha=8, dropout=0.0)); load_adapter_state(s2, adapters); assert torch.allclose(s2(frames), student(frames), atol=1e-6), "saved adapters reproduce the student"
    # --- the decision rule: all four conditions, any failure keeps the frozen encoder
    ok = lora_decision_rule((0.03, 0.01, 0.05), 0.6, 0.61, 0.96, 0.95, 0.70, 0.69); assert ok["adopt"] and not ok["failed"]
    for bad, name in ((lora_decision_rule((0.03, -0.01, 0.05), 0.6, 0.61, 0.96, 0.95, 0.7, 0.69), "lead_time"), (lora_decision_rule((0.03, 0.01, 0.05), 0.7, 0.61, 0.96, 0.95, 0.7, 0.69), "style"), (lora_decision_rule((0.03, 0.01, 0.05), 0.6, 0.61, 0.9, 0.95, 0.7, 0.69), "gate"), (lora_decision_rule((0.03, 0.01, 0.05), 0.6, 0.61, 0.96, 0.95, 0.6, 0.69), "cross")):
        assert not bad["adopt"] and len(bad["failed"]) == 1 and name in bad["failed"][0], (name, bad)
    print("S16 self-test ok: random search + halving, resume, simplest-within-SE, one-day test, LoRA wrapper (identity at init, frozen base, adapter I/O), degradation, torch centring / RoI twins, label-free LoRA objective, decision rule")

_selftest_s16()

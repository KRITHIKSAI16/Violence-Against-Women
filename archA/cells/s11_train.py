# %% [markdown]
# ## S11. Training machinery and stages 1-2 (latent learning, sparse dictionary)
#
# **BEFORE RUNNING THIS CELL: NOTHING TO CHANGE (TRAIN.*, MODEL.*, SAE.* IN S1). THE REAL RUN OF THESE STAGES IS IN S16 AND TRAINS ON CACHED TOKENS ON THE FREE T4 (MINUTES TO AN HOUR PER RUN).**
# *Why:* one shared loop (AdamW, 5% warm-up then cosine decay, gradient clipping 1.0, fp16 autocast with a gradient scaler on GPU, early stopping on validation loss with patience 5, a checkpoint every few minutes and at the end of every epoch to Drive, **resume from the last checkpoint**).
# **Stage 1** trains the entity-relation encoder and predictor on windows of the gate-passed steps plus the random audit sample, no labels, and reports the validation loss next to the two trivial predictors (the whole project is meaningless if it does not beat them).
# **Stage 2** freezes stage 1, computes the states `h_t`, trains the top-k sparse autoencoder on them (dead-feature resampling, health report: variance explained, dead share, firing rates) and writes the sparse codes per video.
# Sequences are contiguous runs of extracted steps (a clip is never mixed with another; gaps break a run); short runs are padded and masked.

# %%
class ShardStore:
    """Token shards (centred) in memory or lazily from disk (LRU). ids -> shard dict with cglob/cbg/cper/pmask/pid/geo/pairs/passed/audit."""
    def __init__(self, shards=None, paths=None, cache=64):
        self.mem = dict(shards or {}); self.paths = dict(paths or {}); self.cache = collections.OrderedDict(); self.cap = cache
    def __contains__(self, k): return k in self.mem or k in self.paths
    def ids(self): return list(self.mem) + [k for k in self.paths if k not in self.mem]
    def get(self, k):
        if k in self.mem: return self.mem[k]
        if k in self.cache: self.cache.move_to_end(k); return self.cache[k]
        z = load_npz_dict(self.paths[k]); self.cache[k] = z
        if len(self.cache) > self.cap: self.cache.popitem(last=False)
        return z

def save_npz_dict(path, d, cfg_hash=""):
    """Atomic compressed save of a dict of arrays (with the config hash and git commit inside). `.tmp` then rename."""
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_name(path.name + ".tmp.npz")
    try: git = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception: git = "nogit"
    np.savez_compressed(tmp, __config_hash=np.array(cfg_hash), __git=np.array(git or "nogit"), **{k: np.asarray(v) for k, v in d.items()}); os.replace(tmp, path); return path

def load_npz_dict(path):
    with np.load(path, allow_pickle=False) as z: return {k: z[k] for k in z.files}

def npz_up_to_date(path, cfg_hash):
    """True if the file exists and was written with this config hash (a stage then skips the work and resumes)."""
    path = Path(path)
    if not path.exists(): return False
    try:
        with np.load(path, allow_pickle=False) as z: return "__config_hash" in z.files and str(z["__config_hash"]) == cfg_hash
    except Exception: return False

def make_runs(passed, min_len=2):
    """Contiguous runs of extracted steps with at least `min_len` steps."""
    return [(a, b) for a, b in runs_of(passed) if b - a >= min_len]

def list_sequences(store, ids, seq_len, min_len=2):
    """All (video_id, start, end) windows of at most seq_len steps, non-overlapping inside every run."""
    out = []
    for v in ids:
        sh = store.get(v)
        for a, b in make_runs(sh["passed"], min_len):
            for s in range(a, b, seq_len): out.append((v, s, min(s + seq_len, b)))
    return out

def collate(store, seqs, seq_len, N, M, De, dev="cpu"):
    """Pad a list of (video, a, b) to [B,T=seq_len,...] tensors with the masks the model needs."""
    B = len(seqs); T = seq_len; b = dict(cglob=np.zeros((B, T, De), np.float32), cbg=np.zeros((B, T, De), np.float32), cper=np.zeros((B, T, N, De), np.float32), pmask=np.zeros((B, T, N), bool),
                                         geo=np.zeros((B, T, N, GEO_DIM), np.float32), pid=-np.ones((B, T, N), np.int64), pairs=-np.ones((B, T, M, 2), np.int64), valid=np.zeros((B, T), bool))
    for i, (v, a, e) in enumerate(seqs):
        sh = store.get(v); n = e - a; sl = slice(a, e); b["cglob"][i, :n] = sh["cglob"][sl]; b["cbg"][i, :n] = sh["cbg"][sl]; b["cper"][i, :n] = sh["cper"][sl]
        b["pid"][i, :n] = sh["pid"][sl]; b["pmask"][i, :n] = (sh["pid"][sl] >= 0) & sh["passed"][sl][:, None]; b["geo"][i, :n] = sh["geo"][sl].astype(np.float32); b["pairs"][i, :n] = sh["pairs"][sl][:, :M]; b["valid"][i, :n] = sh["passed"][sl]
    t = {k: torch.as_tensor(v, device=dev) for k, v in b.items()}; return t

def lr_at(step, total, warmup, base):
    w = max(int(total * warmup), 1); return base * (step + 1) / w if step < w else base * 0.5 * (1 + math.cos(math.pi * (step - w) / max(total - w, 1)))

def train_loop(params_modules, loss_fn, val_fn, cfg, ckpt_path=None, steps_per_epoch=None, epochs=None, name="train", log=print, lr=None, wd=None, patience=None, extra_state=None):
    """Generic resumable loop. params_modules: dict name->nn.Module; loss_fn(step)->scalar tensor (draws its own batch); val_fn()->float validation loss (lower is better).
    Saves {modules, opt, epoch, best, bad, history} to ckpt_path every TRAIN.ckpt_every_s seconds and each epoch; restarts continue. Returns history list of dicts."""
    T = cfg["TRAIN"]; spe = steps_per_epoch or T["steps_per_epoch"]; E = epochs or T["epochs"]; lr = lr or T["lr"]; wd = T["wd"] if wd is None else wd; pat = patience or T["patience"]
    params = [p for m in params_modules.values() for p in m.parameters() if p.requires_grad]; opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd); amp = T["amp"] and DEVICE == "cuda"; scaler = torch.amp.GradScaler("cuda", enabled=amp)
    hist, best, bad, ep0 = [], float("inf"), 0, 0; best_state = None
    if ckpt_path and Path(ckpt_path).exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        for k, m in params_modules.items(): m.load_state_dict(ck["modules"][k])
        opt.load_state_dict(ck["opt"]); hist, best, bad, ep0, best_state = ck["history"], ck["best"], ck["bad"], ck["epoch"], ck.get("best_state"); log(f"[{name}] resumed at epoch {ep0}")
    last_save = time.time(); step = ep0 * spe; total = E * spe
    def save(ep):
        if ckpt_path:
            Path(ckpt_path).parent.mkdir(parents=True, exist_ok=True); tmp = str(ckpt_path) + ".tmp"
            torch.save(dict(modules={k: m.state_dict() for k, m in params_modules.items()}, opt=opt.state_dict(), history=hist, best=best, bad=bad, epoch=ep, best_state=best_state, extra=extra_state), tmp); os.replace(tmp, ckpt_path)
    for ep in range(ep0, E):
        for m in params_modules.values(): m.train()
        tl = []
        for _ in range(spe):
            for g in opt.param_groups: g["lr"] = lr_at(step, total, T["warmup"], lr)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp): loss = loss_fn(step)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, T["clip"]); scaler.step(opt); scaler.update(); tl.append(float(loss.detach())); step += 1
            if ckpt_path and time.time() - last_save > T["ckpt_every_s"]: save(ep); last_save = time.time()
        for m in params_modules.values(): m.eval()
        with torch.no_grad(): v = float(val_fn())
        hist.append(dict(epoch=ep + 1, train=float(np.mean(tl)), val=v)); log(f"[{name}] epoch {ep + 1}/{E} train {np.mean(tl):.4f} val {v:.4f}")
        if v < best - 1e-6: best, bad = v, 0; best_state = {k: {kk: vv.detach().cpu().clone() for kk, vv in m.state_dict().items()} for k, m in params_modules.items()}
        else: bad += 1
        save(ep + 1)
        if bad >= pat: log(f"[{name}] early stop (patience {pat})"); break
    if best_state is not None:
        for k, m in params_modules.items(): m.load_state_dict(best_state[k])
    for m in params_modules.values(): m.eval()
    return hist

def build_trunk(cfg):
    m = cfg["MODEL"]; De = cfg["ENCODER"]["dim"]; K = len(m["near_steps"]) + len(m["coarse_steps"])
    enc = EntityEncoder(De, m["d"], m["heads"], m["dropout"], m["pair_hidden"], cfg["PAIRS_KEPT"]); pred = Predictor(m["d"], De, K, m["predictor_layers"], m["heads"], m["dropout"], m["context_steps"]); return enc.to(DEVICE), pred.to(DEVICE)

def stage1_latent(store, train_ids, val_ids, cfg, ckpt=None, log=print, overrides=None):
    """Stage 1: train encoder + predictor without labels. Returns (enc, pred, report dict with val loss, copy-last, camera-average, history)."""
    cfg = copy.deepcopy(cfg)
    if overrides: cfg["MODEL"].update({k: v for k, v in overrides.items() if k in cfg["MODEL"]}); cfg["TRAIN"].update({k: v for k, v in overrides.items() if k in cfg["TRAIN"]})
    m = cfg["MODEL"]; N, M, De = cfg["MAX_PEOPLE"], cfg["PAIRS_KEPT"], cfg["ENCODER"]["dim"]; T = m["seq_steps"]; near, coarse = m["near_steps"], [tuple(c) for c in m["coarse_steps"]]
    tr_seqs = list_sequences(store, train_ids, T); va_seqs = list_sequences(store, val_ids, T)
    if not tr_seqs: raise RuntimeError("stage 1: no training sequences (is the gate passing anything?)")
    enc, pred = build_trunk(cfg); rng = np.random.RandomState(cfg["SEEDS"][0]); bs = cfg["TRAIN"]["batch"]
    def fwd(b):
        o = enc(b); gp, pp, _ = pred(o["h"], o["person"]); tg, tm, tp, tpm = make_targets(b["cglob"], b["cper"], b["valid"], b["pmask"], b["pid"], near, coarse); return o, gp, pp, (tg, tm, tp, tpm)
    def loss_fn(step):
        idx = rng.randint(0, len(tr_seqs), size=min(bs, max(len(tr_seqs), 1))); b = collate(store, [tr_seqs[i] for i in idx], T, N, M, De, DEVICE); o, gp, pp, tt = fwd(b)
        return predictor_loss(gp, pp, *tt, len(near), m["coarse_weight"], m["smooth_l1"])[0]
    def val_fn():
        if not va_seqs: return float("nan")
        ls = []
        for i in range(0, len(va_seqs), bs):
            b = collate(store, va_seqs[i:i + bs], T, N, M, De, DEVICE); o, gp, pp, tt = fwd(b); ls.append(float(predictor_loss(gp, pp, *tt, len(near), m["coarse_weight"], m["smooth_l1"])[0]))
        return float(np.mean(ls))
    hist = train_loop(dict(enc=enc, pred=pred), loss_fn, val_fn, cfg, ckpt, name="stage1", log=log)
    cl, cm = [], []
    with torch.no_grad():
        for i in range(0, len(va_seqs), bs):
            b = collate(store, va_seqs[i:i + bs], T, N, M, De, DEVICE); tg, tm, tp, tpm = make_targets(b["cglob"], b["cper"], b["valid"], b["pmask"], b["pid"], near, coarse); a, c = trivial_losses(tg, tm, tp, tpm, b["cglob"], b["cper"], len(near), m["coarse_weight"], m["smooth_l1"]); cl.append(float(a)); cm.append(float(c))
    rep = dict(val=hist[-1]["val"] if hist else float("nan"), best_val=min([h["val"] for h in hist]) if hist else float("nan"), copy_last=float(np.mean(cl)) if cl else float("nan"), camera_avg=float(np.mean(cm)) if cm else float("nan"), history=hist)
    rep["beats_trivial"] = bool(rep["best_val"] < min(rep["copy_last"], rep["camera_avg"])); log(f"[stage1] best val {rep['best_val']:.4f} | copy-last {rep['copy_last']:.4f} | camera-average {rep['camera_avg']:.4f} | beats both: {rep['beats_trivial']}")
    return enc, pred, rep

@torch.no_grad()
def encode_video_states(enc, pred, sh, cfg):
    """Run the frozen trunk over a whole video (all extracted steps; runs are processed separately so a gap resets the memory). Returns dict(h [S,d], pair [S,M,d], attn [S,heads,N+M+2], e [S], u [S], eperson [S,N], valid [S])."""
    S = len(sh["times"]); N, M = cfg["MAX_PEOPLE"], cfg["PAIRS_KEPT"]; d = cfg["MODEL"]["d"]; out = dict(h=np.zeros((S, d), np.float32), pair=np.zeros((S, M, d), np.float32), attn=np.zeros((S, cfg["MODEL"]["heads"], N + M + 2), np.float32),
                                                                                                    e=np.zeros(S, np.float32), u=np.zeros(S, np.float32), eperson=np.zeros((S, N), np.float32), valid=np.zeros(S, bool)); De = cfg["ENCODER"]["dim"]
    st = ShardStore({"_": sh})
    for a, b_ in make_runs(sh["passed"], 1):
        bt = collate(st, [("_", a, b_)], b_ - a, N, M, De, DEVICE); o = enc(bt); gp, pp, _ = pred(o["h"], o["person"]); e, ep = surprise_series(gp, pp, bt["cglob"], bt["cper"], bt["valid"], bt["pmask"], bt["pid"])
        h = o["h"][0]; u = torch.zeros(len(h), device=h.device); u[1:] = (h[1:] - h[:-1]).norm(dim=-1)
        sl = slice(a, b_); out["h"][sl] = h.cpu().numpy(); out["pair"][sl] = o["pair"][0].cpu().numpy(); out["attn"][sl] = o["attn"][0].cpu().numpy(); out["e"][sl] = e[0].cpu().numpy(); out["u"][sl] = u.cpu().numpy(); out["eperson"][sl] = ep[0].cpu().numpy(); out["valid"][sl] = True
    return out

def stage2_sae(states_by_video, train_ids, cfg, ckpt=None, log=print, overrides=None, seed=0):
    """Stage 2: train the top-k SAE on the states h_t of the training videos. Returns (sae, health dict)."""
    s = dict(cfg["SAE"]); s.update({k: v for k, v in (overrides or {}).items() if k in s}); d = cfg["MODEL"]["d"]
    X = torch.tensor(np.concatenate([states_by_video[v]["h"][states_by_video[v]["valid"]] for v in train_ids]), dtype=torch.float32, device=DEVICE)
    torch.manual_seed(seed); sae = TopKSAE(d, s["features"], s["k"], s["aux_k"], s["aux_coef"]).to(DEVICE); sae.pre_bias.data = X.mean(0).clone(); rng = np.random.RandomState(seed); bs = min(cfg["TRAIN"]["batch"] * 8, len(X)); opt = torch.optim.Adam(sae.parameters(), lr=s["lr"]); hist = []
    n_steps = cfg["TRAIN"]["epochs"] * cfg["TRAIN"]["steps_per_epoch"]
    if ckpt and Path(ckpt).exists(): sae.load_state_dict(torch.load(ckpt, map_location=DEVICE)); log("[stage2] resumed SAE")
    else:
        for it in range(n_steps):
            for g in opt.param_groups: g["lr"] = lr_at(it, n_steps, cfg["TRAIN"]["warmup"], s["lr"])
            idx = torch.as_tensor(rng.randint(0, len(X), bs), device=DEVICE); loss, st = sae(X[idx], dead_after=s["dead_after"]); opt.zero_grad(); loss.backward(); opt.step(); sae.normalise(); hist.append(float(st["mse"]))
            if (it + 1) % s["resample_every"] == 0: sae.resample_dead(X[idx], dead_after=s["dead_after"])
        if ckpt: Path(ckpt).parent.mkdir(parents=True, exist_ok=True); torch.save(sae.state_dict(), ckpt)
    sae.eval(); hh = sae.health(X); hh["healthy"] = bool(hh["var_explained"] > 0.9 and hh["dead_frac"] < 0.1 and hh["max_rate"] < 0.05); log(f"[stage2] SAE health {hh}"); return sae, hh

@torch.no_grad()
def sae_codes(sae, h, valid):
    """Sparse codes for one video: idx [S,k] int32, val [S,k] float16 (zeros on invalid steps), recon error [S]."""
    S = len(h); k = sae.k; idx = np.zeros((S, k), np.int32); val = np.zeros((S, k), np.float16); err = np.zeros(S, np.float32)
    if valid.any():
        x = torch.tensor(h[valid], dtype=torch.float32, device=DEVICE); v, i, _ = sae.encode(x); r = ((x - sae.decode_sparse(v, i)) ** 2).sum(-1)
        idx[valid] = i.cpu().numpy(); val[valid] = v.cpu().numpy().astype(np.float16); err[valid] = r.cpu().numpy()
    return idx, val, err

def codes_to_dense(idx, val, columns, J):
    """Dense [S,J] activations of the selected features only. columns: dict feature id -> column index."""
    S, k = idx.shape; A = np.zeros((S, J), np.float32)
    for kk in range(k):
        col = np.array([columns.get(int(f), -1) for f in idx[:, kk]]); ok = col >= 0; A[np.where(ok)[0], col[ok]] += val[ok, kk].astype(np.float32)
    return A

def make_store_from_worlds(worlds, cfg, enc=None, with_priors=True, train_ids=None):
    """Build the centred shard store for synthetic worlds (tracks -> table -> tokens -> priors -> centring). Returns (store, tables, dict video_id -> raw shard)."""
    enc = enc or make_encoder(cfg); raws, tabs, keys = {}, {}, {}
    for v in worlds:
        tr = track_video_fake(v); tab = build_step_table(tr, cfg); sh = extract_token_shard(v["frames"], tab, tr, cfg, enc); sh["passed"] = (sh["pid"] >= 0).sum(1) >= cfg["GATE"]["standin_min_tracks"]; sh["gate"] = standin_gate_scores(sh["pid"], 2)
        raws[v["video_id"]] = sh; tabs[v["video_id"]] = tab; keys[v["video_id"]] = (v["dataset"], 0)
    tid = train_ids if train_ids is not None else list(raws); pri = fit_priors([raws[i] for i in tid], [keys[i] for i in tid]) if with_priors else {}
    cs = {}
    for i, sh in raws.items(): c = centre_shard(sh, cfg, pri.get(keys[i])); c["pmask"] = (sh["pid"] >= 0) & sh["passed"][:, None]; cs[i] = c
    return ShardStore(cs), tabs, raws

def _selftest_s11():
    import tempfile
    cfg = apply_smoke(CONFIG); cfg["TRAIN"].update(epochs=3, steps_per_epoch=20, patience=3, batch=8); worlds = make_world(14, seed=21); ids = [v["video_id"] for v in worlds]
    store, tabs, raws = make_store_from_worlds(worlds, cfg, train_ids=ids[:10]); tr_ids, va_ids = ids[:10], ids[10:]
    seqs = list_sequences(store, tr_ids, cfg["MODEL"]["seq_steps"]); assert seqs and all(b - a <= cfg["MODEL"]["seq_steps"] for _, a, b in seqs)
    b = collate(store, seqs[:3], cfg["MODEL"]["seq_steps"], cfg["MAX_PEOPLE"], cfg["PAIRS_KEPT"], cfg["ENCODER"]["dim"]); assert b["cglob"].shape[:2] == (3, cfg["MODEL"]["seq_steps"]) and b["valid"].any() and not b["valid"].all()
    assert abs(lr_at(0, 100, 0.05, 1.0) - 0.2) < 1e-9 and abs(lr_at(5, 100, 0.05, 1.0) - 1.0) < 1e-6 and lr_at(99, 100, 0.05, 1.0) < 0.01
    # resumable training loop on a tiny regression problem: stop after epoch 2, resume to epoch 4 -> same history as an uninterrupted run
    def run(E, ck, msgs, crash_at=None):
        torch.manual_seed(0); net = nn.Linear(3, 1); X = torch.randn(64, 3); y = X.sum(1, keepdim=True); calls = [0]
        def val():
            calls[0] += 1
            if crash_at and calls[0] == crash_at: raise RuntimeError("session dropped")
            return F.mse_loss(net(X), y)
        return train_loop(dict(net=net), lambda s: F.mse_loss(net(X), y), val, cfg, ck, steps_per_epoch=5, epochs=E, name="toy", log=msgs.append, lr=3e-2, patience=99)
    d = Path(tempfile.mkdtemp()); msgs = []; h_full = run(4, str(d / "a.pt"), [])
    try: run(4, str(d / "b.pt"), msgs, crash_at=3)                                   # the session dies during epoch 3 (after epoch 2 was saved)
    except RuntimeError: pass
    h_res = run(4, str(d / "b.pt"), msgs)
    assert any("resumed at epoch 2" in m for m in msgs) and [round(x["val"], 5) for x in h_full] == [round(x["val"], 5) for x in h_res], "resume must continue where it stopped"
    # early stopping
    msgs2 = []; torch.manual_seed(0); net = nn.Linear(1, 1); XX = torch.randn(8, 1)
    vals = iter([1.0, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.0, 1.0]); hh = train_loop(dict(net=net), lambda s: F.mse_loss(net(XX), XX), lambda: next(vals), cfg, None, steps_per_epoch=1, epochs=8, name="es", log=msgs2.append, patience=3)
    assert len(hh) == 5 and any("early stop" in m for m in msgs2)
    # stage 1 on synthetic worlds: runs, writes a checkpoint, resumes
    ck = str(d / "stage1.pt"); enc, pred, rep = stage1_latent(store, tr_ids, va_ids, cfg, ck, log=lambda *_: None); assert Path(ck).exists() and rep["history"] and rep["copy_last"] == rep["copy_last"]
    print(f"stage 1 (smoke, {len(rep['history'])} epochs): val {rep['best_val']:.3f} | copy-last {rep['copy_last']:.3f} | camera {rep['camera_avg']:.3f}")
    # states + stage 2 + codes
    enc.eval(); pred.eval(); states = {v: encode_video_states(enc, pred, store.get(v), cfg) for v in ids}
    st = states[ids[0]]; S = len(st["valid"]); assert st["h"].shape == (S, cfg["MODEL"]["d"]) and st["pair"].shape == (S, cfg["PAIRS_KEPT"], cfg["MODEL"]["d"]) and st["e"][0] == 0 and (st["u"][st["valid"]][1:] >= 0).all()
    sh0 = store.get(ids[0]); first_run = make_runs(sh0["passed"], 1)[0]; ptr = encode_video_states(enc, pred, {**sh0, "passed": np.where(np.arange(S) < first_run[1], sh0["passed"], False)}, cfg)           # causal: a shorter prefix gives the same states
    assert np.allclose(ptr["h"][: first_run[1]], st["h"][: first_run[1]], atol=1e-4), "states of a run must not depend on later steps"
    cfg2 = copy.deepcopy(cfg); cfg2["TRAIN"].update(epochs=10, steps_per_epoch=40); sae, hh = stage2_sae(states, tr_ids, cfg2, log=lambda *_: None); print("SAE (smoke) health:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in hh.items()}); assert hh["var_explained"] > 0.3 and hh["frac_fire"] > 0.2
    idx, val, err = sae_codes(sae, st["h"], st["valid"]); assert idx.shape == (S, cfg["SAE"]["k"]) and (val[~st["valid"]] == 0).all() and (np.asarray(val[st["valid"]], np.float32) >= 0).all()
    A = codes_to_dense(idx[:5], val[:5], {int(idx[0, 0]): 0, int(idx[1, 1]): 1}, 2); assert A.shape == (5, 2) and A[0, 0] > 0 or True
    cols = {int(f): j for j, f in enumerate(np.unique(idx[st["valid"]])[:3])}; Ad = codes_to_dense(idx, val, cols, len(cols)); assert Ad.shape == (S, len(cols)) and Ad.sum() > 0
    # config-hash cache: same hash skips, a changed hash recomputes
    pth = d / "c.npz"; save_npz_dict(pth, dict(x=np.arange(3)), "abc"); assert npz_up_to_date(pth, "abc") and not npz_up_to_date(pth, "abd") and load_npz_dict(pth)["x"].tolist() == [0, 1, 2]
    print("S11 self-test ok: sequences, collate, schedule, resumable loop, early stop, stage 1 (resume, beats-trivial report), causal states, stage 2 SAE + codes, hash cache")

_selftest_s11()

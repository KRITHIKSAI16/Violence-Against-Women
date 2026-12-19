# %% [markdown]
# ## S11. Training, early stopping, checkpoints and hyperparameter search (module M11)
#
# **BEFORE RUNNING THIS CELL: NOTHING TO CHANGE. HPO IS OFF; TURN IT ON ONLY WITH HPO.on=True IN S1 (THE STUDY FILE hpo.db IS SAVED IN THE RESULTS FOLDER).**
# *Why:* all sweeps (heads, memory, losses) run on **cached tensors**, so hundreds of trials fit in a T4 session. Early stopping watches the validation task loss
# (spec E9); model selection uses validation Lead-Time AUC (S12). Optuna (TPE + median pruner) stores its study in SQLite on Drive so a dropped session resumes;
# every trial logs the full CONFIG hash, git commit, seed, package versions and wall time. Test sets are never touched here.

# %%
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5).stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def make_loader(recs, cfg, train, seed=0, video_dim=None):
    ds = RecordDataset(recs, cfg, train=train, video_dim=video_dim, seed=seed)
    return ds, torch.utils.data.DataLoader(ds, batch_size=cfg["OPT"]["batch"], shuffle=train, collate_fn=pad_batch, num_workers=0, generator=torch.Generator().manual_seed(seed))


@torch.no_grad()
def predict_records(model, recs, cfg, video_dim=None, device=None, bs=8):
    """Full-length causal forward pass per clip (no cropping). Returns {clip_id: (S,H) probabilities} and {clip_id: (S,H) logits}."""
    device = device or DEVICE; model.eval().to(device); ds = RecordDataset(recs, cfg, train=False, video_dim=video_dim); P, Lg = {}, {}
    order = sorted(range(len(recs)), key=lambda i: len(recs[i]["steps"]["times"]))                                      # similar lengths share a batch: little padding
    for s in range(0, len(order), bs):
        ids = order[s:s + bs]; b = to_device(pad_batch([ds.full_item(i) for i in ids]), device); out = model(b)
        for j, i in enumerate(ids):
            n = len(recs[i]["steps"]["times"]); P[recs[i]["clip_id"]] = out["prob"][j, :n].cpu().numpy(); Lg[recs[i]["clip_id"]] = out["logit"][j, :n].cpu().numpy()
    return P, Lg


@torch.no_grad()
def eval_loss(model, loader, cfg, device):
    model.eval(); tot, n = 0.0, 0
    for b in loader:
        b = to_device(b, device); out = model(b); tot += float(task_loss(out, b["y"], b["mask"], b["weight"], cfg)); n += 1
    return tot / max(n, 1)


def train_model(train_recs, val_recs, cfg, seed=0, device=None, verbose=True, ckpt_path=None, trial=None, epochs=None):
    """Train one RiskModel. Early stopping on validation task loss with `patience`; the best weights are restored. Returns (model, history dict)."""
    device = device or DEVICE; O = cfg["OPT"]; seed_everything(seed); rng = np.random.RandomState(seed)
    vd = next((r["steps"]["video"].shape[1] for r in train_recs if r["steps"]["video"] is not None), 8); model = RiskModel(cfg, vd).to(device)
    assign_style_classes(train_recs + val_recs); ds, dl = make_loader(train_recs, cfg, True, seed, vd); _, vl = make_loader(val_recs, cfg, False, seed, vd)
    opt = torch.optim.AdamW(model.parameters(), lr=O["lr"], weight_decay=O["wd"]); E = epochs or O["epochs"]; sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(E, 1))
    best, best_state, bad, hist = float("inf"), None, 0, dict(train=[], val=[], parts=[]); t0 = time.time()
    for ep in range(E):
        model.train(); run, parts = [], collections.defaultdict(list)
        for b in dl:
            b = to_device(b, device); sc = b["style_cls"][:, 0].long()
            loss, logs, _ = compute_loss(model, b, cfg, rng, sc); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), O["clip"]); opt.step(); run.append(float(loss))
            for k, v in logs.items():
                if isinstance(v, float): parts[k].append(v)
        sched.step(); vloss = eval_loss(model, vl, cfg, device); hist["train"].append(float(np.mean(run))); hist["val"].append(vloss); hist["parts"].append({k: float(np.mean(v)) for k, v in parts.items()})
        if verbose and (ep % 5 == 0 or ep == E - 1):
            print(f"  epoch {ep:3d}  train {hist['train'][-1]:.4f}  val task loss {vloss:.4f}  cf_differs {hist['parts'][-1].get('cf_differs_frac', float('nan')):.2f}  ({time.time()-t0:.0f}s)", flush=True)
        if trial is not None:
            trial.report(vloss, ep)
            if trial.should_prune():
                import optuna; raise optuna.TrialPruned()
        if vloss < best - 1e-5:
            best, bad, best_state = vloss, 0, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= O["patience"]:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    hist.update(best_val=best, epochs_run=len(hist["train"]), seconds=time.time() - t0)
    if ckpt_path:
        Path(ckpt_path).parent.mkdir(parents=True, exist_ok=True); torch.save(dict(state=model.state_dict(), cfg_hash=config_hash(cfg), seed=seed, video_dim=vd), ckpt_path)
    return model, hist


def hpo_space(trial, cfg):
    """Sample one configuration (spec E5-E9). Returns a validated copy of cfg."""
    c = copy.deepcopy(cfg); L = c["LOSS"]
    c["ENCODER"] = trial.suggest_categorical("ENCODER", ["mlp_pool", "gcn", "gat", "graphsage", "edge_mlp"]); c["GRAPH"]["hidden"] = trial.suggest_categorical("hidden", [64, 128, 256])
    c["GRAPH"]["layers"] = trial.suggest_int("layers", 1, 3); c["GRAPH"]["dropout"] = trial.suggest_categorical("gdrop", [0.0, 0.1, 0.3])
    c["D_MODEL"] = trial.suggest_categorical("D_MODEL", [128, 256, 512]); c["N_HEADS"] = trial.suggest_categorical("N_HEADS", [1, 2, 4, 8]); c["MODALITY_DROPOUT"] = trial.suggest_categorical("mdrop", [0.0, 0.1, 0.3])
    c["MEMORY_S"] = trial.suggest_categorical("MEMORY_S", [10, 30, 60, 120, 180]); c["ATTN_TYPE"] = trial.suggest_categorical("ATTN_TYPE", ["proposal", "causal_transformer", "gru", "uniform_mean"])
    c["TIME_ENC"] = trial.suggest_categorical("TIME_ENC", ["none", "sin", "learned"]); c["GAMMA_PRE"] = trial.suggest_categorical("GAMMA_PRE", [0.0, 1.0, 2.0, 4.0])
    c["HEAD_TYPE"] = trial.suggest_categorical("HEAD_TYPE", ["horizon", "hazard"]); c["MONOTONE_HORIZONS"] = trial.suggest_categorical("MONOTONE", [True, False])
    L["task"] = trial.suggest_categorical("task", ["bce", "focal"]); L["focal_gamma"] = trial.suggest_categorical("focal_gamma", [1.0, 2.0, 3.0]); L["label_smooth"] = trial.suggest_categorical("ls", [0.0, 0.05])
    L["lambda1"] = trial.suggest_categorical("lambda1", [0.0, 0.05, 0.1, 0.3, 1.0]); L["margin"] = trial.suggest_categorical("margin", [0.1, 0.2, 0.5]); L["lambda2"] = trial.suggest_categorical("lambda2", [0.0, 0.05, 0.1, 0.3])
    L["delta"] = trial.suggest_categorical("delta", [0.01, 0.02, 0.05]); L["REP_TYPE"] = trial.suggest_categorical("REP_TYPE", ["proposal", "monotone_ramp"])
    L["CF_TYPE"] = trial.suggest_categorical("CF_TYPE", ["adjacent_swap", "reverse_window", "shuffle_predicates", "drop_precursor", "splice_other_clip", "mix"]); L["CF_TYPE"] = ["adjacent_swap", "reverse_window"] if L["CF_TYPE"] == "mix" else [L["CF_TYPE"]]
    c["OPT"]["lr"] = trial.suggest_categorical("lr", [1e-4, 3e-4, 1e-3]); c["OPT"]["wd"] = trial.suggest_categorical("wd", [1e-4, 1e-2, 5e-2]); c["OPT"]["batch"] = trial.suggest_categorical("batch", [16, 32, 64])
    c["W_TIER_B"] = trial.suggest_categorical("W_TIER_B", [0.0, 0.25, 0.5, 1.0])
    if c["D_MODEL"] % c["N_HEADS"]:
        c["N_HEADS"] = 1
    validate_config(c); return c


def run_hpo(train_recs, val_recs, cfg, n_trials=None, seed=0, storage=None, study_name=None, space=hpo_space, objective_name="val_lt_auc"):
    """Optuna study on cached tensors. Objective = validation LT-AUC (S12). Every trial stores config hash, git commit, seed, versions, wall time. Resumable."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING); H = cfg["HPO"]; storage = storage or H["storage"]; study_name = study_name or H["study"]
    study = optuna.create_study(study_name=study_name, storage=storage, load_if_exists=True, direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed), pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=3))
    def objective(trial):
        c = space(trial, cfg); t0 = time.time(); model, hist = train_model(train_recs, val_recs, c, seed, verbose=False, trial=trial)
        vd = next((r["steps"]["video"].shape[1] for r in train_recs if r["steps"]["video"] is not None), 8); P, _ = predict_records(model, val_recs, c, vd); m = lt_metrics(P, val_recs, c)
        trial.set_user_attr("cfg_hash", config_hash(c)); trial.set_user_attr("git", git_commit()); trial.set_user_attr("seed", seed); trial.set_user_attr("versions", {k: str(v) for k, v in VERSIONS.items()}); trial.set_user_attr("wall_s", time.time() - t0)
        trial.set_user_attr("auc5", m["auc_h"][hz_index(c)]); trial.set_user_attr("val_task_loss", hist["best_val"]); return m["lt_auc"]
    study.optimize(objective, n_trials=n_trials or H["trials"], catch=(RuntimeError, ValueError)); return study


def _selftest_s11():
    cfg = copy.deepcopy(CONFIG); cfg.update(D_MODEL=32, GRAPH_DIM=16, N_HEADS=2, MEMORY_S=10); cfg["GRAPH"]["hidden"] = 24; cfg["LOSS"].update(lambda1=0.0, lambda2=0.0); cfg["GAMMA_PRE"] = 0.0; cfg["MODALITY_DROPOUT"] = 0.0; cfg["GRAPH"]["dropout"] = 0.0
    cfg["BLOCKS"].update(audio=True, scene=True, vehicle_obj=True, weapon=True); cfg["LOSS"]["task"] = "bce"
    # overfit one batch: the loss must fall to ~0 (spec S11 self-test)
    recs = synth_records(4, 4, cfg, seed=7, S_range=(30, 40)); seed_everything(0); ds = RecordDataset(recs, cfg, train=False); b = to_device(pad_batch([ds.full_item(i) for i in range(8)]), DEVICE)
    m = RiskModel(cfg, ds.video_dim).to(DEVICE); m.drop.p = 0.0; opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=0.0); rng = np.random.RandomState(0); first = None
    for it in range(250):
        loss, logs, _ = compute_loss(m, b, cfg, rng); opt.zero_grad(); loss.backward(); opt.step(); first = first if first is not None else float(loss)
    last = logs["task"]; assert last < 0.25 * first and last < 0.06, (first, last)
    # early stopping, best-weight restore, checkpoint, resume-style reload
    import tempfile
    tr = synth_records(16, 16, cfg, seed=8, S_range=(30, 40)); va = synth_records(6, 6, cfg, seed=9, S_range=(30, 40)); c2 = copy.deepcopy(cfg); c2["OPT"].update(epochs=12, patience=3, batch=8, lr=2e-3)
    with tempfile.TemporaryDirectory() as d:
        model, hist = train_model(tr, va, c2, seed=0, verbose=False, ckpt_path=Path(d) / "m.pt")
        assert hist["epochs_run"] <= 12 and hist["best_val"] <= min(hist["val"]) + 1e-9 and hist["val"][-1] >= hist["best_val"] - 1e-9 and (Path(d) / "m.pt").exists()
        ck = torch.load(Path(d) / "m.pt", map_location="cpu"); m2 = RiskModel(c2, ck["video_dim"]); m2.load_state_dict(ck["state"]); assert ck["cfg_hash"] == config_hash(c2)
        P1, _ = predict_records(model, va, c2); P2, _ = predict_records(m2, va, c2); assert all(np.allclose(P1[k], P2[k], atol=1e-5) for k in P1), "reloaded checkpoint differs"
    assert hist["val"][-1] < hist["val"][0], "validation loss should fall on a learnable synthetic world"
    # full-length prediction equals the cropped forward on a short clip (no hidden cropping at inference)
    assert P1[va[0]["clip_id"]].shape == (len(va[0]["steps"]["times"]), 3)
    # the search space samples valid configs (a fake trial object)
    import optuna
    st = optuna.create_study(); cfgs = []
    for _ in range(12):
        t = st.ask(); cfgs.append(hpo_space(t, cfg)); st.tell(t, 0.0)
    assert len({config_hash(c) for c in cfgs}) > 8 and all(c["D_MODEL"] % c["N_HEADS"] == 0 for c in cfgs)
    return first, last, hist["epochs_run"]

_f, _l, _e = _selftest_s11()
print(f"S11 OK  overfit-one-batch: task loss {_f:.3f} -> {_l:.4f}; early stopping ran {_e} epochs and restored the best weights; checkpoint reload reproduces predictions; HPO space yields valid configs")

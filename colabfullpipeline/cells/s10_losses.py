# %% [markdown]
# ## S10. Counterfactuals and losses (module M12, Algorithm 4)
#
# **BEFORE RUNNING THIS CELL: NOTHING TO CHANGE. AFTER THE REAL RUN, IF cf_differs_frac IS LOW, SET LOSS.CF_TYPE TO ["reverse_window"] OR ["splice_other_clip"] IN S1.**
# *Why:* the proposal adds a **plausibility** loss (a real pre-violence sequence must score higher than the same sequence made implausible) and a **repetition** loss (the risk should
# not stay flat inside the pre-violence window). Two risks are tested here, not assumed (spec I6): (1) a counterfactual that does not change the inputs teaches nothing, so
# we log `cf_differs_frac`; (2) "must change" can be satisfied by oscillation, so a `monotone_ramp` alternative penalises *decreases* instead. Also here: the task loss
# (BCE or focal, per-horizon masks, tier weights, positive/negative balance), the attention supervision of RO3 and an optional gradient-reversal style adversary.

# %%
SEQ_KEYS = ["nodes", "node_mask", "edges", "adj", "context", "objects", "audio", "video"]
CF_TYPES_ALL = ["adjacent_swap", "reverse_window", "shuffle_predicates", "drop_precursor", "splice_other_clip"]


def _windows(pre):
    """Per clip (lo, hi) of the pre-violence window (hi exclusive) from the 0/1 mask `pre` (B,S); None where the clip has none."""
    out = []
    for r in pre.cpu().numpy():
        idx = np.where(r > 0)[0]; out.append((int(idx[0]), int(idx[-1]) + 1) if len(idx) else None)
    return out


def make_counterfactual(batch, kind, rng, rev_steps=10):
    """Return (cf_batch, window list). Only the INPUT sequence inside each clip's pre-violence window is changed; targets and masks stay.
    adjacent_swap     swap the inputs of one random adjacent pair of steps in the window (as proposed)
    reverse_window    reverse the order of the last `rev_steps` steps of the window
    shuffle_predicates random permutation of the window steps
    drop_precursor    the first half of the window is replaced by the clip's first steps (the build-up before the final steps is removed)
    splice_other_clip the window is replaced by steps from another clip of the batch that is not violent (a precursor from a Normal clip)"""
    cf = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in batch.items()}; wins = _windows(batch["pre"]); B = len(wins); normals = [i for i, m in enumerate(batch["meta"]) if m["klass"] == "normal"]
    for b, w in enumerate(wins):
        if w is None or w[1] - w[0] < 2:
            continue
        lo, hi = w; idx = np.arange(lo, hi); src_b = b
        if kind == "adjacent_swap":
            j = int(rng.randint(lo, hi - 1)); idx = idx.copy(); idx[j - lo], idx[j - lo + 1] = idx[j - lo + 1], idx[j - lo]
        elif kind == "reverse_window":
            s0 = max(lo, hi - rev_steps); idx = idx.copy(); idx[s0 - lo:] = idx[s0 - lo:][::-1]
        elif kind == "shuffle_predicates":
            idx = rng.permutation(idx)
        elif kind == "drop_precursor":
            half = (hi - lo) // 2; idx = idx.copy(); idx[:half] = np.arange(half) % max(lo, 1)         # steps 0..half-1 of the clip (before the build-up)
        elif kind == "splice_other_clip":
            if not normals:
                continue
            src_b = int(rng.choice(normals)); L = int(batch["valid"][src_b].sum()); idx = (np.arange(hi - lo) + int(rng.randint(0, max(L - (hi - lo), 0) + 1))) % max(L, 1)
        else:
            raise ValueError(kind)
        for k in SEQ_KEYS:
            if k in cf and cf[k].shape[-1] > 0:
                cf[k][b, lo:hi] = batch[k][src_b, torch.as_tensor(idx, device=batch[k].device)]
    return cf, wins


def cf_distance(batch, cf, wins):
    """Mean absolute change of the graph inputs (edges, adj, nodes) inside each window, per clip (0 where no window)."""
    d = np.zeros(len(wins))
    for b, w in enumerate(wins):
        if w is None:
            continue
        lo, hi = w; d[b] = float(sum((batch[k][b, lo:hi] - cf[k][b, lo:hi]).abs().mean() for k in ("edges", "adj", "nodes")))
    return d


def hz_index(cfg, target_s=5.0):
    return int(np.argmin([abs(h - target_s) for h in cfg["HORIZONS"]]))


def plausibility_loss(p_real, p_cf, pre, margin):
    """L_plaus = max(0, m - p_real + p_cf), averaged over the steps inside each clip's pre-violence window (clips without a window do not contribute)."""
    m = pre > 0; l = F.relu(margin - p_real + p_cf)
    return (l * m).sum() / m.sum().clamp_min(1.0)


def repetition_loss(p, pre, delta, kind="proposal"):
    """proposal: 1/(n-1) sum max(0, delta - |p_t - p_{t-1}|) y_t   (penalise a flat prediction inside the window; oscillation satisfies it)
    monotone_ramp: sum max(0, p_{t-1} - p_t) y_t               (penalise decreases inside the window; a steady rise is free)"""
    d = p[:, 1:] - p[:, :-1]; y = (pre[:, 1:] > 0) & (pre[:, :-1] > 0); l = F.relu(delta - d.abs()) if kind == "proposal" else F.relu(-d)
    return (l * y).sum() / y.sum().clamp_min(1.0)


def attention_loss(attn, pre, valid):
    """RO3: inside the window, raise the attention mass on window steps: mean over window steps t of (1 - sum_i attn[t,i] * pre[i])."""
    if attn is None:
        return torch.zeros((), device=pre.device)
    mass = (attn * pre[:, None, :]).sum(-1); m = (pre > 0) & (valid > 0); return ((1 - mass) * m).sum() / m.sum().clamp_min(1.0)


def task_loss(out, y, mask, weight, cfg, balance=True):
    """Per-horizon BCE or focal on the logits, masked; each clip has equal total weight (1 / its supervised steps) times its tier weight; positives and negatives are
    balanced so the loss cannot be minimised by always predicting 'no'. Returns scalar."""
    L = cfg["LOSS"]; logit = out["logit"]; ys = y * (1 - L["label_smooth"]) + 0.5 * L["label_smooth"]
    bce = F.binary_cross_entropy_with_logits(logit, ys, reduction="none")
    if L["task"] == "focal" and L["focal_gamma"] > 0:
        p = torch.sigmoid(logit); pt = p * y + (1 - p) * (1 - y); bce = bce * (1 - pt).clamp_min(0) ** L["focal_gamma"]
    n_clip = mask.sum(1, keepdim=True).clamp_min(1.0); w = mask * weight[..., None] / n_clip                          # (B,S,H): equal weight per clip and horizon
    if balance:
        wp, wn = (w * y).sum(), (w * (1 - y)).sum()
        if wp > 0 and wn > 0:
            w = w * (y * (0.5 / wp) + (1 - y) * (0.5 / wn)) * (wp + wn)
    return (bce * w).sum() / w.sum().clamp_min(1e-9)


class _GRL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, beta):
        ctx.beta = beta; return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.beta * g, None


def grad_reverse(x, beta):
    return _GRL.apply(x, beta)


def assign_style_classes(recs):
    """Style class per clip for the adversary: 2*(dataset is not the first one) + (height above the median). Stored in rec['style_cls']."""
    med = float(np.median([r["style"]["log_h"] for r in recs])); first = sorted({r["dataset"] for r in recs})[0]
    for r in recs:
        r["style_cls"] = 2 * int(r["dataset"] != first) + int(r["style"]["log_h"] > med)
    return recs


def compute_loss(model, batch, cfg, rng, style_cls=None):
    """All terms of L = L_task + lambda1 L_plaus + lambda2 L_rep + L_attn + beta L_style_adv (+ the auxiliary 3-state CE). Returns (total, dict of floats, out)."""
    L = cfg["LOSS"]; out = model(batch); hi = hz_index(cfg); logs = {}
    lt = task_loss(out, batch["y"], batch["mask"], batch["weight"], cfg); total = lt; logs["task"] = float(lt)
    ce = F.cross_entropy(out["aux"].flatten(0, 1), batch["aux"].flatten(), reduction="none").view_as(batch["valid"]); la = (ce * batch["valid"]).sum() / batch["valid"].sum().clamp_min(1.0)
    total = total + 0.3 * la; logs["aux"] = float(la)
    if L["lambda1"] > 0 and L["CF_TYPE"]:
        kinds = L["CF_TYPE"]; kind = kinds[int(rng.randint(len(kinds)))]; cf, wins = make_counterfactual(batch, kind, rng); dist = cf_distance(batch, cf, wins)
        has = np.array([w is not None for w in wins]); logs["cf_differs_frac"] = float(((dist > L["CF_MIN_DIST"]) & has).sum() / max(has.sum(), 1)); logs["cf_kind"] = kind
        if has.any():
            p_cf = model(cf)["prob"][..., hi]; lp = plausibility_loss(out["prob"][..., hi], p_cf, batch["pre"], L["margin"]); total = total + L["lambda1"] * lp; logs["plaus"] = float(lp)
    if L["lambda2"] > 0:
        lr = repetition_loss(out["prob"][..., hi], batch["pre"], L["delta"], L["REP_TYPE"]); total = total + L["lambda2"] * lr; logs["rep"] = float(lr)
    if cfg["GAMMA_PRE"] > 0 and cfg["ATTN_TYPE"] != "uniform_mean":
        lat = attention_loss(out["attn"], batch["pre"], batch["valid"]); total = total + cfg["GAMMA_PRE"] * lat; logs["attn"] = float(lat)
    if L["STYLE_ADV"]["on"] and style_cls is not None:
        zc = (out["z"] * batch["valid"][..., None]).sum(1) / batch["valid"].sum(1, keepdim=True).clamp_min(1.0); ls = F.cross_entropy(model.style_head(grad_reverse(zc, L["STYLE_ADV"]["beta"])), style_cls)
        total = total + ls; logs["style_adv"] = float(ls)
    logs["total"] = float(total); return total, logs, out


def _selftest_s10():
    cfg = copy.deepcopy(CONFIG); cfg["BLOCKS"].update(audio=True, scene=True, vehicle_obj=True, weapon=True); cfg.update(D_MODEL=32, GRAPH_DIM=16, N_HEADS=2, MEMORY_S=12); cfg["GRAPH"]["hidden"] = 24
    recs = synth_records(8, 8, cfg, seed=4, S_range=(40, 52)); ds = RecordDataset(recs, cfg, train=False); b = pad_batch([ds[i] for i in [0, 1, 2, 3, 8, 9, 10, 11]]); rng = np.random.RandomState(0)
    # generators change the sequence (spec I6): report the fraction that differ per type
    fr = {}
    for kind in CF_TYPES_ALL:
        cf, wins = make_counterfactual(b, kind, rng); d = cf_distance(b, cf, wins); has = np.array([w is not None for w in wins])
        assert has.sum() == 4 and (d[~has] == 0).all(), "only violent clips with a window get a counterfactual"
        fr[kind] = float((d[has] > 1e-3).mean())
        for k in ("y", "mask", "pre", "valid"):
            assert torch.equal(b[k], cf[k]), "targets must not change"
        outside = torch.ones_like(b["valid"], dtype=torch.bool)
        for bi, w in enumerate(wins):
            if w: outside[bi, w[0]:w[1]] = False
        assert torch.equal(b["edges"][outside], cf["edges"][outside]), "inputs outside the window must be untouched"
    assert fr["reverse_window"] == 1.0 and fr["shuffle_predicates"] == 1.0 and fr["drop_precursor"] == 1.0 and fr["splice_other_clip"] == 1.0, fr
    # the proposal's single adjacent swap changes much less than the others (that is the point of logging it)
    sw = np.mean([cf_distance(b, *make_counterfactual(b, "adjacent_swap", rng))[:4].mean() for _ in range(5)]); rv = cf_distance(b, *make_counterfactual(b, "reverse_window", rng))[:4].mean(); assert sw < 0.5 * rv, (sw, rv)
    # L_plaus
    pre = torch.tensor([[0, 1, 1, 1, 0.0]]); assert plausibility_loss(torch.full((1, 5), 0.9), torch.full((1, 5), 0.2), pre, 0.2) == 0 and plausibility_loss(torch.full((1, 5), 0.5), torch.full((1, 5), 0.6), pre, 0.2) > 0.25
    # L_rep: flat inside the window is penalised by both forms differently; oscillation fools 'proposal' but not 'monotone_ramp'; a ramp is free for monotone_ramp
    flat = torch.full((1, 5), 0.5); osc = torch.tensor([[0.5, 0.2, 0.6, 0.2, 0.5]]); ramp = torch.tensor([[0.1, 0.2, 0.3, 0.4, 0.5]])
    assert repetition_loss(flat, pre, 0.05) > 0.04 and repetition_loss(osc, pre, 0.05) == 0 and repetition_loss(osc, pre, 0.05, "monotone_ramp") > 0.1
    assert repetition_loss(ramp, pre, 0.05, "monotone_ramp") == 0 and repetition_loss(flat, pre, 0.05, "monotone_ramp") == 0
    # attention loss: mass on the window is rewarded
    pre2 = torch.tensor([[0, 0, 1, 1, 1.0]]); A_on = torch.zeros(1, 5, 5); A_on[:, :, 2] = 1; A_off = torch.zeros(1, 5, 5); A_off[:, :, 0] = 1; v = torch.ones(1, 5)
    assert attention_loss(A_on, pre2, v) < 1e-6 and attention_loss(A_off, pre2, v) > 0.99 and attention_loss(None, pre2, v) == 0
    # task loss: focal(gamma=0) == bce; focal down-weights easy examples; masked elements do not matter; balance equalises classes
    c1 = copy.deepcopy(cfg); c1["LOSS"].update(task="bce", label_smooth=0.0); c2 = copy.deepcopy(c1); c2["LOSS"].update(task="focal", focal_gamma=0.0); c3 = copy.deepcopy(c1); c3["LOSS"].update(task="focal", focal_gamma=2.0)
    torch.manual_seed(0); lg = torch.randn(1, 6, 3); y = (torch.rand(1, 6, 3) > 0.5).float(); mk = torch.ones(1, 6, 3); w = torch.ones(1, 6); o = {"logit": lg}
    assert abs(float(task_loss(o, y, mk, w, c1)) - float(task_loss(o, y, mk, w, c2))) < 1e-6
    easy = {"logit": torch.where(y > 0, torch.full_like(lg, 6.0), torch.full_like(lg, -6.0))}; assert float(task_loss(easy, y, mk, w, c3, False)) < 0.01 * float(task_loss(easy, y, mk, w, c1, False))
    mk2 = mk.clone(); mk2[0, 3:] = 0; lg2 = lg.clone(); lg2[0, 3:] += 50; assert abs(float(task_loss(o, y, mk2, w, c1)) - float(task_loss({"logit": lg2}, y, mk2, w, c1))) < 1e-6, "masked steps must not contribute"
    yb = torch.zeros(1, 20, 1); yb[0, :2] = 1; mkb = torch.ones(1, 20, 1); allneg = {"logit": torch.full((1, 20, 1), -4.0)}; assert float(task_loss(allneg, yb, mkb, torch.ones(1, 20), c1, True)) > 2.0 * float(task_loss(allneg, yb, mkb, torch.ones(1, 20), c1, False)), "balance: missing the rare positives costs more"
    assert float(task_loss(o, y, mk, torch.full((1, 6), 0.5), c1, False)) == float(task_loss(o, y, mk, torch.ones(1, 6), c1, False)), "uniform tier weight cancels in the mean"
    # GRL flips the gradient sign
    x = torch.ones(3, requires_grad=True); grad_reverse(x, 0.5).sum().backward(); assert torch.allclose(x.grad, -0.5 * torch.ones(3))
    # everything together: finite loss, gradients reach the encoder, logs carry cf_differs_frac
    cfg["LOSS"].update(lambda1=0.1, lambda2=0.05, CF_TYPE=["adjacent_swap", "reverse_window"]); cfg["LOSS"]["STYLE_ADV"].update(on=True, beta=0.1); cfg["GAMMA_PRE"] = 2.0; assign_style_classes(recs)
    for at in ("proposal", "causal_transformer"):
        cfg["ATTN_TYPE"] = at; torch.manual_seed(0); m = RiskModel(cfg, ds.video_dim); sc = torch.tensor([recs[i]["style_cls"] for i in [0, 1, 2, 3, 8, 9, 10, 11]])
        tot, logs, _ = compute_loss(m, b, cfg, rng, sc); tot.backward(); assert math.isfinite(logs["total"]) and "cf_differs_frac" in logs and "attn" in logs and "style_adv" in logs and any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.enc.parameters())
    return fr, sw, float(rv)

_fr, _sw, _rv = _selftest_s10()
print("S10 OK  fraction of counterfactuals that actually differ from the real sequence:", {k: round(v, 2) for k, v in _fr.items()})
print(f"   mean input change: adjacent_swap {_sw:.4f} vs reverse_window {_rv:.4f} (the proposal's single swap barely perturbs a smooth ramp: log cf_differs_frac in every run)")

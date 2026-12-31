# %% [markdown]
# ## S8. Entity-relation encoder, future-latent predictor, sparse autoencoder (label-free)
#
# **BEFORE RUNNING THIS CELL: NOTHING TO CHANGE (MODEL.*, SAE.* IN S1 ARE THE SETTINGS; S15 SEARCHES THEM). NO VIOLENCE LABEL IS READ ANYWHERE IN THIS SECTION (A TEST CHECKS THE SOURCE TEXT).**
# *Why:* parts 1 to 3 of Architecture A learn from video alone.
# **Entity-relation encoder** (HIG's person / interaction / scene idea, without scene-graph labels): level 1 is a causal GRU per person slot (reset when the track id changes); level 2 builds a latent for each of the top-M pairs from both person states, their difference and the raw relative geometry,
# then runs a second causal GRU per pair; level 3 attention-pools persons, pairs, background and global tokens into the situation state `h_t` (the attention weights are kept for the explanation card).
# **Future-latent predictor:** a 2-layer causal transformer reads the last 12 states and predicts the centred frozen-encoder tokens at +0.8, +1.6, +2.4 s as *differences from the current token*, plus the mean token over 2-5 s and 5-10 s (coarse, weight 0.5), globally and per person; loss = 1 - cosine + a small smooth L1; absent persons are masked.
# Targets come from the frozen encoder, so the objective cannot collapse to a constant. By-products: surprise `e_t` (error of the prediction made one step earlier for step t, so it is causal) and latent speed `u_t = |h_t - h_{t-1}|`.
# It only means something if it beats two trivial predictors: **copy the last token** and **predict the camera average**; `trivial_losses` computes both on the same loss.
# **Top-k sparse autoencoder:** `h_t` (d) -> 4,096 features, keep the 16 largest, reconstruct `h_t`; decoder columns normalised; an auxiliary loss revives dead features; healthy: > 90% of features fire, > 90% variance explained, no feature on > 5% of steps.

# %%
try: torch.backends.mha.set_fastpath_enabled(False)      # the fused eval fast path does not support per-head float masks
except Exception: pass

def _gru_scan(cell, x, reset):
    """Run a GRUCell over time with hidden-state resets. x [B,T,...,I], reset [B,T,...] bool (True: start from zero at this step). Returns [B,T,...,H]."""
    B, T = x.shape[:2]; lead = x.shape[2:-1]; H = cell.hidden_size; h = x.new_zeros(*([B] + list(lead) + [H])); outs = []
    for t in range(T):
        h = torch.where(reset[:, t].unsqueeze(-1), torch.zeros_like(h), h)
        h = cell(x[:, t].reshape(-1, x.shape[-1]), h.reshape(-1, H)).reshape(h.shape); outs.append(h)
    return torch.stack(outs, 1)

class EntityEncoder(nn.Module):
    """Levels 1-3. Inputs (batch dict, all centred tokens): cglob [B,T,De], cbg [B,T,De], cper [B,T,N,De], pmask [B,T,N] bool, geo [B,T,N,57], pid [B,T,N] long, pairs [B,T,M,2] long (-1 pad).
    Returns dict(h [B,T,d], person [B,T,N,d], pair [B,T,M,d], attn [B,T,heads,N+M+2])."""
    def __init__(self, d_enc, d=256, heads=4, dropout=0.1, pair_hidden=256, M=4):
        super().__init__(); self.d, self.M = d, M
        self.pg, self.pb, self.pp = nn.Linear(d_enc, d), nn.Linear(d_enc, d), nn.Linear(d_enc, d)
        self.geo = nn.Sequential(nn.Linear(GEO_DIM, d), nn.ReLU(), nn.Linear(d, d)); self.type_emb = nn.Parameter(torch.zeros(4, d)); nn.init.normal_(self.type_emb, std=0.02)
        self.gru1 = nn.GRUCell(d, d); self.pair_mlp = nn.Sequential(nn.Linear(3 * d + 5, pair_hidden), nn.ReLU(), nn.Linear(pair_hidden, d)); self.gru2 = nn.GRUCell(d, d)
        self.query = nn.Parameter(torch.randn(1, 1, d) * 0.02); self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True); self.norm = nn.LayerNorm(d); self.heads = heads

    def forward(self, b):
        B, T, N = b["pmask"].shape; M = b["pairs"].shape[2]
        g = self.pg(b["cglob"]) + self.type_emb[0]; bg = self.pb(b["cbg"]) + self.type_emb[1]
        p = (self.pp(b["cper"]) + self.geo(b["geo"]) + self.type_emb[2]) * b["pmask"].unsqueeze(-1)
        pid = b["pid"]; prev = torch.cat([torch.full_like(pid[:, :1], -2), pid[:, :-1]], 1); reset = (pid != prev) | (pid < 0)         # new / lost track: restart this slot
        s = _gru_scan(self.gru1, p, reset) * b["pmask"].unsqueeze(-1)                                                                  # [B,T,N,d] person states
        pr = b["pairs"]; i, j = pr[..., 0].clamp(min=0), pr[..., 1].clamp(min=0); valid = (pr[..., 0] >= 0) & (pr[..., 1] >= 0)
        gather = lambda x, k: torch.gather(x, 2, k.unsqueeze(-1).expand(-1, -1, -1, x.shape[-1]))
        si, sj = gather(s, i), gather(s, j); geo = b["geo"]; gi, gj = gather(geo, i), gather(geo, j); h_i = gi[..., 3].clamp(min=1e-3)
        rel = torch.stack([(gj[..., 0] - gi[..., 0]) / h_i, (gj[..., 1] - gi[..., 1]) / h_i, gj[..., 3] / h_i, (gj[..., 4] - gi[..., 4]) / h_i, (gj[..., 5] - gi[..., 5]) / h_i], -1)
        pv = self.pair_mlp(torch.cat([si, sj, si - sj, rel], -1)) * valid.unsqueeze(-1)
        pi, pj = torch.gather(pid, 2, i), torch.gather(pid, 2, j); key = torch.stack([pi, pj], -1); pkey = torch.cat([torch.full_like(key[:, :1], -2), key[:, :-1]], 1)
        preset = (key != pkey).any(-1) | ~valid; ps = _gru_scan(self.gru2, pv, preset) * valid.unsqueeze(-1)                                 # [B,T,M,d] pair states
        toks = torch.cat([s, ps, bg.unsqueeze(2), g.unsqueeze(2)], 2); km = torch.cat([b["pmask"], valid, torch.ones(B, T, 2, dtype=torch.bool, device=g.device)], 2)
        toks2 = toks.reshape(B * T, N + M + 2, self.d); km2 = ~km.reshape(B * T, N + M + 2)
        km2 = km2.clone(); km2[:, -1] = False                                                                                           # the global token is always present
        out, w = self.attn(self.query.expand(B * T, 1, -1), toks2, toks2, key_padding_mask=km2, need_weights=True, average_attn_weights=False)
        h = self.norm(out.squeeze(1)).reshape(B, T, self.d)
        return dict(h=h, person=s, pair=ps, attn=w.squeeze(2).reshape(B, T, self.heads, N + M + 2), pair_valid=valid)

class Predictor(nn.Module):
    """Causal transformer over the last `context` states (banded mask with a learned relative-position bias per head, so any video length works). Predicts K = len(near)+len(coarse) residual targets
    for the global token and for every person. Input h [B,T,d], person states [B,T,N,d] -> glob_pred [B,T,K,De], per_pred [B,T,N,K,De], z [B,T,d]."""
    def __init__(self, d, d_enc, K, layers=2, heads=4, dropout=0.1, context=12):
        super().__init__(); self.context, self.K, self.d_enc, self.heads = context, K, d_enc, heads
        self.rel = nn.Parameter(torch.zeros(heads, context)); layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, batch_first=True, norm_first=True); self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.gh = nn.Linear(d, K * d_enc); self.ph = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(), nn.Linear(d, K * d_enc))
    def mask(self, T, dev):
        """Boolean block mask [T,T] (True = blocked): future steps and steps older than `context`."""
        i = torch.arange(T, device=dev); delta = i[:, None] - i[None, :]; return (delta < 0) | (delta >= self.context)
    def bias_mask(self, B, T, dev):
        blocked = self.mask(T, dev); delta = (torch.arange(T, device=dev)[:, None] - torch.arange(T, device=dev)[None, :]).clamp(0, self.context - 1)
        bias = self.rel[:, delta]                                                                  # [heads,T,T]
        m = torch.where(blocked.unsqueeze(0), torch.full_like(bias, float("-inf")), bias); return m.unsqueeze(0).expand(B, -1, -1, -1).reshape(B * self.heads, T, T)
    def forward(self, h, person):
        B, T, d = h.shape; z = self.enc(h, mask=self.bias_mask(B, T, h.device)); N = person.shape[2]
        gp = self.gh(z).reshape(B, T, self.K, self.d_enc); pp = self.ph(torch.cat([z.unsqueeze(2).expand(-1, -1, N, -1), person], -1)).reshape(B, T, N, self.K, self.d_enc)
        return gp, pp, z

def make_targets(cglob, cper, valid, pmask, pid, near, coarse):
    """Residual targets from the (frozen, centred) tokens. cglob [B,T,De], cper [B,T,N,De], valid [B,T] bool, pmask [B,T,N], pid [B,T,N].
    near: steps ahead (e.g. [1,2,3]); coarse: [[a,b],...] step ranges whose mean token is the target. Each target is written as a difference from the current token.
    Returns tg [B,T,K,De], tm [B,T,K], tp [B,T,N,K,De], tpm [B,T,N,K]. A target is valid only if the needed future steps exist (coarse: at least its first step) and (persons) the same track is present at t and at the target step(s)."""
    B, T, De = cglob.shape; N = cper.shape[2]; K = len(near) + len(coarse); tg = cglob.new_zeros(B, T, K, De); tm = torch.zeros(B, T, K, device=cglob.device); tp = cper.new_zeros(B, T, N, K, De); tpm = torch.zeros(B, T, N, K, device=cglob.device)
    for k, a in enumerate(list(near) + [tuple(c) for c in coarse]):
        rng = [a] if isinstance(a, int) else list(range(a[0], a[1] + 1))
        sg = torch.zeros(B, T, De, device=cglob.device); cnt = torch.zeros(B, T, device=cglob.device); sp = torch.zeros(B, T, N, De, device=cglob.device); cp = torch.zeros(B, T, N, device=cglob.device)
        for a_ in rng:
            if a_ >= T: continue
            v = valid[:, a_:] & valid[:, : T - a_]; sg[:, : T - a_] += cglob[:, a_:] * v.unsqueeze(-1); cnt[:, : T - a_] += v.float()
            same = (pid[:, a_:] == pid[:, : T - a_]) & pmask[:, a_:] & pmask[:, : T - a_]; sp[:, : T - a_] += cper[:, a_:] * same.unsqueeze(-1); cp[:, : T - a_] += same.float()
        first = rng[0]; ok_g = cnt > 0; ok_p = cp > 0
        if isinstance(a, int): ok_g = cnt >= len(rng); ok_p = cp >= len(rng)
        tg[:, :, k] = torch.where(ok_g.unsqueeze(-1), sg / cnt.clamp(min=1).unsqueeze(-1) - cglob, torch.zeros_like(sg)); tm[:, :, k] = (ok_g & valid).float()
        tp[:, :, :, k] = torch.where(ok_p.unsqueeze(-1), sp / cp.clamp(min=1).unsqueeze(-1) - cper, torch.zeros_like(sp)); tpm[:, :, :, k] = (ok_p & pmask).float()
    return tg, tm, tp, tpm

def cos_loss_map(pred, tgt, smooth=0.1):
    """Per-item loss: 1 - cosine(pred, tgt) + smooth * smooth-L1 (summed over the last dim, averaged by its size)."""
    c = 1 - F.cosine_similarity(pred, tgt, dim=-1, eps=1e-6); return c + smooth * F.smooth_l1_loss(pred, tgt, reduction="none").mean(-1)

def predictor_loss(gp, pp, tg, tm, tp, tpm, near_n, coarse_w=0.5, smooth=0.1, per_weight=1.0):
    """Masked mean loss, coarse targets weighted `coarse_w`. Returns (loss, parts dict). `parts['surprise']` [B,T]: loss of the nearest target (k=0) per step."""
    K = tg.shape[2]; w = torch.tensor([1.0] * near_n + [coarse_w] * (K - near_n), device=gp.device)
    lg = cos_loss_map(gp, tg, smooth) * tm * w; lp = cos_loss_map(pp, tp, smooth) * tpm * w
    loss_g = lg.sum() / (tm * w).sum().clamp(min=1); loss_p = lp.sum() / (tpm * w).sum().clamp(min=1)
    return loss_g + per_weight * loss_p, dict(glob=loss_g.detach(), person=loss_p.detach(), near_g=(cos_loss_map(gp[:, :, 0], tg[:, :, 0], smooth) * tm[:, :, 0]).detach())

def surprise_series(gp, pp, cglob, cper, valid, pmask, pid, smooth=0.1):
    """Causal surprise e_t [B,T] (global) and per-person [B,T,N]: error of the prediction made at t-1 for the +1 step target (the cosine distance of the residual). e_0 = 0."""
    B, T, De = cglob.shape; e = torch.zeros(B, T, device=cglob.device); ep = torch.zeros(B, T, pid.shape[2], device=cglob.device)
    if T < 2: return e, ep
    true_res = cglob[:, 1:] - cglob[:, :-1]; pr = gp[:, :-1, 0]; e[:, 1:] = (1 - F.cosine_similarity(pr, true_res, dim=-1, eps=1e-6)) * (valid[:, 1:] & valid[:, :-1])
    tr_p = cper[:, 1:] - cper[:, :-1]; pr_p = pp[:, :-1, :, 0]; same = (pid[:, 1:] == pid[:, :-1]) & pmask[:, 1:] & pmask[:, :-1]
    ep[:, 1:] = (1 - F.cosine_similarity(pr_p, tr_p, dim=-1, eps=1e-6)) * same
    return e, ep

def trivial_losses(tg, tm, tp, tpm, cglob, cper, near_n, coarse_w=0.5, smooth=0.1):
    """Same loss for the two trivial predictors. copy-last: predicted residual 0. camera-average: predicts the (centred) camera mean, i.e. ~0 token, so the residual is -current token."""
    z = torch.zeros_like(tg); zp = torch.zeros_like(tp)
    copy_l, _ = predictor_loss(z, zp, tg, tm, tp, tpm, near_n, coarse_w, smooth)
    cam_g = (-cglob).unsqueeze(2).expand_as(tg); cam_p = (-cper).unsqueeze(3).expand_as(tp); cam, _ = predictor_loss(cam_g, cam_p, tg, tm, tp, tpm, near_n, coarse_w, smooth)
    return copy_l.detach(), cam.detach()

class TopKSAE(nn.Module):
    """Top-k sparse autoencoder with normalised decoder columns and an auxiliary dead-feature loss (AuxK style)."""
    def __init__(self, d, features=4096, k=16, aux_k=32, aux_coef=0.03):
        super().__init__(); self.d, self.F, self.k, self.aux_k, self.aux_coef = d, features, k, min(aux_k, features), aux_coef
        self.enc = nn.Linear(d, features); self.pre_bias = nn.Parameter(torch.zeros(d)); self.dec = nn.Parameter(torch.randn(d, features) / math.sqrt(d)); self.normalise()
        self.register_buffer("since_fired", torch.zeros(features)); self.register_buffer("fired_ever", torch.zeros(features, dtype=torch.bool))
    @torch.no_grad()
    def normalise(self): self.dec.data = self.dec.data / self.dec.data.norm(dim=0, keepdim=True).clamp(min=1e-8)
    def encode(self, x):
        pre = F.relu(self.enc(x - self.pre_bias)); v, i = pre.topk(self.k, dim=-1); return v, i, pre
    def decode_sparse(self, v, i): return (self.dec.t()[i] * v.unsqueeze(-1)).sum(-2) + self.pre_bias
    def dense(self, v, i):
        a = torch.zeros(*v.shape[:-1], self.F, device=v.device, dtype=v.dtype); return a.scatter(-1, i, v)
    def forward(self, x, dead_after=40):
        """Returns (loss, dict). `x` [n,d]. Dead = not fired for `dead_after` batches."""
        v, i, pre = self.encode(x); rec = self.decode_sparse(v, i); mse = F.mse_loss(rec, x)
        with torch.no_grad():
            fired = torch.zeros(self.F, dtype=torch.bool, device=x.device); fired[i.reshape(-1)] = True; self.since_fired += 1; self.since_fired[fired] = 0; self.fired_ever |= fired
        dead = self.since_fired >= dead_after; aux = x.new_zeros(())
        if dead.any() and self.aux_coef > 0:
            pd = pre.masked_fill(~dead, -1e9); kk = min(self.aux_k, int(dead.sum())); av, ai = pd.topk(kk, dim=-1); res = (x - rec).detach(); ar = (self.dec.t()[ai] * av.unsqueeze(-1)).sum(-2)
            aux = F.mse_loss(ar, res) / res.pow(2).mean().clamp(min=1e-8)
        return mse + self.aux_coef * aux, dict(mse=mse.detach(), aux=aux.detach(), dead=int(dead.sum()))
    @torch.no_grad()
    def resample_dead(self, x, dead_after=40):
        """Re-initialise dead features from poorly reconstructed examples (decoder column = normalised residual, encoder row to match). Returns the number resampled."""
        dead = (self.since_fired >= dead_after).nonzero().squeeze(-1)
        if len(dead) == 0 or len(x) == 0: return 0
        v, i, _ = self.encode(x); err = (x - self.decode_sparse(v, i)).pow(2).sum(-1); n = min(len(dead), len(x)); pick = err.topk(n).indices
        for f, j in zip(dead[:n], pick):
            r = (x[j] - self.pre_bias); r = r / r.norm().clamp(min=1e-8); self.dec.data[:, f] = r; self.enc.weight.data[f] = r * 0.2; self.enc.bias.data[f] = 0; self.since_fired[f] = 0
        return int(n)
    @torch.no_grad()
    def health(self, X):
        """Variance explained, share of features that ever fire, max firing rate, dead share over the matrix X [n,d] (n large: chunked)."""
        rec_err = 0.0; tot = 0.0; fire = torch.zeros(self.F, device=X.device); mean = X.mean(0)
        for c in torch.split(X, 4096):
            v, i, _ = self.encode(c); rec_err += float(((c - self.decode_sparse(v, i)) ** 2).sum()); tot += float(((c - mean) ** 2).sum()); fire.index_add_(0, i.reshape(-1), torch.ones(i.numel(), device=X.device))
        rate = fire / len(X); return dict(var_explained=1 - rec_err / max(tot, 1e-12), frac_fire=float((fire > 0).float().mean()), max_rate=float(rate.max()), dead_frac=float((fire == 0).float().mean()))

def batch_to_device(b, dev):
    return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in b.items()}

def trunk_forward(enc, pred, b, near_n):
    """Encoder + predictor on a batch. Returns dict with enc outputs, predictions, targets, surprise."""
    o = enc(b); gp, pp, z = pred(o["h"], o["person"]); tg, tm, tp, tpm = make_targets(b["cglob"], b["cper"], b["valid"], b["pmask"], b["pid"], b["near"], b["coarse"])
    return dict(o=o, gp=gp, pp=pp, z=z, tg=tg, tm=tm, tp=tp, tpm=tpm)

def _toy_batch(B=2, T=14, N=3, De=12, M=2, seed=0, drift=True):
    """A world whose future is predictable: tokens drift smoothly along a fixed direction per person."""
    g = torch.Generator().manual_seed(seed); base = torch.randn(B, N, De, generator=g); dirv = torch.randn(B, N, De, generator=g) * 0.4
    t = torch.arange(T).float().view(1, T, 1, 1); cper = base.unsqueeze(1) + t * dirv.unsqueeze(1) * (1 if drift else 0) + 0.02 * torch.randn(B, T, N, De, generator=g)
    cglob = cper.mean(2); pmask = torch.ones(B, T, N, dtype=torch.bool); pid = torch.arange(N).view(1, 1, N).expand(B, T, N).clone()
    pairs = torch.tensor([[0, 1], [1, 2]][:M]).view(1, 1, M, 2).expand(B, T, M, 2).clone(); geo = torch.rand(B, T, N, GEO_DIM, generator=g) * 0.5 + 0.1
    return dict(cglob=cglob, cbg=torch.randn(B, T, De, generator=g) * 0.1, cper=cper, pmask=pmask, geo=geo, pid=pid, pairs=pairs, valid=torch.ones(B, T, dtype=torch.bool), near=[1, 2], coarse=[(3, 4)])

def _selftest_s8():
    torch.manual_seed(0); b = _toy_batch(); B, T, N, De = b["cper"].shape; d = 16
    enc = EncoderM = EntityEncoder(De, d=d, heads=4, dropout=0.0, pair_hidden=16, M=2).eval(); K = 3; pred = Predictor(d, De, K, layers=2, heads=4, dropout=0.0, context=6).eval()
    with torch.no_grad(): o = enc(b)
    assert o["h"].shape == (B, T, d) and o["person"].shape == (B, T, N, d) and o["pair"].shape == (B, T, 2, d) and o["attn"].shape == (B, T, 4, N + 2 + 2)
    assert torch.allclose(o["attn"].sum(-1), torch.ones(B, T, 4), atol=1e-4), "attention weights sum to one"
    # causality: changing steps >= 8 cannot change anything before step 8 (per-track GRU, pair GRU, attention pool, predictor)
    b2 = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in b.items()}; b2["cper"][:, 8:] += 3.0; b2["cglob"][:, 8:] -= 2.0; b2["geo"][:, 8:] += 1.0
    with torch.no_grad():
        o2 = enc(b2); gp, pp, _ = pred(o["h"], o["person"]); gp2, pp2, _ = pred(o2["h"], o2["person"])
    assert torch.allclose(o["h"][:, :8], o2["h"][:, :8], atol=1e-5) and torch.allclose(o["pair"][:, :8], o2["pair"][:, :8], atol=1e-5), "encoder must be causal"
    assert torch.allclose(gp[:, :8], gp2[:, :8], atol=1e-5) and torch.allclose(pp[:, :8], pp2[:, :8], atol=1e-5), "predictor must be causal"
    # the predictor's banded mask: position t cannot see steps older than `context`
    pm = pred.mask(10, "cpu"); assert (not pm[9, 9]) and (not pm[9, 4]) and pm[9, 3] and pm[3, 5]
    with torch.no_grad(): assert pred(torch.randn(1, 700, d), torch.randn(1, 700, N, d))[0].shape == (1, 700, K, De), "any video length works"
    # per-track GRU resets when the id changes: a new id at step 5 in slot 0 -> state equals a fresh start
    b3 = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in b.items()}; b3["pid"][:, 5:, 0] = 99
    with torch.no_grad(): o3 = enc(b3)
    b4 = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in b3.items()}; b4["cper"][:, :5, 0] += 5.0
    with torch.no_grad(): o4 = enc(b4)
    assert torch.allclose(o3["person"][:, 5:, 0], o4["person"][:, 5:, 0], atol=1e-5), "after an id change the slot must not remember the old track"
    # targets: known answers on the toy world
    tg, tm, tp, tpm = make_targets(b["cglob"], b["cper"], b["valid"], b["pmask"], b["pid"], b["near"], b["coarse"])
    assert torch.allclose(tg[:, 0, 0], b["cglob"][:, 1] - b["cglob"][:, 0]) and torch.allclose(tg[:, 2, 1], b["cglob"][:, 4] - b["cglob"][:, 2]) and torch.allclose(tg[:, 1, 2], (b["cglob"][:, 4:6].mean(1) - b["cglob"][:, 1]), atol=1e-5)
    assert tm[:, -1, 0].sum() == 0 and tm[:, -2, 1].sum() == 0 and tm[:, 0, 2].sum() == B and tm[:, -2, 2].sum() == 0, "no target beyond the clip end"
    b5 = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in b.items()}; b5["pmask"][:, 4, 1] = False
    _, _, _, tpm5 = make_targets(b5["cglob"], b5["cper"], b5["valid"], b5["pmask"], b5["pid"], b5["near"], b5["coarse"]); assert tpm5[:, 3, 1, 0].sum() == 0 and tpm5[:, 4, 1].sum() == 0, "absent persons are masked"
    # the predictor must beat both trivial predictors on a predictable world (and the trivial ones are worse than a trained model)
    enc.train(); pred.train(); opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=3e-3)
    for it in range(400):
        bt = _toy_batch(B=8, T=14, seed=100 + it)                    # fresh random worlds every step: no memorising
        o = enc(bt); gp, pp, _ = pred(o["h"], o["person"]); tg, tm, tp, tpm = make_targets(bt["cglob"], bt["cper"], bt["valid"], bt["pmask"], bt["pid"], bt["near"], bt["coarse"])
        loss, parts = predictor_loss(gp, pp, tg, tm, tp, tpm, 2); opt.zero_grad(); loss.backward(); opt.step()
    enc.eval(); pred.eval(); bv = _toy_batch(B=4, T=14, seed=2)
    with torch.no_grad():
        o = enc(bv); gp, pp, _ = pred(o["h"], o["person"]); tg, tm, tp, tpm = make_targets(bv["cglob"], bv["cper"], bv["valid"], bv["pmask"], bv["pid"], bv["near"], bv["coarse"])
        lv, _ = predictor_loss(gp, pp, tg, tm, tp, tpm, 2); lcopy, lcam = trivial_losses(tg, tm, tp, tpm, bv["cglob"], bv["cper"], 2)
        e, ep = surprise_series(gp, pp, bv["cglob"], bv["cper"], bv["valid"], bv["pmask"], bv["pid"])
    print(f"predictor val loss {float(lv):.3f} | copy-last {float(lcopy):.3f} | camera-average {float(lcam):.3f}"); assert lv < 0.8 * min(lcopy, lcam), "the predictor must beat both trivial predictors"
    assert e.shape == (4, 14) and float(e[:, 0].abs().sum()) == 0 and ep.shape == (4, 14, 3)
    # sparse autoencoder: exactly k active, unit-norm decoder columns, dead-feature revival, healthy on a low-rank world
    torch.manual_seed(1); sae = TopKSAE(16, features=64, k=4, aux_k=8); X = torch.randn(2000, 6) @ torch.randn(6, 16)
    v, i, _ = sae.encode(X[:10]); assert v.shape == (10, 4) and (sae.dense(v, i) != 0).sum(-1).max() <= 4 and torch.allclose(sae.dec.norm(dim=0), torch.ones(64), atol=1e-5)
    opt = torch.optim.Adam(sae.parameters(), lr=3e-3)
    for it in range(600):
        idx = torch.randint(0, len(X), (256,)); loss, st = sae(X[idx], dead_after=20); opt.zero_grad(); loss.backward(); opt.step(); sae.normalise()
        if it % 100 == 99: sae.resample_dead(X[idx], dead_after=20)
    hh = sae.health(X); print("SAE health:", {k: round(v, 3) for k, v in hh.items()}); assert hh["var_explained"] > 0.85 and hh["frac_fire"] > 0.5
    # label-free: the model code never touches onset labels (names used by the compiled code are scanned; inspect.getsource does not work inside a notebook)
    for fn in (EntityEncoder, Predictor, TopKSAE, make_targets, predictor_loss, surprise_series): assert label_free_modules_clean(" ".join(code_names(fn))) == [], "label-free code mentions labels"
    print("S8 self-test ok: shapes, attention, causality, id reset, targets, beats trivial predictors, SAE top-k / revival / health, label-free")

_selftest_s8()

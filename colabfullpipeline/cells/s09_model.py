# %% [markdown]
# ## S9. The sequence model (module M10, Algorithms 2 and 3)
#
# **BEFORE RUNNING THIS CELL: NOTHING TO CHANGE.**
# *Why:* per step the model sees a small interaction graph (people, directed pair features, Algorithm 2 links) plus video, audio, object and context blocks. A graph encoder
# gives g_t; a fusion layer with per-block projections and modality dropout gives z_t; the STRD memory attends over the last `MEMORY_S` seconds of z; heads output the risk that
# violence begins within each horizon. Everything is **causal**: the output at step t is a function of steps <= t only (tested for every attention type).
# Missing blocks are masked by their availability flag. `MONOTONE_HORIZONS` makes R(2 s) <= R(5 s) <= R(10 s) true by construction, since the events are nested.

# %%
import torch.nn as nn
import torch.nn.functional as F

GROUPS = dict(context=CONTEXT_BLOCKS, objects=OBJECT_BLOCKS, audio=["audio"])


def group_blocks(cfg):
    """Blocks of each fusion group that are switched on in CONFIG (graph and video are handled separately)."""
    return {g: [b for b in bl if cfg["BLOCKS"].get(b, False)] for g, bl in GROUPS.items()}


def group_dims(cfg, video_dim):
    gb = group_blocks(cfg); return {g: sum(BLOCK_DIMS[b] + 1 for b in bl) for g, bl in gb.items()} | {"video": video_dim + 1}


def pad_batch(items):
    """Collate a list of per-clip tensors dicts into padded batch tensors with a validity mask (B,S)."""
    S = max(len(it["valid"]) for it in items); out = {}
    for k in items[0]:
        if k in ("clip_id", "meta"):
            out[k] = [it[k] for it in items]; continue
        arrs = []
        for it in items:
            a = it[k]; pad = [(0, S - a.shape[0])] + [(0, 0)] * (a.ndim - 1); arrs.append(F.pad(a, [p for pp in reversed(pad) for p in pp]))
        out[k] = torch.stack(arrs)
    return out


class RecordDataset(torch.utils.data.Dataset):
    """Records -> tensors. Per step: nodes, node_mask, edges, adj, one vector per fusion group ([block values * avail, avail flags]), video, targets. Long clips are cropped
    to MAX_TRAIN_STEPS (random window when train=True, else the first window; evaluation uses full-length forward passes via `full_item`)."""

    def __init__(self, recs, cfg, train=True, video_dim=None, seed=0):
        self.recs, self.cfg, self.train = recs, cfg, train; self.rng = np.random.RandomState(seed); self.gb = group_blocks(cfg)
        vd = [r["steps"]["video"].shape[1] for r in recs if r["steps"]["video"] is not None]; self.video_dim = video_dim or (vd[0] if vd else 8)

    def __len__(self):
        return len(self.recs)

    def full_item(self, i, lo=0, hi=None):
        r = self.recs[i]; st = r["steps"]; S = len(st["times"]); hi = S if hi is None else hi; sl = slice(lo, hi); f = lambda a: torch.from_numpy(np.ascontiguousarray(a[sl])).float()
        it = dict(nodes=f(st["nodes"]), node_mask=f(st["node_mask"]), edges=f(st["edges"]), adj=f(st["adj"]), valid=torch.ones(hi - lo), times=f(st["times"]))
        for g, bl in self.gb.items():
            parts = [np.concatenate([st["blocks"][b] * st["avail"][b][:, None], st["avail"][b][:, None].astype(np.float32)], 1) for b in bl]
            it[g] = f(np.concatenate(parts, 1)) if parts else torch.zeros(hi - lo, 0)
        v = st["video"]; va = st["video_avail"].astype(np.float32)[:, None]
        it["video"] = f(np.concatenate([(v if v is not None else np.zeros((S, self.video_dim), np.float32)) * va, va], 1))
        it["y"] = f(r["y"]); it["mask"] = f(r["mask"]) * float(r["weight"] > 0); it["pre"] = f(r["pre"]); it["weight"] = torch.full((hi - lo,), float(r["weight"]))
        aux = np.zeros(S, np.int64); aux[r["pre"] > 0] = 1
        if r.get("T_e") is not None:
            aux[st["times"] >= r["T_e"]] = 2
        it["aux"] = torch.from_numpy(aux[sl]); it["style_cls"] = torch.full((hi - lo,), float(r.get("style_cls", 0))); it["clip_id"] = r["clip_id"]; it["meta"] = dict(dataset=r["dataset"], klass=r["klass"])
        return it

    def __getitem__(self, i):
        S = len(self.recs[i]["steps"]["times"]); L = self.cfg["MAX_TRAIN_STEPS"]
        lo = int(self.rng.randint(0, S - L + 1)) if (self.train and S > L) else 0
        return self.full_item(i, lo, min(S, lo + L))


# ---------- graph encoders (plain torch, dense; N <= 6 people) ----------
class GraphEncoder(nn.Module):
    """x nodes (B,N,Dn), m node mask (B,N), e edges (B,N,N,De), a adj (B,N,N) -> g (B, out). kind in ENCODER choices."""

    def __init__(self, kind, dn, de, hidden, out, layers, dropout):
        super().__init__(); self.kind = kind; self.inp = nn.Sequential(nn.Linear(dn, hidden), nn.ReLU()); self.drop = nn.Dropout(dropout)
        if kind == "mlp_pool":
            self.pair = nn.Sequential(nn.Linear(2 * dn + de + 1, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.ReLU())
        elif kind in ("gcn", "graphsage", "edge_mlp", "gat"):
            self.lins = nn.ModuleList([nn.Linear(hidden * (2 if kind == "graphsage" else 1), hidden) for _ in range(layers)])
            if kind == "edge_mlp":
                self.msg = nn.ModuleList([nn.Sequential(nn.Linear(hidden + de, hidden), nn.ReLU()) for _ in range(layers)])
            if kind == "gat":
                self.att_src = nn.ParameterList([nn.Parameter(0.1 * torch.randn(hidden)) for _ in range(layers)]); self.att_dst = nn.ParameterList([nn.Parameter(0.1 * torch.randn(hidden)) for _ in range(layers)])
                self.att_e = nn.ModuleList([nn.Linear(de, 1) for _ in range(layers)])
        else:
            raise ValueError(kind)
        self.out = nn.Sequential(nn.Linear(2 * hidden, out), nn.ReLU())

    def forward(self, x, m, e, a):
        B, N, _ = x.shape; eye = torch.eye(N, device=x.device)[None]; pm = (m[:, :, None] * m[:, None, :]) * (1 - eye)         # valid ordered pairs of two distinct people
        if self.kind == "mlp_pool":
            xi = x[:, :, None, :].expand(B, N, N, -1); xj = x[:, None, :, :].expand(B, N, N, -1)
            h = self.pair(torch.cat([xi, xj, e, a[..., None]], -1))                                                           # (B,N,N,H)
            hm = h.masked_fill(pm[..., None] == 0, -1e4).amax((1, 2)); hm = torch.where(pm.sum((1, 2))[:, None] > 0, hm, torch.zeros_like(hm))     # strongest pair evidence
            wsum = (a * pm).sum((1, 2))[:, None]; hw = (h * (a * pm)[..., None]).sum((1, 2)) / (wsum + 1e-6)                    # link-weighted mean
            return self.out(torch.cat([hm, hw], -1))
        h = self.inp(x) * m[..., None]; A = a * pm
        if self.kind == "gcn":
            An = (A + eye * m[:, :, None]); An = An / (An.sum(-1, keepdim=True) + 1e-6)
            for L in self.lins:
                h = self.drop(F.relu(L(An @ h))) * m[..., None]
        elif self.kind == "graphsage":
            An = A / (A.sum(-1, keepdim=True) + 1e-6)
            for L in self.lins:
                h = self.drop(F.relu(L(torch.cat([h, An @ h], -1)))) * m[..., None]
        elif self.kind == "edge_mlp":
            for L, M in zip(self.lins, self.msg):
                msg = M(torch.cat([h[:, None, :, :].expand(B, N, N, -1), e], -1)) * A[..., None]; h = self.drop(F.relu(L(msg.sum(2) + h))) * m[..., None]
        else:                                                                                                                # gat: attention over linked neighbours and self
            link = ((A > 0) | (eye.bool() & (m[:, :, None] > 0)))
            for L, s_, d_, ae in zip(self.lins, self.att_src, self.att_dst, self.att_e):
                hh = L(h); sc = F.leaky_relu((hh * s_).sum(-1)[:, :, None] + (hh * d_).sum(-1)[:, None, :] + ae(e).squeeze(-1), 0.2).masked_fill(~link, -1e4)
                al = torch.softmax(sc, -1) * link; h = self.drop(F.relu(al @ hh)) * m[..., None]
        cnt = m.sum(1, keepdim=True).clamp_min(1.0); mean = h.sum(1) / cnt; mx = h.masked_fill(m[..., None] == 0, -1e4).amax(1); mx = torch.where(m.sum(1, keepdim=True) > 0, mx, torch.zeros_like(mx))
        return self.out(torch.cat([mean, mx], -1))


def time_encoding(S, d, kind, device, learned=None):
    if kind == "none":
        return torch.zeros(S, d, device=device)
    if kind == "learned":
        return learned[:S]
    pos = torch.arange(S, device=device).float()[:, None]; i = torch.arange(0, d, 2, device=device).float()[None]; ang = pos / (10000 ** (i / d))
    te = torch.zeros(S, d, device=device); te[:, 0::2] = torch.sin(ang); te[:, 1::2] = torch.cos(ang)[:, : d // 2]; return te


def window_mask(S, M, device):
    """(S,S) bool: True where step t may attend to step i: i <= t and t - i < M (causal and a memory window)."""
    t = torch.arange(S, device=device)[:, None]; i = torch.arange(S, device=device)[None]; return (i <= t) & (t - i < M)


class RiskModel(nn.Module):
    def __init__(self, cfg, video_dim=8):
        super().__init__(); self.cfg = cfg; D = cfg["D_MODEL"]; G = cfg["GRAPH"]; self.D = D; self.H = len(cfg["HORIZONS"]); self.M = max(1, int(round(cfg["MEMORY_S"] / cfg["STEP_S"])))
        self.enc = GraphEncoder(cfg["ENCODER"], len(NODE_COLS), len(EDGE_COLS), G["hidden"], cfg["GRAPH_DIM"], G["layers"], G["dropout"])
        gd = group_dims(cfg, video_dim); self.gnames = [g for g in ("context", "objects", "audio", "video") if gd[g] > 0 and (g == "video" or group_blocks(cfg)[g])]
        P = D // 2; self.proj = nn.ModuleDict({g: nn.Sequential(nn.Linear(gd[g], P), nn.ReLU()) for g in self.gnames}); self.proj["graph"] = nn.Sequential(nn.Linear(cfg["GRAPH_DIM"], P), nn.ReLU())
        self.fuse = nn.Linear(P * (1 + len(self.gnames)), D); self.norm = nn.LayerNorm(D); self.md = cfg["MODALITY_DROPOUT"]
        self.te_learned = nn.Parameter(0.02 * torch.randn(2048, D)) if cfg["TIME_ENC"] == "learned" else None
        at = cfg["ATTN_TYPE"]
        if at == "causal_transformer":
            self.tr = nn.TransformerEncoder(nn.TransformerEncoderLayer(D, cfg["N_HEADS"], 2 * D, 0.1, batch_first=True, norm_first=True), cfg["MEM_LAYERS"])
        if at == "gru":
            self.gru = nn.GRU(D, D, batch_first=True)
        if at in ("causal_transformer", "gru"):
            self.read = nn.MultiheadAttention(D, cfg["N_HEADS"], batch_first=True)
        self.mix = nn.Sequential(nn.Linear(2 * D, D), nn.ReLU(), nn.LayerNorm(D)); self.drop = nn.Dropout(0.1)
        self.NB = int(round(max(cfg["HORIZONS"]) / cfg["STEP_S"]))
        self.head = nn.Linear(D, self.H if cfg["HEAD_TYPE"] == "horizon" else self.NB); self.aux = nn.Linear(D, 3)
        self.style_head = nn.Linear(D, 4)                                            # gradient-reversal style adversary (S10) predicts source / resolution class from z

    def fused(self, b):
        """z (B,S,D) and the graph feature g (B,S,GRAPH_DIM). Modality dropout (training only) zeroes a whole block and its availability flag."""
        B, S = b["valid"].shape; x = b["nodes"].flatten(0, 1); g = self.enc(x, b["node_mask"].flatten(0, 1), b["edges"].flatten(0, 1), b["adj"].flatten(0, 1)).view(B, S, -1)
        parts = [self.proj["graph"](g)]
        for nm in self.gnames:
            v = b[nm]
            if self.training and self.md > 0:
                keep = (torch.rand(B, 1, 1, device=v.device) >= self.md).float(); v = v * keep
            parts.append(self.proj[nm](v))
        return self.norm(self.fuse(torch.cat(parts, -1))), g

    def memory(self, z, valid):
        """STRD memory. Returns m (B,S,D) and attention weights over the window (B,S,S) or None. Causal: step t reads steps <= t within MEMORY_S."""
        B, S, D = z.shape; at = self.cfg["ATTN_TYPE"]; te = time_encoding(S, D, self.cfg["TIME_ENC"], z.device, self.te_learned)[None]; zt = z + te
        allow = window_mask(S, self.M, z.device)[None] & (valid[:, None, :] > 0)
        if at == "uniform_mean":
            w = allow.float(); w = w / w.sum(-1, keepdim=True).clamp_min(1.0); return w @ z, w
        if at == "proposal":                                                            # softmax(z_t . z_i / sqrt d) weighted sum, exactly Algorithm 3 line 12
            sc = (zt @ zt.transpose(1, 2)) / math.sqrt(D); w = torch.softmax(sc.masked_fill(~allow, -1e9), -1) * allow; w = w / w.sum(-1, keepdim=True).clamp_min(1e-9); return w @ z, w
        if at == "causal_transformer":
            h = self.tr(zt, mask=~window_mask(S, self.M, z.device), src_key_padding_mask=(valid == 0))
        else:
            h, _ = self.gru(zt)
        out, w = self.read(h, h, h, attn_mask=~window_mask(S, self.M, z.device), key_padding_mask=(valid == 0), need_weights=True, average_attn_weights=True)
        return out, w

    def risk(self, r):
        """(B,S,H) probabilities R_{t+h}, (B,S,H) logits, and the cumulative hazard Lambda for the stable loss. MONOTONE: R_h = 1 - exp(-Lambda_h), Lambda non-decreasing in h."""
        raw = self.head(r); cfg = self.cfg; Hs = cfg["HORIZONS"]
        if cfg["HEAD_TYPE"] == "hazard":                                                # discrete-time hazard per step bin, horizons derived by summing log-survival
            lam = F.softplus(raw) + 1e-6; cum = torch.cumsum(lam, -1); idx = [min(self.NB, int(round(h / cfg["STEP_S"]))) - 1 for h in Hs]; Lam = cum[..., idx]
        elif cfg["MONOTONE_HORIZONS"]:
            Lam = torch.cumsum(F.softplus(raw) + 1e-6, -1)
        else:
            return torch.sigmoid(raw), raw, None
        prob = -torch.expm1(-Lam); logit = torch.log(torch.expm1(Lam).clamp_min(1e-7)); return prob, logit, Lam

    def forward(self, b):
        z, g = self.fused(b); m, w = self.memory(z, b["valid"]); r = self.drop(self.mix(torch.cat([z, m], -1))); prob, logit, Lam = self.risk(r)
        return dict(prob=prob, logit=logit, Lam=Lam, aux=self.aux(r), attn=w, z=z, r=r, g=g)


def to_device(b, dev):
    return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in b.items()}


def _selftest_s9():
    cfg0 = copy.deepcopy(CONFIG); cfg0["BLOCKS"].update(audio=True, scene=True, vehicle_obj=True, weapon=True); cfg0.update(D_MODEL=32, GRAPH_DIM=16, N_HEADS=2, MEMORY_S=10); cfg0["GRAPH"]["hidden"] = 24
    recs = synth_records(6, 6, cfg0, seed=2, S_range=(30, 44)); ds = RecordDataset(recs, cfg0, train=False); b = pad_batch([ds[i] for i in range(4)]); S = b["valid"].shape[1]; H = len(cfg0["HORIZONS"])
    assert b["nodes"].shape == (4, S, NMAX, len(NODE_COLS)) and b["y"].shape == (4, S, H) and b["video"].shape[-1] == ds.video_dim + 1
    assert b["context"].shape[-1] == group_dims(cfg0, ds.video_dim)["context"] and b["audio"].shape[-1] == BLOCK_DIMS["audio"] + 1
    results = {}
    for enc in ("mlp_pool", "gcn", "gat", "graphsage", "edge_mlp"):
        for at in ("proposal", "causal_transformer", "gru", "uniform_mean"):
            for head, mono in (("horizon", True), ("horizon", False), ("hazard", True)):
                if (enc != "mlp_pool" and at != "proposal") or (at not in ("proposal", "gru") and head == "hazard") or (enc != "mlp_pool" and mono is False):
                    continue                                                      # a representative cross-section; the sweeps in S11 cover the rest
                cfg = copy.deepcopy(cfg0); cfg.update(ENCODER=enc, ATTN_TYPE=at, HEAD_TYPE=head, MONOTONE_HORIZONS=mono); torch.manual_seed(0); m = RiskModel(cfg, ds.video_dim).eval()
                out = m(b); assert out["prob"].shape == (4, S, H) and torch.isfinite(out["prob"]).all() and out["aux"].shape == (4, S, 3)
                if mono or head == "hazard":
                    p = out["prob"]; assert (p[..., 0] <= p[..., 1] + 1e-6).all() and (p[..., 1] <= p[..., 2] + 1e-6).all(), f"monotone violated {enc} {at} {head}"
                if out["attn"] is not None:
                    A = out["attn"]; assert (A.triu(1).abs().sum() == 0), "attention on the future"; assert torch.allclose(A.sum(-1)[b["valid"] > 0], torch.ones_like(A.sum(-1)[b["valid"] > 0]), atol=1e-4) or at in ("causal_transformer", "gru")
                # CAUSALITY: changing the inputs of steps > t must not change the output at steps <= t
                t0 = S // 2; b2 = {k: v.clone() if torch.is_tensor(v) else v for k, v in b.items()}
                for k in ("nodes", "edges", "adj", "context", "objects", "audio", "video"):
                    if k in b2 and b2[k].shape[-1] > 0:
                        b2[k][:, t0 + 1:] = torch.randn_like(b2[k][:, t0 + 1:])
                out2 = m(b2); assert torch.allclose(out["prob"][:, :t0 + 1], out2["prob"][:, :t0 + 1], atol=1e-5), f"future leak: {enc} {at} {head}"
                # gradients reach the encoder
                m.train(); loss = m(b)["prob"].mean(); loss.backward(); assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.enc.parameters()), "no gradient to the graph encoder"
                results[(enc, at, head, mono)] = float(out["prob"].mean())
    # padding invariance: a clip alone equals the same clip inside a padded batch
    cfg = copy.deepcopy(cfg0); torch.manual_seed(0); m = RiskModel(cfg, ds.video_dim).eval(); i = int(np.argmin([len(r["steps"]["times"]) for r in recs[:4]])); alone = pad_batch([ds[i]]); n_i = alone["valid"].shape[1]
    assert torch.allclose(m(alone)["prob"][0], m(b)["prob"][i, :n_i], atol=1e-5), "padding changed the output"
    # an unavailable block must not influence the model: garbage written under a False availability flag is masked out when the tensors are built
    c2 = copy.deepcopy(cfg0); c2["BLOCKS"]["gender_dyad"] = True; r0 = recs[0]; r1 = copy.deepcopy(r0); assert not r1["steps"]["avail"]["gender_dyad"].any()
    r1["steps"]["blocks"]["gender_dyad"][:] = 7.0; r1["steps"]["video"] = r1["steps"]["video"].copy(); r1["steps"]["video_avail"][:5] = False
    r0["steps"]["video_avail"] = r0["steps"]["video_avail"].copy(); r0["steps"]["video_avail"][:5] = False; r1["steps"]["video"][:5] = 9.0
    d0, d1 = RecordDataset([r0], c2, train=False).full_item(0), RecordDataset([r1], c2, train=False).full_item(0)
    assert torch.equal(d0["context"], d1["context"]) and torch.equal(d0["video"], d1["video"]), "unavailable block values leaked into the input"
    # modality dropout acts only in training
    cfgd = copy.deepcopy(cfg0); cfgd["MODALITY_DROPOUT"] = 0.9; md = RiskModel(cfgd, ds.video_dim); md.eval(); a1, a2 = md(b)["prob"], md(b)["prob"]; assert torch.allclose(a1, a2)
    md.train(); torch.manual_seed(1); t1 = md(b)["prob"]; torch.manual_seed(2); t2 = md(b)["prob"]; assert not torch.allclose(t1, t2), "dropout should change training outputs"
    # monotone head OFF can violate; report the rate (spec I5)
    cfgn = copy.deepcopy(cfg0); cfgn["MONOTONE_HORIZONS"] = False; viol = []
    for sd in range(5):
        torch.manual_seed(sd); pn = RiskModel(cfgn, ds.video_dim).eval()(b)["prob"]; viol.append(float(((pn[..., 0] > pn[..., 1]) | (pn[..., 1] > pn[..., 2])).float().mean()))
    assert max(viol) > 0.0, "independent heads at random init should show some violations (that is what MONOTONE_HORIZONS fixes)"
    return len(results), float(np.mean(viol))

_nm, _viol = _selftest_s9()
print(f"S9 OK  {_nm} model variants: shapes, R2<=R5<=R10 by construction, no attention to the future, no leak from future inputs, padding-invariant; independent heads violate ordering on {100*_viol:.0f}% of steps at init")

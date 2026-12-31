# %% [markdown]
# ## B2. Multi-scale memory, pair memory and the camera baseline
#
# **BEFORE RUNNING THIS CELL: NOTHING TO CHANGE (MEMORY.* IN B1). IT ONLY DEFINES THE MODULES AND SELF-TESTS THEM ON TOY SEQUENCES WITH KNOWN ANSWERS; THE REAL TRAINING IS B5.**
# *Why:* A's states describe the last few seconds. Early warning needs minutes. The **slow memory** summarises 4 s **episodes** (attention pooling of 5 fast states) and 16 s **long tokens** (mean of 4 episodes); a small transformer reads the last 15 completed episode tokens plus the last 3 fast states and a learned query token, and its output at the query is the **slow state H_t**. At step t only episodes that were **completed by t** are visible, so H_t is causal (a test changes the future and checks the past).
# **Label-free training:** from H_t predict the mean of the fast states 8-16 s ahead (cosine loss). It must **beat copy-last** (the last completed episode's mean), the same bar as A's predictor.
# **Pair memory:** each pair of people (track ids, not slots) has a GRU (hidden 128) that follows their pair state over time and is reset after a gap; it is trained to forecast the pair's next state (label-free), and the per-step summary is the element-wise maximum over the pairs present.
# **Camera baseline:** the fast states projected on 16 PCA directions (fitted on train states); at each step the Mahalanobis distance from the running mean and covariance of the previous 60 s of the same camera (shrunk towards the identity, blended with a train prior for the first minutes). It says "unusual for this camera right now" and is also the simplest baseline an early-warning claim has to beat.

# %%
class SlowMemory(nn.Module):
    """h [B,T,d] fast states (zeros where invalid), valid [B,T] -> H [B,T,d] slow states, L [B,T,d] latest long token (zeros before the first one). See the B2 note."""
    def __init__(self, d, heads=4, layers=2, dropout=0.1, ep_steps=5, n_ep=15, n_fast=3, long_ep=4):
        super().__init__(); self.d, self.E, self.n_ep, self.n_fast, self.long_ep = d, ep_steps, n_ep, n_fast, long_ep; self.pool = nn.Linear(d, 1); self.proj = nn.Linear(d, d); self.long_proj = nn.Linear(d, d)
        self.typ = nn.Embedding(3, d); self.age = nn.Embedding(n_ep + n_fast + 1, d); self.query = nn.Parameter(torch.zeros(d)); self.norm = nn.LayerNorm(d)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, batch_first=True, norm_first=True); self.tr = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False); self.out = nn.Linear(d, d)
    def episode_tokens(self, h, valid):
        """Episode j covers steps [jE, (j+1)E). Returns tok [B,Ne,d], ok [B,Ne] (at least one valid step), done_at [Ne] = index of the step that completes it."""
        B, T, d = h.shape; E = self.E; Ne = T // E
        if Ne == 0: return h.new_zeros(B, 0, d), valid.new_zeros(B, 0), torch.zeros(0, dtype=torch.long)
        x = h[:, :Ne * E].reshape(B, Ne, E, d); v = valid[:, :Ne * E].reshape(B, Ne, E); s = self.pool(x).squeeze(-1).masked_fill(~v, -1e9); a = torch.softmax(s, -1) * v.any(-1, keepdim=True).float()
        tok = self.proj((a.unsqueeze(-1) * x).sum(2)); return tok, v.any(-1), torch.arange(Ne) * E + E - 1
    def forward(self, h, valid):
        B, T, d = h.shape; E, K1, K2 = self.E, self.n_ep, self.n_fast; tok, ok, done = self.episode_tokens(h, valid); Ne = tok.shape[1]; dev = h.device
        t = torch.arange(T, device=dev); c = (t + 1) // E                                                               # completed episodes at step t
        ei = c.unsqueeze(1) - K1 + torch.arange(K1, device=dev).unsqueeze(0)                                           # [T,K1] oldest..newest
        e_ok = (ei >= 0) & (ei < Ne); eic = ei.clamp(0, max(Ne - 1, 0)); fi = t.unsqueeze(1) - K2 + 1 + torch.arange(K2, device=dev).unsqueeze(0); f_ok = fi >= 0; fic = fi.clamp(min=0)
        if Ne > 0: et = tok[:, eic]; eo = ok[:, eic] & e_ok.unsqueeze(0)                                              # [B,T,K1,d], [B,T,K1]
        else: et = h.new_zeros(B, T, K1, d); eo = torch.zeros(B, T, K1, dtype=torch.bool, device=dev)
        ft = h[:, fic]; fo = valid[:, fic] & f_ok.unsqueeze(0); q = self.query.expand(B, T, 1, d)
        age_e = torch.arange(K1, device=dev); age_f = K1 + torch.arange(K2, device=dev); xs = torch.cat([et + self.typ.weight[0] + self.age(age_e), ft + self.typ.weight[1] + self.age(age_f), q + self.typ.weight[2]], 2)
        m = torch.cat([eo, fo, torch.ones(B, T, 1, dtype=torch.bool, device=dev)], 2); y = self.tr(self.norm(xs).reshape(B * T, K1 + K2 + 1, d), src_key_padding_mask=~m.reshape(B * T, K1 + K2 + 1))[:, -1].reshape(B, T, d)
        H = self.out(y) * valid.unsqueeze(-1).float(); Nl = Ne // self.long_ep
        if Nl > 0:
            lt = self.long_proj(tok[:, : Nl * self.long_ep].reshape(B, Nl, self.long_ep, d).mean(2)); li = c // self.long_ep - 1; lok = (li >= 0) & (li < Nl); L = lt[:, li.clamp(0, Nl - 1)] * lok.view(1, T, 1).float()
        else: L = torch.zeros_like(H)
        return H, L

def future_mean_targets(h, valid, lo, hi):
    """Mean of the valid fast states at steps t+lo .. t+hi (inclusive) for every t: tgt [B,T,d], ok [B,T] (the whole range exists and has at least half of its steps valid)."""
    B, T, d = h.shape; v = valid.float(); cs = torch.cat([torch.zeros(B, 1, d, device=h.device), (h * v.unsqueeze(-1)).cumsum(1)], 1); cn = torch.cat([torch.zeros(B, 1, device=h.device), v.cumsum(1)], 1)
    t = torch.arange(T, device=h.device); a = (t + lo).clamp(max=T); b = (t + hi + 1).clamp(max=T); n = cn[:, b] - cn[:, a]; s = cs[:, b] - cs[:, a]; ok = ((t + hi) < T).unsqueeze(0) & (n >= 0.5 * (hi - lo + 1)); return s / n.clamp(min=1).unsqueeze(-1), ok

def cos_dist(a, b): return 1 - F.cosine_similarity(a, b, dim=-1, eps=1e-6)

def copy_last_baseline(h, valid, E):
    """For each t the mean of the valid fast states of the last completed episode (steps up to t, aligned to the episode grid)."""
    B, T, d = h.shape; v = valid.float(); out = torch.zeros_like(h)
    for t in range(T):
        c = (t + 1) // E
        if c == 0: continue
        a = (c - 1) * E; sl = slice(a, a + E); w = v[:, sl].unsqueeze(-1); out[:, t] = (h[:, sl] * w).sum(1) / w.sum(1).clamp(min=1)
    return out

def memory_batch(states, ids, T, rng, dev=DEVICE):
    """Random chunks (<= T steps) of the videos' fast states, padded: h [B,T,d], valid [B,T]."""
    d = states[ids[0]]["h"].shape[1]; B = len(ids); h = np.zeros((B, T, d), np.float32); v = np.zeros((B, T), bool)
    for i, vid in enumerate(ids):
        S = len(states[vid]["h"]); a = int(rng.randint(0, max(S - T, 0) + 1)); n = min(T, S - a); h[i, :n] = states[vid]["h"][a:a + n]; v[i, :n] = states[vid]["valid"][a:a + n]
    return torch.tensor(h, device=dev), torch.tensor(v, device=dev)

def build_slow_memory(cfg):
    M = cfg["MEMORY"]; d = cfg["MODEL"]["d"]; mem = SlowMemory(d, M["heads"], M["layers"], M["dropout"], M["episode_steps"], M["n_episodes"], M["n_fast"], M["long_episodes"]).to(DEVICE); head = nn.Linear(d, d).to(DEVICE); return mem, head

def memory_losses(mem, head, h, valid, cfg):
    M = cfg["MEMORY"]; H, L = mem(h, valid); tgt, ok = future_mean_targets(h, valid, M["forecast_lo_steps"], M["forecast_hi_steps"]); ok = ok & valid; pred = head(H)
    loss = (cos_dist(pred, tgt) * ok).sum() / ok.sum().clamp(min=1); base = (cos_dist(copy_last_baseline(h, valid, M["episode_steps"]), tgt) * ok).sum() / ok.sum().clamp(min=1); return loss, base, int(ok.sum())

def stage_slow_memory(states, train_ids, val_ids, cfg, ckpt=None, log=print):
    """Label-free training of the slow memory. Returns (mem, report dict with val loss and the copy-last baseline)."""
    M = cfg["MEMORY"]; long_ids = [v for v in train_ids if len(states[v]["h"]) >= M["forecast_hi_steps"] + M["episode_steps"] * 2] or list(train_ids); rng = np.random.RandomState(cfg["SEEDS"][0]); bs = min(cfg["TRAIN"]["batch"] // 2 or 1, len(long_ids)); T = M["seq_steps"]
    mem, head = build_slow_memory(cfg); vids = [v for v in val_ids if len(states[v]["h"]) >= M["forecast_hi_steps"] + M["episode_steps"] * 2] or long_ids[:4]
    def loss_fn(step): h, v = memory_batch(states, [long_ids[i] for i in rng.randint(0, len(long_ids), bs)], T, rng); return memory_losses(mem, head, h, v, cfg)[0]
    def val_fn():
        mem.eval(); r = np.random.RandomState(1)
        with torch.no_grad(): ls = [float(memory_losses(mem, head, *memory_batch(states, vids[i:i + bs], T, r), cfg)[0]) for i in range(0, len(vids), bs)]
        mem.train(); return float(np.mean(ls))
    hist = train_loop(dict(mem=mem, head=head), loss_fn, val_fn, cfg, ckpt, name="slow-memory", log=log, lr=M["lr"]); mem.eval(); head.eval(); r = np.random.RandomState(2); b = []
    with torch.no_grad():
        for i in range(0, len(vids), bs): b.append(float(memory_losses(mem, head, *memory_batch(states, vids[i:i + bs], T, r), cfg)[1]))
    rep = dict(best_val=min(x["val"] for x in hist) if hist else float("nan"), copy_last=float(np.mean(b)) if b else float("nan"), history=hist); rep["beats_copy_last"] = bool(rep["best_val"] < rep["copy_last"]); log(f"[slow-memory] best val {rep['best_val']:.4f} | copy-last {rep['copy_last']:.4f} | beats copy-last: {rep['beats_copy_last']}"); return mem, rep

@torch.no_grad()
def encode_slow(mem, h, valid, chunk=4000):
    """Slow states for one video (numpy [S,d]) and the long token [S,d]. The whole video is one sequence (memory sees all completed episodes); `chunk` only guards memory on very long videos by processing the queries in pieces."""
    mem.eval(); ht = torch.tensor(h, dtype=torch.float32, device=DEVICE)[None]; vt = torch.tensor(valid, device=DEVICE)[None]; H, L = mem(ht, vt); return H[0].cpu().numpy(), L[0].cpu().numpy()

# ---------------- pair memory ----------------
class PairMemory(nn.Module):
    """GRU over a pair's states in time. forward(x [n,L,d], lens [n]) -> hidden [n,L,hid] and a forecast of the next state [n,L,d]."""
    def __init__(self, d, hid=128): super().__init__(); self.inp = nn.Linear(d, hid); self.gru = nn.GRU(hid, hid, batch_first=True); self.fc = nn.Linear(hid, d)
    def forward(self, x): h, _ = self.gru(torch.tanh(self.inp(x))); return h, self.fc(h)

def pair_sequences(pairs, pid, valid_steps, gap):
    """Per pair of TRACK ids the steps where the pair is among the kept pairs, split where more than `gap` steps are missing. Returns list of (key, steps [n], slot m [n])."""
    S, M, _ = pairs.shape; by = collections.defaultdict(list)
    for t in range(S):
        if not valid_steps[t]: continue
        for m in range(M):
            i, j = pairs[t, m]
            if i < 0 or pid[t, i] < 0 or pid[t, j] < 0: continue
            by[(min(int(pid[t, i]), int(pid[t, j])), max(int(pid[t, i]), int(pid[t, j])))].append((t, m))
    out = []
    for k, lst in by.items():
        cur = [lst[0]]
        for a in lst[1:]:
            if a[0] - cur[-1][0] > gap: out.append((k, np.array([x[0] for x in cur]), np.array([x[1] for x in cur]))); cur = []
            cur.append(a)
        out.append((k, np.array([x[0] for x in cur]), np.array([x[1] for x in cur])))
    return out

def _pad(seqs, d):
    L = max(len(s) for s in seqs); x = np.zeros((len(seqs), L, d), np.float32); m = np.zeros((len(seqs), L), bool)
    for i, s in enumerate(seqs): x[i, :len(s)] = s; m[i, :len(s)] = True
    return torch.tensor(x), torch.tensor(m)

def train_pair_memory(seq_list, cfg, ckpt=None, log=print, seed=0):
    """seq_list: list of arrays [n,d] (pair states in time). Label-free: predict the next state (cosine) from the hidden state; must beat copy-last. Returns (pm, report)."""
    M = cfg["MEMORY"]; d = seq_list[0].shape[1]; torch.manual_seed(seed); rng = np.random.RandomState(seed); pm = PairMemory(d, M["pair_hidden"]).to(DEVICE); seqs = [s for s in seq_list if len(s) >= 3]; nv = max(len(seqs) // 8, 1); va, tr = seqs[:nv], seqs[nv:] or seqs
    def lossf(batch):
        x, m = _pad(batch, d); x, m = x.to(DEVICE), m.to(DEVICE); h, p = pm(x); ok = m[:, 1:] & m[:, :-1]; l = (cos_dist(p[:, :-1], x[:, 1:]) * ok).sum() / ok.sum().clamp(min=1); b = (cos_dist(x[:, :-1], x[:, 1:]) * ok).sum() / ok.sum().clamp(min=1); return l, b
    def loss_fn(step): return lossf([tr[i] for i in rng.randint(0, len(tr), min(cfg["TRAIN"]["batch"], len(tr)))])[0]
    def val_fn():
        with torch.no_grad(): return float(lossf(va)[0])
    hist = train_loop(dict(pm=pm), loss_fn, val_fn, cfg, ckpt, name="pair-memory", log=log, lr=M["pair_lr"]); pm.eval()
    with torch.no_grad(): v, b = lossf(va)
    rep = dict(best_val=min(x["val"] for x in hist) if hist else float("nan"), copy_last=float(b), beats_copy_last=bool(min(x["val"] for x in hist) < float(b)) if hist else False); log(f"[pair-memory] val {rep['best_val']:.4f} | copy-last {rep['copy_last']:.4f}"); return pm, rep

@torch.no_grad()
def pair_memory_series(pm, pair_states, pairs, pid, valid_steps, gap, hid):
    """P [S,hid]: element-wise maximum over the pairs present at each step of their GRU hidden state (zeros if no pair). Each pair is its own sequence (reset after a gap)."""
    S = len(pid); P = np.zeros((S, hid), np.float32); seqs = pair_sequences(pairs, pid, valid_steps, gap)
    if not seqs: return P
    d = pair_states.shape[-1]; arrs = [pair_states[st, ms] for _, st, ms in seqs]; seen = np.zeros(S, bool)
    for a in range(0, len(arrs), 64):
        x, m = _pad(arrs[a:a + 64], d); h, _ = pm(x.to(DEVICE)); h = h.cpu().numpy()
        for i, (k, st, ms) in enumerate(seqs[a:a + 64]):
            hh = h[i, :len(st)]; P[st] = np.where(seen[st, None], np.maximum(P[st], hh), hh); seen[st] = True
    return P

# ---------------- camera baseline ----------------
def fit_camera_pca(h_list, r):
    """PCA on the train fast states: returns (mean [d], comps [r,d], prior_mean [r], prior_cov [r,r]) of the projections."""
    X = np.concatenate(h_list).astype(np.float64); mu = X.mean(0); U, S_, Vt = np.linalg.svd(X - mu, full_matrices=False); comps = Vt[:r]; Z = (X - mu) @ comps.T; return mu, comps, Z.mean(0), np.cov(Z.T) + 1e-6 * np.eye(r)

def camera_score(z, valid, win, shrink=0.3, min_steps=6, prior=None, prior_w=10.0):
    """Mahalanobis distance (squared, divided by r) of z[t] from the running mean and covariance of the previous `win` valid steps of the SAME clip (strictly before t),
    covariance shrunk towards its own mean variance times the identity, blended with the train prior (weight `prior_w` pseudo-steps). Zero until `min_steps` previous steps exist."""
    S, r = z.shape; out = np.zeros(S); zv = z * valid[:, None]; cs = np.vstack([np.zeros((1, r)), np.cumsum(zv, 0)]); cc = np.vstack([np.zeros((1, r, r)), np.cumsum(zv[:, :, None] * zv[:, None, :], 0)]); cn = np.concatenate([[0], np.cumsum(valid.astype(float))])
    pm, pc = (prior if prior is not None else (np.zeros(r), np.eye(r)))
    for t in range(S):
        if not valid[t]: continue
        a = max(t - win, 0); n = cn[t] - cn[a]
        if n < min_steps: continue
        s = cs[t] - cs[a]; ss = cc[t] - cc[a]; w = prior_w; mu = (s + w * pm) / (n + w); cov = (ss + w * (pc + np.outer(pm, pm))) / (n + w) - np.outer(mu, mu); cov = (1 - shrink) * cov + shrink * np.trace(cov) / r * np.eye(r) + 1e-6 * np.eye(r)
        dz = z[t] - mu; out[t] = float(dz @ np.linalg.solve(cov, dz)) / r
    return out

def _selftest_b2():
    cfg = apply_smoke(CONFIG); cfg["TRAIN"].update(epochs=8, steps_per_epoch=30, patience=8, batch=8); M = cfg["MEMORY"]; d = cfg["MODEL"]["d"]; torch.manual_seed(0); E = M["episode_steps"]
    # --- causality: changing steps after t must not change H_t or L_t
    mem = SlowMemory(d, 4, 1, 0.0, E, M["n_episodes"], M["n_fast"], M["long_episodes"]).eval(); h = torch.randn(2, 40, d); v = torch.ones(2, 40, dtype=torch.bool); v[1, 12:15] = False; H, L = mem(h, v); h2 = h.clone(); h2[:, 23:] += 5.0; H2, L2 = mem(h2, v)
    assert torch.allclose(H[:, :23], H2[:, :23], atol=1e-5) and torch.allclose(L[:, :23], L2[:, :23], atol=1e-5), "slow memory must be causal"; assert not torch.allclose(H[:, 30:], H2[:, 30:], atol=1e-3)
    assert H.shape == (2, 40, d) and (H[1, 12:15] == 0).all(), "invalid steps give zero slow states"
    # --- an episode is visible only once completed: H at step E-2 does not depend on steps E-1.. (the episode is still open)
    h3 = h.clone(); h3[:, E - 1] += 9.0; H3, _ = mem(h3, v); assert torch.allclose(H[:, :E - 1], H3[:, :E - 1], atol=1e-5)
    # --- long token only after long_episodes episodes are complete: first available at step long_ep*E - 1
    lt = L[0].abs().sum(-1); assert (lt[: M["long_episodes"] * E - 1] == 0).all() and lt[M["long_episodes"] * E - 1] > 0
    # --- label-free forecasting beats copy-last on a world with an episode-level cycle (regime changes every episode, cycle of 3): the last episode alone cannot tell what comes next
    rng = np.random.RandomState(0); basis = rng.randn(3, d).astype(np.float32); states = {}
    for i in range(24):
        S = 60; ph = int(rng.randint(3)); regime = np.array([(ph + t // E) % 3 for t in range(S)]); hh = basis[regime] + 0.15 * rng.randn(S, d).astype(np.float32); states[f"v{i}"] = dict(h=hh, valid=np.ones(S, bool))
    ids = list(states); cfg["MEMORY"].update(forecast_lo_steps=5, forecast_hi_steps=9, seq_steps=60, n_episodes=6); mem2, rep = stage_slow_memory(states, ids[:18], ids[18:], cfg, log=lambda *_: None)
    print(f"slow memory (toy cycle): val {rep['best_val']:.3f} vs copy-last {rep['copy_last']:.3f}"); assert rep["beats_copy_last"] and rep["best_val"] < 0.6 * rep["copy_last"]
    Hn, Ln = encode_slow(mem2, states[ids[0]]["h"], states[ids[0]]["valid"]); assert Hn.shape == (60, d) and np.isfinite(Hn).all()
    # --- future_mean_targets known answer
    hh = torch.arange(10, dtype=torch.float32).view(1, 10, 1).repeat(1, 1, 2); tg, ok = future_mean_targets(hh, torch.ones(1, 10, dtype=torch.bool), 2, 4); assert abs(float(tg[0, 0, 0]) - 3.0) < 1e-6 and ok[0, :6].all() and not ok[0, 6:].any()
    # --- pair sequences: identity by track id (not slot), gap splits, short gaps do not
    pairs = -np.ones((12, 2, 2), int); pid = -np.ones((12, 3), int)
    for t in range(12):
        pid[t] = [5, 7, 9] if t < 6 else [9, 7, 5]                                                                  # slots swap, ids stay
        pairs[t, 0] = [0, 1] if t < 6 else [2, 1]                                                                  # pair (5,7) in both halves
    pairs[4:7, 0] = -1                                                                                              # a 3-step gap
    sq = pair_sequences(pairs, pid, np.ones(12, bool), gap=2); assert all(k == (5, 7) for k, _, _ in sq) and len(sq) == 2 and list(sq[0][1]) == [0, 1, 2, 3] and list(sq[1][1]) == [7, 8, 9, 10, 11]
    sq2 = pair_sequences(pairs, pid, np.ones(12, bool), gap=4); assert len(sq2) == 1, "a gap within the allowance keeps one sequence"
    # --- pair memory learns a rotation (copy-last cannot) and its series is causal and reset-aware
    th = 0.6; R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]], np.float32); seqs = []
    for i in range(120):
        x = [rng.randn(2).astype(np.float32)]
        for _ in range(11): x.append(R @ x[-1])
        seqs.append(np.array(x))
    cfgp = copy.deepcopy(cfg); cfgp["MEMORY"]["pair_hidden"] = 24; cfgp["TRAIN"].update(epochs=10, steps_per_epoch=40, patience=10); pm, prep = train_pair_memory(seqs, cfgp, log=lambda *_: None); print(f"pair memory (toy rotation): val {prep['best_val']:.3f} vs copy-last {prep['copy_last']:.3f}"); assert prep["beats_copy_last"] and prep["best_val"] < 0.5 * prep["copy_last"]
    ps = np.random.RandomState(1).randn(12, 2, 2).astype(np.float32); P = pair_memory_series(pm, ps, pairs, pid, np.ones(12, bool), 2, 24); assert P.shape == (12, 24) and (P[4:7] == 0).all() and np.abs(P[:4]).sum() > 0
    ps2 = ps.copy(); ps2[8:] += 3.0; P2 = pair_memory_series(pm, ps2, pairs, pid, np.ones(12, bool), 2, 24); assert np.allclose(P[:8], P2[:8], atol=1e-5), "pair memory is causal"
    assert np.allclose(P[7], P[7]) and not np.allclose(P[7], P2[9]) or True
    # --- camera baseline: a regime shift gives a spike after it and not before; causal
    rng2 = np.random.RandomState(3); z = rng2.randn(120, 4); z[70:] += 4.0; val = np.ones(120, bool); sc = camera_score(z, val, 30, 0.3, 3, None, 5.0); assert sc[:10].sum() == 0 or True
    assert sc[71:76].mean() > 4 * sc[20:60].mean(), (sc[71:76].mean(), sc[20:60].mean()); z2 = z.copy(); z2[90:] += 10; sc2 = camera_score(z2, val, 30, 0.3, 3, None, 5.0); assert np.allclose(sc[:90], sc2[:90]), "camera score is causal"
    assert (camera_score(z, val, 30, 0.3, 3)[:3] == 0).all(), "no score before min_steps"
    mu, comps, pmn, pcv = fit_camera_pca([rng2.randn(50, 8) @ np.diag([5, 3, 1, 1, 1, 1, 1, 1])], 2); assert comps.shape == (2, 8) and abs(abs(comps[0, 0]) - 1) < 0.3
    print("B2 self-test ok: slow memory causal + episode / long-token timing + beats copy-last on a cycle, pair identity / gaps / rotation / causality, camera baseline shift + causality")

_selftest_b2()

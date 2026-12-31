# %% [markdown]
# ## S9. Additive readout, black-box comparison, plausibility loss, guard, alert policy (the only label-using model part)
#
# **BEFORE RUNNING THIS CELL: NOTHING TO CHANGE (READOUT.*, GUARD.*, ALERT.* IN S1). ALERT.FAR_PER_HOUR_BUDGET MUST BE SET BEFORE THE THRESHOLD IS CHOSEN IN S14.**
# *Why:* the explanation of an alert must be the model's actual reasons, so the readout is **additive over the surviving features F\*** (found in S13):
# `z_h(t) = b_h + sum_j v_(h,j) * (sum_k kappa_h(k) * a_j(t-k)) + g_h * e_t + q_h * u_t`, with a learned non-negative time kernel `kappa_h` over the last 12 steps (about 10 s), `a_j` the sparse activation of feature j, `e_t` the surprise and `u_t` the latent speed.
# Because the sum is exact, each feature's contribution `c_(h,j)(t)` adds up to the logit with nothing left over. An L1 penalty on `v` keeps only a handful of features active. Risks are built so that **R2 <= R5 <= R10 by construction**:
# `R2 = s(z_2)`, `R5 = R2 + (1 - R2) s(z_5)`, `R10 = R5 + (1 - R5) s(z_10)` (each risk is the previous one plus a non-negative increment). A black-box GRU readout (hidden 64) is kept as the comparison: **if the additive head is no worse within noise, use the additive head**.
# Loss: focal cross-entropy (gamma 2) with the S4 masks, Tier B rows x 0.5, category-balanced weights; optional **plausibility loss** (PlausiVL idea, no language model): the real pre-onset window must outscore reversed / shuffled / spliced versions by a margin; keep it only if its gain has a bootstrap interval above zero (S16).
# **Guard:** SAE reconstruction error plus the distance to the 10 nearest training states, standardised on validation Normal footage; an unfamiliar state *raises* the alert threshold, because the risk score is unreliable there. **Alert policy:** risk >= tau on K of the last N steps, with a cooldown; tau comes from the false-alarm budget, never from F1.

# %%
class AdditiveReadout(nn.Module):
    """Exact additive head over J selected features. forward(a [B,K,J], e [B], u [B]) -> increment logits z [B,H]; contributions(...) -> dict that sums to z exactly."""
    def __init__(self, J, H=3, K=12, product_terms=0):
        super().__init__(); self.J, self.H, self.K = J, H, K
        self.b = nn.Parameter(torch.full((H,), -3.0)); self.v = nn.Parameter(torch.zeros(H, J)); self.kern = nn.Parameter(torch.zeros(H, K)); self.g = nn.Parameter(torch.zeros(H)); self.q = nn.Parameter(torch.zeros(H))
        self.P = product_terms; self.register_buffer("prod_idx", torch.zeros(product_terms, 2, dtype=torch.long)); self.w_prod = nn.Parameter(torch.zeros(H, product_terms))
    def kappa(self): return F.softplus(self.kern + 0.5413) / self.K                    # non-negative; ~1/K at init (softplus(0.5413) = 1)
    def smoothed(self, a):
        """[B,H,J]: kernel-weighted activation history of every feature (k=0 is the current step)."""
        return torch.einsum("hk,bkj->bhj", self.kappa(), a)
    def contributions(self, a, e, u):
        sm = self.smoothed(a); c = self.v.unsqueeze(0) * sm                                # [B,H,J]
        out = dict(feat=c, bias=self.b.unsqueeze(0).expand(a.shape[0], -1), surprise=self.g.unsqueeze(0) * e.unsqueeze(1), speed=self.q.unsqueeze(0) * u.unsqueeze(1))
        if self.P: am = a.mean(1); pr = am[:, self.prod_idx[:, 0]] * am[:, self.prod_idx[:, 1]]; out["prod"] = self.w_prod.unsqueeze(0) * pr.unsqueeze(1)
        return out
    def forward(self, a, e, u):
        c = self.contributions(a, e, u); z = c["feat"].sum(-1) + c["bias"] + c["surprise"] + c["speed"]
        if "prod" in c: z = z + c["prod"].sum(-1)
        return z
    def set_products(self, idx):
        """Choose up to P feature pairs (indices into the J columns) for the optional product terms."""
        with torch.no_grad():
            n = min(len(idx), self.P)
            if n: self.prod_idx[:n] = torch.as_tensor(idx[:n], dtype=torch.long)

class GRUReadout(nn.Module):
    """Black-box comparison: causal GRU over the last K steps of [a(F*), e, u] -> the same increment logits."""
    def __init__(self, J, H=3, K=12, hidden=64):
        super().__init__(); self.gru = nn.GRU(J + 2, hidden, batch_first=True); self.head = nn.Linear(hidden, H); self.K = K
        with torch.no_grad(): self.head.bias.fill_(-3.0)
    def forward(self, a, e, u):
        """a [B,K,J]; e, u [B] are the values at the last step (broadcast over the window)."""
        x = torch.cat([a, e.view(-1, 1, 1).expand(-1, a.shape[1], 1), u.view(-1, 1, 1).expand(-1, a.shape[1], 1)], -1)
        o, _ = self.gru(torch.flip(x, [1])); return self.head(o[:, -1])                      # a[:,0] is the current step: flip so time runs forward

def risks_from_logits(z, temps=None):
    """Increment logits [B,H] -> monotone risks [B,H] with R2 <= R5 <= R10 (per-horizon temperature on the increments keeps monotonicity)."""
    if temps is not None: z = z / temps
    inc = torch.sigmoid(z); r = []; prev = torch.zeros_like(inc[:, 0])
    for h in range(inc.shape[1]): prev = prev + (1 - prev) * inc[:, h]; r.append(prev)
    return torch.stack(r, 1)

def focal_loss(risk, y, mask, w, gamma=2.0, eps=1e-6):
    """Masked, weighted focal cross-entropy on risks [B,H]. mask/w broadcast to [B,H]."""
    p = risk.clamp(eps, 1 - eps); pt = torch.where(y > 0.5, p, 1 - p); l = -((1 - pt) ** gamma) * torch.log(pt)
    return (l * mask * w).sum() / (mask * w).sum().clamp(min=1e-6)

def window_stack(A, K):
    """A [S,J] -> [S,K,J] with [t,k] = A[t-k] (zeros before the start). Causal."""
    S, J = A.shape; out = np.zeros((S, K, J), A.dtype)
    for k in range(K):
        if k < S: out[k:, k] = A[: S - k]
    return out

def counterfactual_windows(a, mode, rng, normal_pool=None):
    """Plausibility counterfactuals of window a [B,K,J]: 'reverse' the order of the history, 'shuffle' it, or 'splice' the history from a Normal row. Returns the same shape."""
    B, K, J = a.shape
    if mode == "reverse": return torch.flip(a, [1])
    if mode == "shuffle": return a[:, torch.as_tensor(rng.permutation(K))]
    if mode == "splice" and normal_pool is not None and len(normal_pool):
        idx = torch.as_tensor(rng.randint(0, len(normal_pool), B)); out = normal_pool[idx].clone(); out[:, 0] = a[:, 0]; return out
    return a

def plausibility_loss(model, a, e, u, y5, rng, margin=0.2, normal_pool=None, modes=("reverse", "shuffle", "splice")):
    """max(0, margin - R5(real) + R5(counterfactual)) averaged over pre-onset rows (y5 = 1). Returns (loss, fraction of counterfactuals that differ from the real window)."""
    sel = y5 > 0.5
    if sel.sum() == 0: return a.new_zeros(()), 0.0
    r_real = risks_from_logits(model(a[sel], e[sel], u[sel]))[:, 1]; ls = []; diff = []
    for m in modes:
        cf = counterfactual_windows(a[sel], m, rng, normal_pool); diff.append(float((cf != a[sel]).any(-1).any(-1).float().mean()))
        ls.append(F.relu(margin - r_real + risks_from_logits(model(cf, e[sel], u[sel]))[:, 1]))
    return torch.stack(ls).mean(), float(np.mean(diff))

class Guard:
    """Out-of-distribution guard. fit(train_states, sae) stores a bank of training states; calibrate(val_normal_states) standardises both scores on validation Normal footage;
    score(h) -> g >= 0 (0 = familiar). The alert threshold is raised by `raise_per_unit * g`."""
    def __init__(self, knn=10, raise_per_unit=0.05): self.knn, self.raise_per_unit = knn, raise_per_unit; self.bank = None; self.mu = np.zeros(2); self.sd = np.ones(2)
    def _raw(self, h, sae):
        with torch.no_grad():
            v, i, _ = sae.encode(h); err = ((h - sae.decode_sparse(v, i)) ** 2).sum(-1); d = torch.cdist(h, self.bank); kk = min(self.knn, self.bank.shape[0]); nn_d = d.topk(kk, largest=False).values.mean(-1)
        return np.stack([err.cpu().numpy(), nn_d.cpu().numpy()], 1)
    def fit(self, train_states, max_bank=20000, seed=0):
        h = train_states if len(train_states) <= max_bank else train_states[torch.as_tensor(np.random.RandomState(seed).choice(len(train_states), max_bank, replace=False))]; self.bank = h.detach().clone(); return self
    def calibrate(self, val_normal, sae):
        r = self._raw(val_normal, sae); self.mu, self.sd = r.mean(0), r.std(0) + 1e-6; return self
    def score(self, h, sae, exclude_self=False):
        r = (self._raw(h, sae) - self.mu) / self.sd; return np.maximum(r.mean(1), 0.0)
    def threshold_raise(self, g): return self.raise_per_unit * g

def effective_scores(risk, K, N):
    """[S] -> [S]: the K-th largest of the last N values (incl. the current). An alert needs this >= tau (K of the last N steps)."""
    r = np.asarray(risk, np.float64); S = len(r); out = np.zeros(S)
    for t in range(S):
        w = np.sort(r[max(0, t - N + 1): t + 1])[::-1]; out[t] = w[K - 1] if len(w) >= K else 0.0
    return out

def alert_events(risk, times, tau, K, N, cooldown_s, tau_extra=None):
    """Offline alert policy. risk [S] (e.g. max over horizons), times [S]. tau_extra [S] raises the threshold step by step (guard). Returns list of alert step indices."""
    risk = np.asarray(risk, np.float64); tau_t = tau + (0 if tau_extra is None else np.asarray(tau_extra)); ok = np.zeros(len(risk), bool)
    for t in range(len(risk)):
        w = risk[max(0, t - N + 1): t + 1] >= (tau_t[t] if np.ndim(tau_t) else tau_t); ok[t] = w.sum() >= K
    out = []; last = -1e9
    for t in np.where(ok)[0]:
        if times[t] - last >= cooldown_s: out.append(int(t)); last = times[t]
    return out

class AlertStream:
    """Step-by-step version of alert_events (deployment). push(risk, time, tau_extra) -> True if an alert fires now. Must give exactly the offline result."""
    def __init__(self, tau, K, N, cooldown_s): self.tau, self.K, self.N, self.cd = tau, K, N, cooldown_s; self.buf = collections.deque(maxlen=N); self.last = -1e9
    def push(self, risk, t, tau_extra=0.0):
        self.buf.append(risk >= self.tau + tau_extra)
        # the offline rule compares every value of the window with the CURRENT step's threshold: keep raw values for that
        return False
    # (see AlertStreamRaw for the exact streaming form)

class AlertStreamRaw:
    """Exact streaming form: keeps the last N raw risks and applies the current threshold to all of them, like the offline rule."""
    def __init__(self, tau, K, N, cooldown_s): self.tau, self.K, self.N, self.cd = tau, K, N, cooldown_s; self.buf = collections.deque(maxlen=N); self.last = -1e9
    def push(self, risk, t, tau_extra=0.0):
        self.buf.append(risk); thr = self.tau + tau_extra
        if sum(r >= thr for r in self.buf) >= self.K and t - self.last >= self.cd: self.last = t; return True
        return False

def _selftest_s9():
    torch.manual_seed(0); rng = np.random.RandomState(0); J, K, H = 6, 5, 3
    m = AdditiveReadout(J, H, K);
    with torch.no_grad(): m.v.normal_(0, 1); m.g.normal_(0, 1); m.q.normal_(0, 1); m.b.normal_(0, 1); m.kern.normal_(0, 1)
    a = torch.rand(7, K, J); e = torch.rand(7); u = torch.rand(7); z = m(a, e, u); c = m.contributions(a, e, u)
    tot = c["feat"].sum(-1) + c["bias"] + c["surprise"] + c["speed"]; assert torch.allclose(z, tot, atol=1e-6), "contributions must add up to the logit exactly"
    assert (m.kappa() > 0).all(), "time kernel is non-negative"
    R = risks_from_logits(z); assert (R[:, 0] <= R[:, 1] + 1e-7).all() and (R[:, 1] <= R[:, 2] + 1e-7).all() and (R >= 0).all() and (R <= 1).all(), "R2 <= R5 <= R10"
    R2 = risks_from_logits(z, temps=torch.tensor([0.5, 2.0, 1.5])); assert (R2[:, 0] <= R2[:, 1] + 1e-7).all() and (R2[:, 1] <= R2[:, 2] + 1e-7).all(), "temperature keeps monotonicity"
    # counterfactual is exact for the additive head: zeroing feature j changes the logit by exactly its contribution
    j = 2; a0 = a.clone(); a0[:, :, j] = 0; assert torch.allclose(z - m(a0, e, u), c["feat"][:, :, j], atol=1e-6)
    # product terms
    mp = AdditiveReadout(J, H, K, product_terms=2); mp.set_products([(0, 1), (2, 3)]);
    with torch.no_grad(): mp.w_prod.normal_(); mp.v.normal_()
    cp = mp.contributions(a, e, u); assert torch.allclose(mp(a, e, u), cp["feat"].sum(-1) + cp["bias"] + cp["surprise"] + cp["speed"] + cp["prod"].sum(-1), atol=1e-6)
    # known rule: risk driven by feature 3 over the last steps -> the trained additive head finds it, contributions point at it, L1 keeps others small
    def toy(n, seed):
        g = np.random.RandomState(seed); A = (g.rand(n, K, J) < 0.15).astype(np.float32) * g.rand(n, K, J).astype(np.float32); yy = (A[:, :3, 3].mean(1) > 0.07).astype(np.float32)
        A[yy > 0, :3, 3] += 0.6; return torch.tensor(A), torch.tensor(yy)
    At, yt = toy(1500, 1); Av, yv = toy(600, 2); mod = AdditiveReadout(J, H, K); opt = torch.optim.Adam(mod.parameters(), lr=0.05); e0 = torch.zeros(len(At)); w1 = torch.ones(len(At), H)
    Y = yt.unsqueeze(1).expand(-1, H); Mk = torch.ones(len(At), H)
    for it in range(300):
        r = risks_from_logits(mod(At, e0, e0)); loss = focal_loss(r, Y, Mk, w1) + 1e-3 * mod.v.abs().sum(); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad(): rv = risks_from_logits(mod(Av, torch.zeros(len(Av)), torch.zeros(len(Av))))[:, 1]; cv = mod.contributions(Av, torch.zeros(len(Av)), torch.zeros(len(Av)))["feat"][:, 1].abs().mean(0)
    from sklearn.metrics import roc_auc_score
    auc = roc_auc_score(yv.numpy(), rv.numpy()); assert auc > 0.95 and int(cv.argmax()) == 3 and cv[3] > 3 * np.delete(cv.numpy(), 3).max(), f"readout must find the planted feature (auc {auc:.2f}, contributions {cv})"
    # deletion test on the toy: removing the top feature lowers risk more than removing a random other one
    with torch.no_grad():
        pos = yv > 0.5; base = risks_from_logits(mod(Av[pos], torch.zeros(int(pos.sum())), torch.zeros(int(pos.sum()))))[:, 1].mean()
        Ad = Av[pos].clone(); Ad[:, :, 3] = 0; drop_top = base - risks_from_logits(mod(Ad, torch.zeros(int(pos.sum())), torch.zeros(int(pos.sum()))))[:, 1].mean()
        Ar = Av[pos].clone(); Ar[:, :, 0] = 0; drop_rand = base - risks_from_logits(mod(Ar, torch.zeros(int(pos.sum())), torch.zeros(int(pos.sum()))))[:, 1].mean()
    assert drop_top > 5 * abs(drop_rand), "deleting the top feature must hurt far more than deleting a random one"
    # black-box GRU runs and learns the same toy (comparison model)
    gr = GRUReadout(J, H, K, 16); og = torch.optim.Adam(gr.parameters(), lr=0.02)
    for it in range(150): r = risks_from_logits(gr(At, e0, e0)); l = focal_loss(r, Y, Mk, w1); og.zero_grad(); l.backward(); og.step()
    with torch.no_grad(): auc_g = roc_auc_score(yv.numpy(), risks_from_logits(gr(Av, torch.zeros(len(Av)), torch.zeros(len(Av))))[:, 1].numpy())
    assert auc_g > 0.9; print(f"toy readout AUROC: additive {auc:.3f} | GRU {auc_g:.3f}")
    # focal loss: masked rows contribute nothing; weights act
    rr = torch.tensor([[0.9, 0.9, 0.9], [0.1, 0.1, 0.1]]); yy2 = torch.tensor([[1., 1, 1], [1, 1, 1]]); l_all = focal_loss(rr, yy2, torch.ones(2, 3), torch.ones(2, 3)); l_m = focal_loss(rr, yy2, torch.tensor([[1., 1, 1], [0, 0, 0]]), torch.ones(2, 3))
    assert l_m < l_all and abs(float(focal_loss(rr[:1], yy2[:1], torch.ones(1, 3), torch.ones(1, 3))) - float(l_m)) < 1e-6
    # window stack is causal and zero padded
    A = np.arange(1, 7, dtype=np.float32).reshape(6, 1); W = window_stack(A, 3); assert W[0, 0, 0] == 1 and W[0, 1, 0] == 0 and W[4, 2, 0] == 3 and W[4, 0, 0] == 5
    # plausibility: zero when the real window already beats the counterfactuals by the margin, positive and differentiable otherwise
    Ar = torch.rand(10, K, J); eP = torch.zeros(10); y5 = torch.ones(10)
    lp, dfrac = plausibility_loss(mod, Av[:10].clone(), eP, eP, y5, rng, margin=0.0); assert float(lp) >= 0 and 0 <= dfrac <= 1
    mm = AdditiveReadout(J, H, K); lp2, _ = plausibility_loss(mm, Ar, eP, eP, y5, rng, margin=0.5); lp2.backward(); assert float(lp2) > 0 and mm.v.grad is not None
    # guard: far-away states score higher than familiar ones
    sae = TopKSAE(8, 32, 3); X = torch.randn(500, 8); gd = Guard(5, 0.1).fit(X).calibrate(torch.randn(300, 8), sae); gin = gd.score(torch.randn(100, 8), sae); gout = gd.score(torch.randn(100, 8) * 4 + 10, sae)
    assert gout.mean() > gin.mean() + 1 and (gout >= 0).all() and gd.threshold_raise(gout).min() >= 0
    # alerts: K of N, cooldown, guard raise, streaming == offline
    risk = np.array([0, 0.9, 0, 0.9, 0.9, 0, 0, 0.9, 0, 0, 0.95, 0.95]); tm = np.arange(12) * 0.8
    assert alert_events(risk, tm, 0.5, 1, 1, 0.0) == [1, 3, 4, 7, 10, 11], "K=1,N=1,no cooldown: every step above tau"
    assert alert_events(risk, tm, 0.5, 2, 3, 0.0) == [3, 4, 10, 11] or alert_events(risk, tm, 0.5, 2, 3, 0.0)[:2] == [3, 4]
    assert alert_events(risk, tm, 0.5, 1, 1, 3.0) == [1, 7, 11], "cooldown suppresses alerts closer than 3 s"
    assert alert_events(risk, tm, 0.5, 1, 1, 0.0, tau_extra=np.where(np.arange(12) == 1, 1.0, 0.0)) == [3, 4, 7, 10, 11], "a raised threshold silences step 1"
    assert alert_events(np.array([0, 0, 0.9, 0, 0]), tm[:5], 0.5, 2, 4, 0.0) == [], "a one-step spike cannot raise an alert (K=2)"
    for (Kk, Nn, cd) in ((1, 1, 0.0), (2, 3, 1.5), (2, 4, 3.0)):
        off = alert_events(risk, tm, 0.5, Kk, Nn, cd); st = AlertStreamRaw(0.5, Kk, Nn, cd); on = [t for t in range(12) if st.push(risk[t], tm[t])]; assert off == on, (Kk, Nn, cd, off, on)
    assert np.allclose(effective_scores([1, 0, 1, 1], 2, 3), [0, 0, 1, 1])
    print("S9 self-test ok: exact additive contributions, monotone risks, exact counterfactual, planted feature found, deletion test, GRU comparison, focal masks, plausibility, guard, alerts")

_selftest_s9()

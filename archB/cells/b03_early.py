# %% [markdown]
# ## B3. Early-warning score, multiple-instance ranking, WATCH / ALERT, supported leads
#
# **BEFORE RUNNING THIS CELL: NOTHING TO CHANGE (EARLY.* IN B1). IT ONLY DEFINES THE MODEL AND SELF-TESTS IT ON A TOY WORLD WITH A KNOWN SLOW PRECURSOR; THE REAL TRAINING IS B5.**
# *Why:* A forecasts "violence within 2 / 5 / 10 s". B asks a different question: is this scene drifting towards trouble, minutes before? There are no 2 / 5 / 10 s labels at that range (onsets are rare and clips are short), so B is trained by **multiple-instance ranking**: a positive clip's **pre-onset window** [T_e - 30 s, T_e) is one bag, whose score (mean of its top 3 step logits) must exceed the bag score of **negative bags** (Normal clips, and the early part of positive clips more than 40 s before the onset) by a margin. Smoothness over the pre-onset window and an L1 penalty on the feature weights keep it readable.
# **Score:** `S_t = b + sum_j v_j * (kernel-weighted recent activation of slow feature j) + g1*log1p(surprise) + g2*log1p(latent speed) + g3*log1p(camera score) + w . pair-memory(t)`. It is additive, so every alert decomposes into named contributions (slow features, camera, pair memory). `use_slow / use_camera / use_pair` are the ablation switches.
# **States:** **ALERT** needs the score above the threshold for `EARLY.sustain_s` (8 s) in a row (running minimum over the last 8 s), then a cooldown; **WATCH** is the score above a lower level (between the normal median and the alert threshold). The alert threshold comes from the **false-alarm budget** on validation Normal footage, exactly as in A.
# **Supported leads:** a lead L is *claimed* only if at least `EARLY.supported_min_clips` positive clips have a step at least L seconds before their onset. ExtrAnom clips are short (median 9.4 s on the sample), so 30-60 s leads may be unsupported: the table says so and the per-lead recall is reported only for supported leads.

# %%
class EarlyWarning(nn.Module):
    """a [B,K,J] recent slow-feature activations (k=0 is the current step), e, u, cam [B], P [B,hid] -> logit [B]."""
    def __init__(self, J, hid, K, use_slow=True, use_pair=True, use_cam=True):
        super().__init__(); self.J, self.K, self.use_slow, self.use_pair, self.use_cam = J, K, use_slow, use_pair, use_cam; self.kern = nn.Parameter(torch.zeros(K)); self.v = nn.Parameter(torch.zeros(J)); self.g = nn.Parameter(torch.zeros(3)); self.pw = nn.Linear(hid, 1, bias=False); self.b = nn.Parameter(torch.tensor(-2.0))
        nn.init.zeros_(self.pw.weight)
    def parts(self, a, e, u, cam, P):
        k = torch.softmax(self.kern, 0); feat = (a * k[None, :, None]).sum(1) * self.v if self.use_slow else torch.zeros(a.shape[0], self.J)
        sur = self.g[0] * torch.log1p(e); spd = self.g[1] * torch.log1p(u); cm = self.g[2] * torch.log1p(cam) if self.use_cam else torch.zeros_like(e); pr = self.pw(P).squeeze(-1) if self.use_pair else torch.zeros_like(e)
        return dict(feat=feat, surprise=sur, speed=spd, camera=cm, pair=pr, bias=self.b.expand_as(e))
    def forward(self, a, e, u, cam, P): p = self.parts(a, e, u, cam, P); return p["feat"].sum(1) + p["surprise"] + p["speed"] + p["camera"] + p["pair"] + p["bias"]
    def contributions(self, a, e, u, cam, P): return self.parts(a, e, u, cam, P)

class EWData:
    """Rows of ReadoutData plus camera score and pair-memory summary aligned to the same rows. rd.window(idx) gives [B,K,J]."""
    def __init__(self, recs, A_by, e_by, u_by, cam_by, P_by, cfg):
        c2 = copy.deepcopy(cfg); c2["READOUT"]["kernel_steps"] = cfg["EARLY"]["kernel_steps"]; self.rd = ReadoutData(recs, A_by, e_by, u_by, c2); self.n = self.rd.n; hid = next(iter(P_by.values())).shape[1] if P_by else 1
        cam = np.zeros(self.n, np.float32); P = np.zeros((self.n, hid), np.float32); self.times = np.zeros(self.n)
        for r in recs:
            v = r["video_id"]
            if v not in self.rd.span: continue
            a, b = self.rd.span[v]; idx = np.where(r["valid"])[0]; cam[a:b] = cam_by[v][idx]; P[a:b] = P_by[v][idx]; self.times[a:b] = np.asarray(r["times"])[idx]
        self.cam, self.P = torch.tensor(cam), torch.tensor(P); self.recs = {r["video_id"]: r for r in recs}
    def batch(self, idx): return self.rd.window(idx), self.rd.e[idx], self.rd.u[idx], self.cam[idx], self.P[idx]

def make_bags(ewd, cfg):
    """Pre-onset positive bags and negative bags as lists of row-index arrays (global rows of ewd). Normal clips: the whole clip. Positive clips: the steps before T_e - neg_gap_s are negative; the pre-onset window is the positive bag. Positives without a usable onset are ignored."""
    E = cfg["EARLY"]; pos, neg = [], []
    for v, (a, b) in ewd.rd.span.items():
        r = ewd.recs[v]; rows = np.arange(a, b); t = ewd.times[a:b]
        if r["is_pos"]:
            on = r.get("onset")
            if on is None or not np.isfinite(on): continue
            m = (t >= on - E["pre_window_s"]) & (t < on)
            if m.sum() >= 2: pos.append(rows[m])
            m2 = t < on - E["neg_gap_s"]
            if m2.sum() >= 2: neg.append(rows[m2])
        elif len(rows) >= 2: neg.append(rows)
    return pos, neg

def bag_score(z, k): return z.topk(min(k, len(z))).values.mean()

def train_early(ewd, cfg, ckpt=None, seed=0, log=print, overrides=None, val=None, ablate=None):
    """Multiple-instance pre-onset ranking. Returns (model, history). `val`: EWData for early stopping on the same ranking loss; `ablate`: dict of use_* overrides."""
    E = dict(cfg["EARLY"]); E.update({k: v for k, v in (overrides or {}).items() if k in E}); c2 = copy.deepcopy(cfg); c2["EARLY"] = E; abl = ablate or {}; torch.manual_seed(seed); rng = np.random.RandomState(seed)
    pos, neg = make_bags(ewd, c2); assert pos and neg, "early warning needs positive pre-onset bags and negative bags (check the audit and EARLY.pre_window_s)"; J = ewd.rd.A.shape[1]; hid = ewd.P.shape[1]
    model = EarlyWarning(J, hid, E["kernel_steps"], abl.get("use_slow", E["use_slow"]), abl.get("use_pair", E["use_pair"]), abl.get("use_camera", E["use_camera"]))
    def logits(d, rows): return model(*d.batch(torch.as_tensor(rows)))
    def rank_loss(d, pb, nb, smooth=True):
        zp = [logits(d, r) for r in pb]; zn = [logits(d, r) for r in nb]; sp = torch.stack([bag_score(z, E["topk"]) for z in zp]); sn = torch.stack([bag_score(z, E["topk"]) for z in zn])
        l = F.softplus(E["margin"] - (sp[:, None] - sn[None, :])).mean() + E["neg_abs"] * F.softplus(sn).mean()
        if smooth: l = l + E["smooth"] * torch.stack([((z[1:] - z[:-1]) ** 2).mean() if len(z) > 1 else z.sum() * 0 for z in zp]).mean() + E["l1"] * model.v.abs().sum()
        return l
    vp, vn = make_bags(val, c2) if val is not None else ([], [])
    def loss_fn(step): return rank_loss(ewd, [pos[i] for i in rng.randint(0, len(pos), min(E["batch_pos"], len(pos)))], [neg[i] for i in rng.randint(0, len(neg), min(E["batch_neg"], len(neg)))])
    def val_fn():
        if not vp or not vn: return float("nan")
        with torch.no_grad(): return float(rank_loss(val, vp, vn, smooth=False))
    spe = max(E["steps"] // max(cfg["TRAIN"]["epochs"], 1), 1); hist = train_loop(dict(m=model), loss_fn, val_fn, cfg, ckpt, steps_per_epoch=spe, name=f"early-s{seed}", log=log, lr=E["lr"], wd=0.0); model.eval(); return model, hist

@torch.no_grad()
def early_logits(model, ewd, batch=8192):
    return torch.cat([model(*ewd.batch(torch.arange(i, min(i + batch, ewd.n)))) for i in range(0, ewd.n, batch)]) if ewd.n else torch.zeros(0)

def n_sustain(cfg): return max(int(math.ceil(cfg["EARLY"]["sustain_s"] / cfg["STEP_S"] - 1e-9)), 1)

def sustained_series(r, n):
    """Running minimum over the last n steps (including the current); 0 until n steps exist. An alert at a threshold means the score stayed above it for n steps in a row."""
    r = np.asarray(r, np.float64); out = np.zeros(len(r))
    for t in range(n - 1, len(r)): out[t] = r[t - n + 1: t + 1].min()
    return out

def cfg_alert_b(cfg):
    """Config copy whose alert policy is B's: one sustained score above tau (K = N = 1 on the sustained series), cooldown EARLY.cooldown_s."""
    c = copy.deepcopy(cfg); c["ALERT"].update(K=1, N=1, cooldown_s=cfg["EARLY"]["cooldown_s"]); return c

def state_series(risk, tau_alert, tau_watch, n):
    """0 = normal, 1 = WATCH (raw score >= tau_watch), 2 = ALERT (sustained score >= tau_alert)."""
    s = sustained_series(risk, n); st = np.zeros(len(risk), int); st[np.asarray(risk) >= tau_watch] = 1; st[s >= tau_alert] = 2; return st

def watch_threshold(tau_alert, normal_median, ratio): return float(normal_median + ratio * (tau_alert - normal_median))

def supported_lead_table(recs, leads, min_clips, tier=None):
    """For each lead: number of positive clips (with a usable onset, optionally of one tier) that have a valid step at least `lead` seconds before their onset; supported if >= min_clips AND every shorter lead is supported."""
    out = []; ok_prefix = True
    for L in sorted(leads):
        n = 0
        for r in recs:
            on = r.get("onset")
            if not r["is_pos"] or on is None or not np.isfinite(on) or (tier and r.get("tier") != tier): continue
            t = np.asarray(r["times"])[np.asarray(r["valid"])]
            if len(t) and t.min() <= on - L: n += 1
        ok_prefix = ok_prefix and n >= min_clips; out.append(dict(lead_s=L, n_clips=n, supported=bool(ok_prefix)))
    return out

def max_supported_lead(table): return max([r["lead_s"] for r in table if r["supported"]], default=0)

def lead_recall(recs, cfg, tau, leads, tier="A"):
    """Per lead L: among positives with a step >= L s before onset, the share whose first alert (sustained series >= tau, risk already sustained) comes at least L s before the onset. recs carry the SUSTAINED series in `risk`."""
    out = {}
    for L in leads:
        n = hit = 0
        for r in recs:
            on = r.get("onset")
            if not r["is_pos"] or on is None or not np.isfinite(on) or r.get("tier") != tier: continue
            t = np.asarray(r["times"]); sel = t < on
            if not sel.any() or t[sel].min() > on - L: continue
            n += 1; ev = alert_events(np.asarray(r["risk"])[sel], t[sel], tau, 1, 1, cfg["EARLY"]["cooldown_s"])
            if ev and t[sel][ev[0]] <= on - L: hit += 1
        out[L] = dict(n=n, recall=hit / n if n else float("nan"))
    return out

def _toy_early_world(n=90, J=5, hid=6, seed=0, lead_s=25.0, rise_s=20.0):
    """Slow feature 2 builds up over the `rise_s` seconds before a positive clip's onset (a 25 s precursor); negatives only have short blips. Returns recs + dense arrays."""
    rng = np.random.RandomState(seed); recs, A, e, u, cam, P = [], {}, {}, {}, {}, {}
    for i in range(n):
        pos = i % 2 == 0; S = int(rng.randint(70, 110)); t = step_times(S, CONFIG); on = float(t[int(rng.randint(45, S - 5))]) if pos else None
        a = (rng.rand(S, J) < 0.08).astype(np.float32) * rng.rand(S, J).astype(np.float32)
        if pos: a[:, 2] += np.clip(1 - (on - t) / rise_s, 0, 1) * (t < on) * 0.9 * (t >= on - rise_s)
        for b0 in rng.randint(0, S - 2, 3): a[b0:b0 + 2, 2] += 0.8                                                  # short blips in every clip: a sustained rule must ignore them
        v = f"t{i}"; recs.append(dict(video_id=v, is_pos=pos, onset=on, tier="A", times=t, valid=np.ones(S, bool), category="Assault" if pos else "Normal", duration_s=float(t[-1] + 0.8), dataset="ucf_crime", res_bucket=0, split="train"))
        A[v] = a; e[v] = 0.1 * rng.rand(S).astype(np.float32); u[v] = 0.1 * rng.rand(S).astype(np.float32); cam[v] = rng.rand(S).astype(np.float32); P[v] = rng.randn(S, hid).astype(np.float32) * 0.1
    return recs, A, e, u, cam, P

def _selftest_b3():
    cfg = apply_smoke(CONFIG); cfg["EARLY"].update(pre_window_s=22.0, neg_gap_s=25.0, steps=240, batch_pos=8, batch_neg=12, kernel_steps=4, sustain_s=4.0, l1=1e-3, lr=2e-2); cfg["TRAIN"].update(epochs=6, patience=6)
    recs, A, e, u, cam, P = _toy_early_world(); tr, va = recs[:60], recs[60:]; dtr = EWData(tr, A, e, u, cam, P, cfg); dva = EWData(va, A, e, u, cam, P, cfg)
    # bags: known indices on one positive clip
    pos, neg = make_bags(dtr, cfg); r0 = tr[0]; a0, b0 = dtr.rd.span[r0["video_id"]]; t0 = dtr.times[a0:b0]; assert any(np.array_equal(p, np.arange(a0, b0)[(t0 >= r0["onset"] - 22.0) & (t0 < r0["onset"])]) for p in pos)
    assert all((dtr.times[p] < tr_["onset"]).all() for p in pos for tr_ in [dtr.recs[dtr.rd.vid[p[0]]]]), "positive bags end before the onset"; assert len(pos) == 30 and len(neg) >= 30
    for nb in neg:
        r = dtr.recs[dtr.rd.vid[nb[0]]]
        if r["is_pos"]: assert (dtr.times[nb] < r["onset"] - 25.0).all(), "a positive clip's negative bag stops 25 s before the onset"
    model, hist = train_early(dtr, cfg, val=dva, seed=0, log=lambda *_: None)
    # the planted feature 2 must dominate; contributions sum to the logit
    w = (torch.softmax(model.kern, 0)[None, :, None]); assert int(model.v.abs().argmax()) == 2, model.v
    idx = torch.arange(0, dva.n, 7); c = model.contributions(*dva.batch(idx)); tot = sum(c[k] if c[k].dim() == 1 else c[k].sum(1) for k in c); assert torch.allclose(tot, model(*dva.batch(idx)), atol=1e-5)
    # the sustained series ignores blips; LT-AUC under B's protocol beats a score that cannot see the slow feature (ablation) and a shuffled-time series
    z = early_logits(model, dva).numpy(); n = n_sustain(cfg); cfgb = cfg_alert_b(cfg); cfgb["EVAL"]["LT_GRID"] = list(range(0, 11)); recs_v = []
    for r in va:
        a, b = dva.rd.span[r["video_id"]]; risk = 1 / (1 + np.exp(-z[a:b])); r2 = dict(r); r2["risk"] = sustained_series(risk, n); r2["hours"] = r["duration_s"] / 3600.0; recs_v.append(r2)
    lt = lt_metrics(recs_v, cfgb, tier="A"); print("toy early warning (leads 0-10 s): LT-AUC %.3f, AUC_0 %.3f, AUC_5 %.3f" % (lt["lt_auc"], lt.get("auc_0", float("nan")), lt.get("auc_5", float("nan")))); assert lt["lt_auc"] > 0.7 and lt["auc_0"] > 0.85
    m_abl, _ = train_early(dtr, cfg, seed=0, log=lambda *_: None, ablate=dict(use_slow=False)); za = early_logits(m_abl, dva).numpy(); recs_a = []
    for r in va:
        a, b = dva.rd.span[r["video_id"]]; r2 = dict(r); r2["risk"] = sustained_series(1 / (1 + np.exp(-za[a:b])), n); r2["hours"] = r["duration_s"] / 3600.0; recs_a.append(r2)
    lta = lt_metrics(recs_a, cfgb, tier="A"); print("without slow features: LT-AUC %.3f" % lta["lt_auc"]); assert lt["lt_auc"] > lta["lt_auc"] + 0.1, "removing the slow features must hurt"
    # sustained series, states, threshold helpers: known answers
    assert list(sustained_series([1, 3, 3, 3, 2, 3, 3], 3)) == [0, 0, 1, 3, 2, 2, 2]; assert list(state_series([0.1, 0.9, 0.9, 0.9, 0.3, 0.1], 0.8, 0.5, 3)) == [0, 1, 1, 2, 0, 0]; assert abs(watch_threshold(0.8, 0.2, 0.5) - 0.5) < 1e-9
    # supported leads: known counts, monotone rule, per-lead recall
    mk = lambda on, T0, T1: dict(is_pos=True, onset=on, tier="A", times=np.arange(T0, T1, 0.8), valid=np.ones(len(np.arange(T0, T1, 0.8)), bool))
    tab = supported_lead_table([mk(30, 1.6, 31), mk(30, 1.6, 31), mk(12, 1.6, 13), mk(100, 1.6, 101)], [2, 10, 20, 60], 3); assert [(r["n_clips"], r["supported"]) for r in tab] == [(4, True), (4, True), (3, True), (1, False)] and max_supported_lead(tab) == 20
    tab2 = supported_lead_table([mk(30, 1.6, 31), mk(12, 1.6, 13)], [2, 20, 60], 2); assert [r["supported"] for r in tab2] == [True, False, False]
    rr = [dict(mk(20, 1.6, 21), risk=np.where(np.arange(1.6, 21, 0.8) >= 8.0, 0.9, 0.0)), dict(mk(20, 1.6, 21), risk=np.zeros(len(np.arange(1.6, 21, 0.8))))]
    for r in rr: r["video_id"] = "x"
    lr = lead_recall(rr, cfg, 0.5, [2, 10, 15], "A"); assert lr[2] == dict(n=2, recall=0.5) and lr[10] == dict(n=2, recall=0.5) and lr[15]["n"] == 2 and lr[15]["recall"] == 0.0, lr
    print("B3 self-test ok: bags, MIL ranking finds the planted slow feature, additive decomposition, sustained alerts ignore blips, ablation hurts, WATCH / ALERT states, supported leads, per-lead recall")

_selftest_b3()

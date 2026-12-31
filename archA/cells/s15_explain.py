# %% [markdown]
# ## S15. Explanation cards and the six tests that they are true
#
# **BEFORE RUNNING THIS CELL: NOTHING TO CHANGE (EXPLAIN.* IN S1). FOR THE HUMAN CHECK (TEST 5), TWO PEOPLE MUST RATE 50 ALERT CARDS; THIS CELL WRITES THE SHEET. FEATURE NAMES COME ONLY FROM PEOPLE (THE NAMING SHEET OF S13): A LANGUAGE MODEL MAY NEVER INVENT A NAME.**
# *Why:* every alert comes with a card built from the same numbers that produced it, so the reasons are the model's actual reasons and not a story written afterwards. A card is **faithful** (it comes from the computation) and **checkable** (a person can look at the footage).
# Contents: the **risk line** (calibrated R2 / R5 / R10 and the guard flag); **top reasons** (the three largest feature contributions, in logit units, with the feature's name and how many seconds ago it rose; unnamed features are shown as "unnamed feature #id" with their example clips);
# **who** (Level-3 attention weights: which people and which pair; boxes drawn on the frame); **which familiar concept** it matches (a probe is shown only if its held-out score is above 0.6, with the score printed); the **surprise map** (per-person future-latent error as colour);
# **similar cases** (five nearest training segments by cosine similarity of feature vectors, with outcome and lead time); **counterfactual** (top feature set to zero: exact for the additive head; each attended person removed: re-run); **doubt** (share of the logit explained by named features, guard score, length of the pre-trigger pad). The sentence is a template filled from numbers; a language model may only reword it, never add facts.
# **Six tests** (spec): 1 deletion / insertion curves against random features (area between), 2 randomisation of the readout weights (explanations must change), 3 stability across seeds (top-3 overlap and Spearman), 4 person test (masking the named person lowers the risk more than masking another person in >= 80% of alerts; set your own bar), 5 human check on 50 alerts (two raters, agreement), 6 coverage (share of alerts whose named features explain >= 60% of the logit).
# **If the deletion test fails, the cards are not shown.** What the card does not claim: it says what the model relied on, not what caused the violence; a precursor in this data can still be a quirk of how the clips were cut.

# %%
class EvidenceBank:
    """Store of training segments: feature vectors (kernel window mean over F*), outcome (violence within 10 s) and lead time. query(v, k) -> nearest by cosine."""
    def __init__(self): self.V = None; self.meta = []
    def build(self, vectors, meta):
        self.V = np.asarray(vectors, np.float32); self.meta = list(meta); self.n = np.linalg.norm(self.V, axis=1) + 1e-9; return self
    def query(self, v, k=5, exclude_video=None):
        v = np.asarray(v, np.float32); sims = (self.V @ v) / (self.n * (np.linalg.norm(v) + 1e-9)); order = np.argsort(-sims); out = []
        for i in order:
            if exclude_video is not None and self.meta[i]["video_id"] == exclude_video: continue
            out.append(dict(self.meta[i], similarity=float(sims[i])))
            if len(out) >= k: break
        return out

def bank_from_pipeline(pipe, recs, shards, cfg, max_per_video=200):
    """Evidence bank over the (training) records: vector = mean of the last K activation rows; outcome = onset within the largest horizon; lead = onset - t."""
    V, meta = [], []; K = cfg["READOUT"]["kernel_steps"]; Hmax = cfg["READOUT"]["horizons_s"][-1]
    for r in recs:
        o = pipe.run(shards[r["video_id"]], guard=False); on = r.get("onset"); idx = np.where(o["valid"])[0]
        if len(idx) > max_per_video: idx = idx[np.linspace(0, len(idx) - 1, max_per_video).astype(int)]
        for t in idx:
            if r["is_pos"] and on is not None and np.isfinite(on) and r["times"][t] >= on: continue
            V.append(o["W"][t].mean(0).numpy()); hit = bool(r["is_pos"] and on is not None and np.isfinite(on) and r["times"][t] < on <= r["times"][t] + Hmax)
            meta.append(dict(video_id=r["video_id"], step=int(t), outcome=hit, lead_s=float(on - r["times"][t]) if hit else None, category=r.get("category", "")))
    return EvidenceBank().build(np.array(V).reshape(len(V), -1) if V else np.zeros((0, pipe.J)), meta)

def rise_age(a, t, step_s, eps=1e-6):
    """Seconds since the continuous run of activity (a > eps) that contains step t began; 0 if the feature is not active at t."""
    if t >= len(a) or a[t] <= eps: return 0.0
    s = t
    while s > 0 and a[s - 1] > eps: s -= 1
    return float((t - s) * step_s)

def load_names(path):
    """feature -> consensus name from the naming sheet (both raters wrote the same normalised name); anything else stays unnamed."""
    names = {}
    if path and Path(path).exists():
        with open(path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                a, b = re.sub(r"\s+", " ", (r.get("name_a") or "").strip().lower()), re.sub(r"\s+", " ", (r.get("name_b") or "").strip().lower())
                if a and a == b: names[int(r["feature"])] = a
    return names

def feature_label(f, names): return names.get(int(f), f"unnamed feature #{int(f)}")

def explain_step(pipe, out, sh, t, cfg, names=None, cards=None, bank=None, tau=None, video_id=None, with_persons=True):
    """Explanation card (JSON-serialisable dict) for step t of a video run `out = pipe.run(sh)`. See the S15 note for the parts."""
    E = cfg["EXPLAIN"]; names = names or {}; cardby = {c["feature"]: c for c in (cards or [])}; risk = out["risk"][t]; H = len(risk); hz = cfg["READOUT"]["horizons_s"]
    if tau is not None: hi = next((h for h in range(H) if risk[h] >= tau), int(np.argmax(risk)))
    else: hi = int(np.argmax(risk))
    W = out["W"][t:t + 1]; e = torch.tensor(out["e"][t:t + 1]); u = torch.tensor(out["u"][t:t + 1]); card = dict(video_id=video_id, step=int(t), time_s=float(sh["times"][t]), model_note="model's reasons, not causes")
    card["risk"] = dict(R2=float(risk[0]), R5=float(risk[1]), R10=float(risk[2]), horizon_s=hz[hi], guard=float(out["g"][t]))
    if not hasattr(pipe.readout, "contributions"):
        card["reasons"] = []; card["doubt"] = dict(low_explanation_confidence=True, note="the GRU comparison readout has no exact decomposition"); return card
    c = pipe.readout.contributions(W, e, u); feat = c["feat"][0, hi].detach().numpy(); total_abs = float(np.abs(feat).sum() + abs(float(c["surprise"][0, hi])) + abs(float(c["speed"][0, hi])) + 1e-12)
    order = np.argsort(-feat)[: E["top_features"]]; reasons = []
    for j in order:
        if feat[j] <= 0: continue
        fid = int(pipe.F_star[j]); probes = {k: v for k, v in (cardby.get(fid, {}).get("probes") or {}).items() if v is not None and v >= E["min_probe_score"]}
        reasons.append(dict(feature=fid, name=feature_label(fid, names), named=int(fid) in names, contribution_logit=float(feat[j]), started_s_ago=rise_age(out["A"][:, j], t, cfg["STEP_S"]), concept=(max(probes, key=probes.get) if probes else None),
                            concept_score=(float(max(probes.values())) if probes else None)))
    card["reasons"] = reasons; card["surprise_logit"] = float(c["surprise"][0, hi]); card["speed_logit"] = float(c["speed"][0, hi])
    card["who"] = {}
    if with_persons:
        att = out["states"]["attn"][t].mean(0); N, M = cfg["MAX_PEOPLE"], cfg["PAIRS_KEPT"]; pres = sh["pid"][t] >= 0
        pw = np.where(pres, att[:N], -1.0); top = [int(s) for s in np.argsort(-pw)[:2] if pw[s] >= 0]; pairs = sh["pairs"][t]; pa = [(att[N + m], m) for m in range(M) if pairs[m, 0] >= 0]
        geo = sh["geo"][t].astype(np.float32); card["who"] = dict(people=[dict(slot=s, track_id=int(sh["pid"][t, s]), attention=float(att[s]), box_cxcywh=[float(x) for x in geo[s, :4]], surprise=float(out["states"]["eperson"][t, s])) for s in top],
                                                                  pair=(dict(slots=[int(x) for x in pairs[max(pa)[1]]], attention=float(max(pa)[0])) if pa else None))
    if bank is not None and len(bank.meta):
        v = out["W"][t].mean(0).numpy(); sim = bank.query(v, E["similar_cases"], exclude_video=video_id); hit = sum(1 for s in sim if s["outcome"])
        card["similar_cases"] = dict(cases=sim, followed_within_10s=hit, of=len(sim))
    cf = {}
    if reasons:
        j0 = pipe.cols[reasons[0]["feature"]]; a2 = out["W"][t:t + 1].clone(); a2[:, :, j0] = 0
        with torch.no_grad(): z2 = pipe.readout(a2, e, u); r2 = risks_from_logits(z2, pipe.temps)[0].numpy()
        cf["top_feature_removed"] = dict(feature=reasons[0]["feature"], risk_R5=float(r2[1]), delta_R5=float(r2[1] - risk[1]))
    if with_persons and card["who"].get("people"):
        pe = []
        for p in card["who"]["people"]:
            o2 = pipe.run(sh, drop_slot=p["slot"], guard=False); pe.append(dict(slot=p["slot"], delta_R5=float(o2["risk"][t, 1] - risk[1])))
        cf["person_removed"] = pe
    card["counterfactual"] = cf; named_share = float(sum(abs(feat[pipe.cols[r_["feature"]]]) for r_ in reasons if r_["named"]) / total_abs) if reasons else 0.0
    all_named = float(sum(abs(feat[pipe.cols[f]]) for f in pipe.F_star if f in names) / total_abs); card["doubt"] = dict(named_share_of_logit=all_named, guard=float(out["g"][t]), pad_steps=int(min(t, int(cfg["GATE"]["pad_s"] / cfg["STEP_S"]))), low_explanation_confidence=bool(all_named < E["min_coverage"]))
    if reasons:
        parts = [f"feature `{r_['name']}` ({r_['contribution_logit']:+.1f}" + (f", started {r_['started_s_ago']:.0f} s ago" if r_["started_s_ago"] > 0 else "") + ")" for r_ in reasons[:3]]
        card["sentence"] = f"Alert: violence likely within {hz[hi]} s ({100 * risk[hi]:.0f}%). Main reasons: " + " and ".join(parts) + ". These are the model's reasons, not causes." + (" Low explanation confidence." if card["doubt"]["low_explanation_confidence"] else "")
    else: card["sentence"] = f"Risk {100 * risk[hi]:.0f}% within {hz[hi]} s; no single feature pushes it up. Low explanation confidence."
    return card

def render_card_clip(frames, step_geo, eperson, att_slots, t_frame, path, sentence="", fps=5, last_s=8.0):
    """Short clip ending AT the alert frame (never after it) with boxes coloured by surprise (green to red) and the attended persons outlined in white. frames [T,H,W,3] RGB; step_geo [N,4] normalised cx,cy,w,h
    at the alert (boxes are held over the clip; a full per-frame overlay needs the track table)."""
    import cv2
    t0 = max(0, int(t_frame - last_s * fps)); fr = frames[t0: t_frame + 1]; H, W = fr.shape[1:3]; vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    if not vw.isOpened(): return False
    mx = max(float(np.max(eperson)) if len(eperson) else 1.0, 1e-6)
    for f in fr:
        im = cv2.cvtColor(f.copy(), cv2.COLOR_RGB2BGR)
        for s in range(len(step_geo)):
            cx, cy, w, h = step_geo[s]
            if w <= 0: continue
            x0, y0, x1, y1 = int((cx - w / 2) * W), int((cy - h / 2) * H), int((cx + w / 2) * W), int((cy + h / 2) * H); q = float(eperson[s]) / mx; col = (0, int(255 * (1 - q)), int(255 * q))
            cv2.rectangle(im, (x0, y0), (x1, y1), (255, 255, 255) if s in att_slots else col, 3 if s in att_slots else 1)
        if sentence: cv2.putText(im, sentence[:60], (4, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
        vw.write(im)
    vw.release(); return True

# ---------------- the six tests ----------------
def topk_order(contrib):
    """[B,J] contributions -> ranking of features per sample, largest positive first."""
    return np.argsort(-contrib, axis=1)

@torch.no_grad()
def deletion_insertion(readout, W, e, u, h_idx=1, k_max=None, n_random=20, seed=0, temps=None):
    """Test 1. W [B,K,J]. For k = 0..k_max remove (set to zero) the top-k features of every sample by contribution, vs removing k random features. Returns dict(k, top, random, area_between_deletion, ins_top, ins_random, area_between_insertion).
    Insertion starts from the all-removed window and restores the features in the same orders."""
    B, K, J = W.shape; k_max = k_max or min(J, 8); rng = np.random.RandomState(seed); c = readout.contributions(W, e, u)["feat"][:, h_idx].numpy(); order = topk_order(c)
    def risk_with(mask_removed): Wm = W * (~mask_removed).unsqueeze(1).float(); return risks_from_logits(readout(Wm, e, u), temps)[:, h_idx].mean().item()
    def rem_mask(ordr, k):
        m = np.zeros((B, J), bool)
        for b in range(B): m[b, ordr[b, :k]] = True
        return torch.tensor(m)
    ks = list(range(0, k_max + 1)); top = [risk_with(rem_mask(order, k)) for k in ks]
    rnd = np.mean([[risk_with(rem_mask(np.stack([rng.permutation(J) for _ in range(B)]), k)) for k in ks] for _ in range(n_random)], 0)
    ins_top = [risk_with(~rem_mask(order, k)) for k in ks]                                    # insertion: only the first k of the ranking is kept (all others removed)
    ins_rnd = np.mean([[risk_with(~rem_mask(np.stack([rng.permutation(J) for _ in range(B)]), k)) for k in ks] for _ in range(n_random)], 0)
    area_del = _trap(rnd - np.array(top), ks); area_ins = _trap(np.array(ins_top) - ins_rnd, ks)
    return dict(k=ks, top=top, random=rnd.tolist(), area_between_deletion=float(area_del), ins_top=ins_top, ins_random=ins_rnd.tolist(), area_between_insertion=float(area_ins), passed=bool(area_del > 0))

def jaccard(a, b): a, b = set(a), set(b); return len(a & b) / max(len(a | b), 1)

@torch.no_grad()
def randomisation_check(readout, W, e, u, h_idx=1, top=3, seed=0, n_reinit=5):
    """Test 2. Re-initialise the readout weights: if the top-3 explanations barely change they were not explaining the model. Returns mean Jaccard (low is good) and pass flag (< 0.5)."""
    c0 = readout.contributions(W, e, u)["feat"][:, h_idx].numpy(); t0 = [set(np.argsort(-c)[:top]) for c in c0]; js = []
    for s in range(n_reinit):
        torch.manual_seed(1000 + seed + s); r = copy.deepcopy(readout)
        with torch.no_grad(): r.v.normal_(0, float(readout.v.std() + 1e-6)); r.kern.normal_(0, 1.0)
        c1 = r.contributions(W, e, u)["feat"][:, h_idx].numpy(); js += [jaccard(a, np.argsort(-c)[:top]) for a, c in zip(t0, c1)]
    return dict(mean_jaccard=float(np.mean(js)), passed=bool(np.mean(js) < 0.5))

@torch.no_grad()
def stability_across_seeds(readouts, W, e, u, h_idx=1, top=3):
    """Test 3. Same alerts, readouts trained with different seeds: mean pairwise top-3 Jaccard and Spearman of the contribution vectors."""
    cs = [r.contributions(W, e, u)["feat"][:, h_idx].numpy() for r in readouts]; js, rs = [], []
    for i in range(len(cs)):
        for j in range(i + 1, len(cs)):
            js += [jaccard(np.argsort(-a)[:top], np.argsort(-b)[:top]) for a, b in zip(cs[i], cs[j])]; rs += [spearman(a, b) for a, b in zip(cs[i], cs[j]) if a.std() > 0 and b.std() > 0]
    return dict(mean_top3_jaccard=float(np.mean(js)), mean_spearman=float(np.mean(rs)) if rs else float("nan"))

def person_test(pipe, shards, alerts, cfg, bar=None, seed=0):
    """Test 4. alerts: list of (video_id, step). For each alert with >= 2 people: risk drop (R5) when the card's named person is masked vs when another person is masked. Returns share where the named person matters more."""
    bar = bar or cfg["EXPLAIN"]["person_test_bar"]; rng = np.random.RandomState(seed); wins = tot = 0
    for vid, t in alerts:
        sh = shards[vid]; o = pipe.run(sh, guard=False); card = explain_step(pipe, o, sh, t, cfg, with_persons=True, video_id=vid); ppl = card["who"].get("people", []); pres = [s for s in np.where(sh["pid"][t] >= 0)[0]]
        if not ppl or len(pres) < 2: continue
        named = ppl[0]["slot"]; others = [s for s in pres if s != named]; other = int(rng.choice(others))
        d_named = o["risk"][t, 1] - pipe.run(sh, drop_slot=named, guard=False)["risk"][t, 1]; d_other = o["risk"][t, 1] - pipe.run(sh, drop_slot=other, guard=False)["risk"][t, 1]
        tot += 1; wins += int(d_named > d_other)
    share = wins / tot if tot else float("nan"); return dict(share=share, n=tot, passed=bool(tot > 0 and share >= bar), bar=bar)

def coverage_share(cards, min_cov=0.6):
    """Test 6: share of alerts whose named features explain at least `min_cov` of the logit."""
    v = [c["doubt"]["named_share_of_logit"] >= min_cov for c in cards if "doubt" in c and "named_share_of_logit" in c["doubt"]]; return float(np.mean(v)) if v else float("nan")

def human_check_sheet(cards, path, n=50, seed=0):
    """Test 5: a CSV for two raters: card sentence, clip name, rating columns (correct / partly / wrong) per reason."""
    rng = np.random.RandomState(seed); pick = rng.permutation(len(cards))[:n]; rows = [dict(alert=int(i), video_id=cards[i].get("video_id"), step=cards[i]["step"], sentence=cards[i].get("sentence", ""), rater_a="", rater_b="") for i in pick]
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as f: w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["alert"]); w.writeheader(); w.writerows(rows)
    return rows

def human_agreement(a, b, labels=("correct", "partly", "wrong")):
    """Cohen's kappa and raw agreement of two raters over the three-level rating."""
    a = [x.strip().lower() for x in a]; b = [x.strip().lower() for x in b]; n = len(a)
    if n == 0: return dict(agreement=float("nan"), kappa=float("nan"))
    po = float(np.mean([x == y for x, y in zip(a, b)])); pe = sum((a.count(l) / n) * (b.count(l) / n) for l in labels); return dict(agreement=po, kappa=(po - pe) / (1 - pe) if pe < 1 else 1.0, share_correct=float(np.mean([x == "correct" for x in a + b])))

def faithfulness_report(deletion, randomisation, stability, person, coverage):
    """Collects the tests; `cards_allowed` is False if the deletion test fails (spec: then do not show the cards)."""
    return dict(deletion=deletion, randomisation=randomisation, stability=stability, person=person, coverage=coverage, cards_allowed=bool(deletion.get("passed", False)))

def _selftest_s15():
    import tempfile
    rng = np.random.RandomState(0)
    # --- tests 1-3 on the planted toy readout (known rule: feature 3)
    cfg = apply_smoke(CONFIG); cfg["TRAIN"].update(epochs=10, steps_per_epoch=30, patience=6, batch=16); recs, A_by, e_by, u_by, y_by = _toy_readout_world(70, seed=5); w_by = {r["video_id"]: 1.0 for r in recs}
    tr = ReadoutData(recs[:50], A_by, e_by, u_by, cfg, y_by, w_by); va = ReadoutData(recs[50:], A_by, e_by, u_by, cfg, y_by, w_by); models = [train_readout(tr, va, cfg, seed=s, log=lambda *_: None)[0] for s in range(3)]
    pos = np.where((va.y[:, 1] > 0.5).numpy())[0]; Wp = va.window(torch.as_tensor(pos)); ep_, up_ = va.e[pos], va.u[pos]
    di = deletion_insertion(models[0], Wp, ep_, up_, h_idx=1, k_max=4, n_random=10); print("deletion: top", np.round(di["top"], 3), "random", np.round(di["random"], 3), "area", round(di["area_between_deletion"], 3))
    assert di["passed"] and di["area_between_deletion"] > 0.02 and di["area_between_insertion"] > 0, "removing the top features must hurt more than removing random ones"
    rz = randomisation_check(models[0], Wp, ep_, up_); assert rz["passed"], rz
    st = stability_across_seeds(models, Wp, ep_, up_); assert st["mean_top3_jaccard"] > 0.6 and st["mean_spearman"] > 0.5, st
    # a model whose weights are all zero makes the deletion test fail -> cards are not shown
    dead = AdditiveReadout(6, 3, 6); di0 = deletion_insertion(dead, Wp, ep_, up_, h_idx=1, k_max=3, n_random=3); fr = faithfulness_report(di0, rz, st, dict(share=1.0, n=1, passed=True), 1.0); assert not fr["cards_allowed"], "an empty readout cannot pass the deletion test"
    assert faithfulness_report(di, rz, st, dict(share=1.0, n=1, passed=True), 1.0)["cards_allowed"]
    # human check + naming agreement utilities
    ha = human_agreement(["correct", "partly", "wrong", "correct"], ["correct", "wrong", "wrong", "correct"]); assert abs(ha["agreement"] - 0.75) < 1e-9 and 0 < ha["kappa"] < 1
    # --- cards on a synthetic world with the smoke trunk and a readout with non-zero weights
    worlds = make_world(8, seed=41); store, tabs, raws = make_store_from_worlds(worlds, cfg); ids = list(raws); cfg2 = copy.deepcopy(cfg); cfg2["TRAIN"].update(epochs=2, steps_per_epoch=6)
    enc, pred, _ = stage1_latent(store, ids[:6], ids[6:], cfg2, log=lambda *_: None); states = {v: encode_video_states(enc, pred, store.get(v), cfg) for v in ids}; cfg3 = copy.deepcopy(cfg); cfg3["TRAIN"].update(epochs=3, steps_per_epoch=20)
    sae, _ = stage2_sae(states, ids[:6], cfg3, log=lambda *_: None); Fs = [int(f) for f in np.unique(np.concatenate([sae_codes(sae, states[v]["h"], states[v]["valid"])[0][states[v]["valid"]].ravel() for v in ids[:3]]))[:6]]
    ro = AdditiveReadout(len(Fs), 3, cfg["READOUT"]["kernel_steps"]);
    with torch.no_grad(): ro.v.normal_(0, 1.0); ro.b.fill_(-1.0); ro.g.normal_(0, 1.0)
    pipe = RiskPipeline(cfg, enc, pred, sae, Fs, ro, guard=Guard(5, 0.05).fit(torch.tensor(np.concatenate([states[v]["h"][states[v]["valid"]] for v in ids[:6]])).to(DEVICE)).calibrate(torch.tensor(np.concatenate([states[v]["h"][states[v]["valid"]] for v in ids[6:]])).to(DEVICE), sae))
    shards = {v: store.get(v) for v in ids}; recs_w = [dict(video_id=v["video_id"], is_pos=v["onset_s"] is not None, onset=v["onset_s"], times=raws[v["video_id"]]["times"], valid=raws[v["video_id"]]["passed"], category=v["category"]) for v in worlds]
    bank = bank_from_pipeline(pipe, recs_w[:6], shards, cfg); assert len(bank.meta) > 10 and all(("lead_s" in m) for m in bank.meta); nb = bank.query(bank.V[0], 5, exclude_video=bank.meta[0]["video_id"]); assert len(nb) == 5 and all(n["video_id"] != bank.meta[0]["video_id"] for n in nb) and nb[0]["similarity"] >= nb[-1]["similarity"]
    vid = ids[0]; sh = shards[vid]; o = pipe.run(sh); t = int(np.argmax(o["risk"][:, 1] * o["valid"])); names = {Fs[0]: "one person closes the distance"}
    card = explain_step(pipe, o, sh, t, cfg, names=names, cards=[dict(feature=Fs[0], probes=dict(closing=0.8, distance=0.4))], bank=bank, tau=0.0, video_id=vid)
    json.dumps(card); assert set(("risk", "reasons", "who", "counterfactual", "doubt", "sentence")) <= set(card) and card["risk"]["R2"] <= card["risk"]["R5"] + 1e-6 <= card["risk"]["R10"] + 1e-5
    assert all(r["contribution_logit"] > 0 for r in card["reasons"]) and len(card["reasons"]) <= cfg["EXPLAIN"]["top_features"] and "model's reasons" in card["sentence"] or "no single feature" in card["sentence"]
    named = [r for r in card["reasons"] if r["named"]]; assert all(r["name"] == "one person closes the distance" for r in named) and all(r["name"].startswith("unnamed feature #") for r in card["reasons"] if not r["named"])
    if named: assert named[0]["concept"] == "closing" and named[0]["concept_score"] == 0.8, "a probe is shown only above the 0.6 bar"
    if card["reasons"]:                                                                          # the counterfactual is exact: recompute by hand
        j0 = pipe.cols[card["reasons"][0]["feature"]]; W = o["W"][t:t + 1].clone(); W[:, :, j0] = 0; r_ = risks_from_logits(pipe.readout(W, torch.tensor(o["e"][t:t + 1]), torch.tensor(o["u"][t:t + 1])), pipe.temps)[0, 1].item(); assert abs(r_ - card["counterfactual"]["top_feature_removed"]["risk_R5"]) < 1e-6
        csum = pipe.readout.contributions(o["W"][t:t + 1], torch.tensor(o["e"][t:t + 1]), torch.tensor(o["u"][t:t + 1])); assert abs(float(sum(csum[k].sum() if k == "feat" else 0 for k in ["feat"])) - float(csum["feat"].sum())) < 1e-6
    assert rise_age(np.array([0, 0, 1, 1, 1.0]), 4, 0.8) == 1.6 and rise_age(np.array([1, 1, 0, 0, 0.0]), 4, 0.8) == 0.0
    assert card["similar_cases"]["of"] == cfg["EXPLAIN"]["similar_cases"] and 0 <= card["similar_cases"]["followed_within_10s"] <= card["similar_cases"]["of"]
    # person test and coverage run end to end; names file requires two matching raters
    pt = person_test(pipe, shards, [(vid, t)], cfg); assert pt["n"] in (0, 1) and (pt["n"] == 0 or 0 <= pt["share"] <= 1)
    assert coverage_share([dict(doubt=dict(named_share_of_logit=0.7)), dict(doubt=dict(named_share_of_logit=0.2))]) == 0.5
    d = Path(tempfile.mkdtemp()); sheet = d / "names.csv"; naming_sheet([dict(feature=5), dict(feature=9)], {}, str(sheet))
    import pandas as pd; df = pd.read_csv(sheet); df["name_a"] = ["Follows", "turns"]; df["name_b"] = ["follows ", "stops"]; df.to_csv(sheet, index=False); assert load_names(str(sheet)) == {5: "follows"}, "only features both raters named identically get a name"
    rows = human_check_sheet([card] * 4, str(d / "human.csv"), n=3); assert len(rows) == 3 and (d / "human.csv").exists()
    # overlay clip ends at the alert frame
    fr = worlds[0]["frames"]; geo = sh["geo"][t][:, :4].astype(np.float32).copy(); geo[:, 2] = geo[:, 2] * fr.shape[1] / fr.shape[2]; okv = render_card_clip(fr, geo, o["states"]["eperson"][t], [0], 20, str(d / "card.mp4"), card["sentence"])
    if okv:
        import cv2; cap = cv2.VideoCapture(str(d / "card.mp4")); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); cap.release(); assert n == 21, "the clip must end at the alert frame (21 frames up to frame 20)"
    print("S15 self-test ok: deletion / insertion, randomisation, seed stability, card contents, exact counterfactual, probe bar, bank, person test, coverage, human sheets, overlay ends at the alert, deletion failure blocks the cards")

_selftest_s15()

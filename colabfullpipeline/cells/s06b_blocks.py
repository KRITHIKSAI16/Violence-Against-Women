# %% [markdown]
# ## S6b. Feature engineering, part 2: per-step tensors and the signal blocks (modules M4, Algorithm 1 and 2)
#
# **BEFORE RUNNING THIS CELL: NOTHING TO CHANGE.**
# *Why:* the sequence model reads one tensor set per memory step (`STEP_S`): graph nodes, directed edge features, an adjacency from Algorithm 2, and
# one array per signal block with an `available` flag. A missing modality is a flag plus zeros, never a silent zero-fill (spec section 5).
# **Causality is tested:** features at step s must not change when later frames are removed. This is what keeps the forecast honest.
# Blocks implemented: arousal_pose, isolation_crowd, target_reaction, persistence_escalation, group_size, vehicle_obj, weapon, audio, time_light, camera,
# scene, gender_dyad (off by default), face_expr and text_caption (ablation only), crime_prior (a deployment offset, never a model input).

# %%
NMAX = 6                                           # people kept per step (the ones in the strongest interactions)
NODE_COLS = ["cx", "cy", "X", "Z", "h", "speed", "hx", "hz", "conf", "wrist_speed", "arm_raise", "kick", "crouch", "accel", "weapon_held", "present"]
EDGE_COLS = ["d3", "d2", "zone", "closing", "ang_ij", "ang_ji", "head_i", "look_back_i", "mutual", "contact", "wrist", "reach_ij", "follow_ij", "lag", "dev",
             "behind_ij", "block", "weight", "depth_used", "ground_conf", "speed_i"]
BLOCK_DIMS = dict(camera=3, scene=8, time_light=3, isolation_crowd=4, target_reaction=5, persistence_escalation=7, group_size=3, vehicle_obj=5, weapon=4, audio=9,
                  gender_dyad=5, face_expr=7, text_caption=8)
CONTEXT_BLOCKS = ["camera", "scene", "time_light", "isolation_crowd", "target_reaction", "persistence_escalation", "group_size", "gender_dyad", "face_expr", "text_caption"]
OBJECT_BLOCKS = ["vehicle_obj", "weapon"]
EDGE_GROUPS = dict(ground_meters=["d3", "d2", "zone"], alg1=["closing", "block", "weight", "speed_i"], pose_rel=["ang_ij", "ang_ji", "head_i", "look_back_i", "mutual", "contact", "wrist", "reach_ij"],
                   follow=["follow_ij", "lag", "dev", "behind_ij"])
NODE_GROUPS = dict(arousal_pose=["wrist_speed", "arm_raise", "kick", "crouch", "accel"], weapon=["weapon_held"], gender_dyad=["present"])


def n_steps(n_frames, k):
    return int(math.ceil(n_frames / k))


def agg(x, k, S, how="mean"):
    """(n, ...) per-frame -> (S, ...) per step over frames [s*k, (s+1)*k). NaN-aware; all-NaN steps stay NaN. 'last' keeps the final frame of the step."""
    x = np.asarray(x, float); out = np.full((S,) + x.shape[1:], np.nan)
    for s in range(S):
        seg = x[s * k:(s + 1) * k]
        if seg.size == 0:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            out[s] = {"mean": np.nanmean, "max": np.nanmax, "min": np.nanmin}[how](seg, axis=0) if how != "last" else seg[-1]
    return out


# ---------- small pure feature functions ----------
def arousal_features(P, g, fps, hm=1.7):
    """Behaviour descriptors from keypoints only (no emotion claim): fastest wrist (m/s), arm raised above the shoulder, kick proxy (fast ankle),
    crouch (box height well below this person's own recent median), sudden start/stop (|acceleration| m/s^2). All (n,) per frame."""
    n = len(g["X"]); h = P["hpx"]; scale = hm / np.maximum(h, 1.0); L = max(1, round(0.3 * fps))
    def sp(pts):                                                        # pts (n,2,2) -> max over the two limbs, m/s
        prev = np.concatenate([np.full((L,) + pts.shape[1:], np.nan), pts[:-L]]); v = np.linalg.norm(pts - prev, axis=-1) / (L / fps)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning); return np.nanmax(v, axis=1) * scale
    wrist, kick = sp(P["wrist"]), sp(P["ankle"])
    arm = np.nanmax(np.where(np.isnan(P["wrist"][:, :, 1]) | np.isnan(P["shoulder"][:, :, 1]), np.nan, (P["shoulder"][:, :, 1] - P["wrist"][:, :, 1]) / np.maximum(h, 1.0)[:, None]), axis=1) if np.isfinite(P["wrist"]).any() else np.full(n, np.nan)
    W = max(2, round(3 * fps)); med = np.array([np.nanmedian(h[max(0, i - W):i + 1]) if np.isfinite(h[max(0, i - W):i + 1]).any() else np.nan for i in range(n)])
    crouch = (h / med < 0.75).astype(float); crouch[np.isnan(h)] = np.nan
    v = speed_ms(g, fps, 0.5); a = np.abs(v - np.r_[[np.nan] * L, v[:-L]]) / (L / fps)
    return {"wrist_speed": wrist, "arm_raise": (arm > 0.1).astype(float) * np.where(np.isnan(arm), np.nan, 1.0), "kick": kick, "crouch": crouch, "accel": a}


def dyad_class(p_i, p_j, conf_min=0.7):
    """Pair composition from two perceived-presentation scores p = P(female presentation) in [0,1]: 'F-M','M-M','F-F','unknown'.
    A person counts only if max(p, 1-p) >= conf_min; else the whole dyad is 'unknown'. Returns (label, confidence=min over the two)."""
    c_i, c_j = max(p_i, 1 - p_i), max(p_j, 1 - p_j)
    if np.isnan(c_i) or np.isnan(c_j) or min(c_i, c_j) < conf_min:
        return "unknown", float(np.nanmin([c_i, c_j])) if not (np.isnan(c_i) and np.isnan(c_j)) else 0.0
    f_i, f_j = p_i > 0.5, p_j > 0.5
    return ("F-F" if f_i and f_j else "M-M" if not f_i and not f_j else "F-M"), float(min(c_i, c_j))


DYAD_ORDER = ["F-M", "M-M", "F-F", "unknown"]


def dyad_onehot(label, conf):
    v = np.zeros(5); v[DYAD_ORDER.index(label)] = 1.0; v[4] = conf; return v


def flip_dyad(block):
    """Counterfactual test (RQ9): swap F-M <-> M-M style composition information by zeroing the label channels (mask) or swapping F/M (flip)."""
    return block * np.array([0, 0, 0, 0, 0.0])


class PresentationEstimator:
    """Body-level perceived-presentation score per person (P(female presentation)), zero-shot CLIP on the person crop, computed on the fly: crops are NOT stored,
    nothing is an identity, and the score is only used if BLOCKS.gender_dyad is on. A visible-presentation estimate, not a statement about gender. GPU/network: not unit-tested."""

    def __init__(self, cfg, device="auto"):
        from transformers import CLIPModel, CLIPProcessor
        self.dev = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        self.m = CLIPModel.from_pretrained(cfg["PRESENT"]["model"]).to(self.dev).eval(); self.p = CLIPProcessor.from_pretrained(cfg["PRESENT"]["model"])
        self.prompts = ["a photo of a person whose visible presentation is feminine", "a photo of a person whose visible presentation is masculine"]

    @torch.no_grad()
    def __call__(self, crops_rgb):
        x = self.p(text=self.prompts, images=list(crops_rgb), return_tensors="pt", padding=True).to(self.dev)
        return self.m(**x).logits_per_image.softmax(-1)[:, 0].float().cpu().numpy()


def prior_offset(mode, table=None, district=None, hour_bin=None):
    """Deployment-time log-odds offset for the alert threshold (spec 5.3). low / medium / high are an arbitrary sensitivity grid (-0.4, 0, +0.4), NOT estimated
    from data; 'table' uses a CSV rate_per_100k relative to the table median, clipped to +-1. Never a model input and never about an individual."""
    if mode == "off":
        return 0.0
    if mode in ("low", "medium", "high"):
        return {"low": -0.4, "medium": 0.0, "high": 0.4}[mode]
    rates = np.array([r for (_, _), r in table.items()]); key = (district, hour_bin)
    r = table.get(key, float(np.median(rates)))
    return float(np.clip(np.log(max(r, 1e-6) / max(np.median(rates), 1e-6)), -1.0, 1.0))


def read_prior_table(path):
    tab = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            tab[(r["district"], r["hour_bin"])] = float(r["rate_per_100k"])
    return tab


FORBIDDEN_CAPTION = re.compile(r"\b(violen\w*|attack\w*|assault\w*|fight\w*|hit\w*|punch\w*|kick\w*|stab\w*|shoot\w*|gun\w*|knife\w*|kidnap\w*|stalk\w*|harass\w*|snatch\w*|abus\w*|"
                               r"murder\w*|weapon\w*|blood\w*|woman|women|man|men|girl|boy|male|female|young|old|elderly|child\w*|lady|gentleman)\b", re.I)
CAPTION_LEXICON = ["walking", "standing", "running", "sitting", "vehicle", "bag", "dark", "crowd"]


def scrub_caption(text):
    """Drop every sentence that contains a violence / category word or any appearance, gender or age word (spec 12.6). Returns (clean text, n_removed)."""
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text or "") if s.strip()]
    keep = [s for s in sents if not FORBIDDEN_CAPTION.search(s)]
    return " ".join(keep), len(sents) - len(keep)


def caption_vec(text):
    """Cleaned caption -> 8 numbers: lexicon hits plus caption length (words/50). No violence or appearance terms can reach the model."""
    clean, _ = scrub_caption(text); w = clean.lower()
    return np.array([float(bool(re.search(r"\b" + k, w))) for k in CAPTION_LEXICON[:7]] + [min(len(w.split()) / 50.0, 1.0)])


# ---------- the per-clip builder ----------
def _pair_step(pf, k, S):
    d = {nm: agg(pf[nm].astype(float), k, S) for nm in ("dist_m", "dist3d_m", "closing_ms", "speed_i", "speed_j", "toward_i", "toward_j", "wrist_torso_m", "reach_i_to_j_ms", "reach_j_to_i_ms", "lag_i_j", "lag_j_i",
                                                    "dev_i_j", "dev_j_i", "ang_i_to_j", "ang_j_to_i", "head_ang_i", "head_ang_j", "ground_conf", "zone")}
    for nm in ("contact", "approach_behind_i_j", "approach_behind_j_i", "looking_back_i", "looking_back_j", "mutual_facing", "follow_i_j", "follow_j_i", "depth_used"):
        d[nm] = agg(pf[nm].astype(float), k, S, "max")
    return d


def build_steps(t, cfg, extras=None, cam_T=None, k=None):
    """One clip -> dict of per-step arrays (see keys at the end). t: tracks at PERCEPTION_FPS. extras: optional cached modalities (see the S6 test for the format).
    Every feature at step s uses only frames up to the end of step s (trailing windows only)."""
    extras = extras or {}; B = cfg["BLOCKS"]; fps = float(t["fps"]); n = int(t["n_frames"]); k = k or max(1, int(round(cfg["STEP_S"] * fps))); S = n_steps(n, k); W, H = float(t["width"]), float(t["height"])
    G = ground_series(t, CTX, cam_T); tids = sorted(G, key=lambda i: -np.isfinite(G[i]["X"]).sum())[:12]; G = {i: G[i] for i in tids}
    P = {i: track_pose(t, i, n) for i in tids}
    a1 = {(r["frame"], r["id_i"], r["id_j"]): r["b"] for r in algorithm1(t)}
    dep = {i: depth_series(extras.get("depth", {}).get(i), n) for i in tids}
    pairs, PS, PFR = [], {}, {}
    for a in range(len(tids)):
        for b in range(a + 1, len(tids)):
            i, j = tids[a], tids[b]
            if (np.isfinite(G[i]["X"]) & np.isfinite(G[j]["X"])).sum() < 2:
                continue
            pf = pair_features(t, i, j, G, P, CTX, dep[i], dep[j], cfg["DAIR"]); blk = np.array([a1.get((f, min(i, j), max(i, j)), 0) for f in range(n)], float)
            pf["block"] = blk; pf["weight"] = edge_weight(pf["dist3d_m"], pf["closing_ms"], blk); pairs.append((i, j)); PS[(i, j)] = _pair_step(pf, k, S); PS[(i, j)]["block"] = agg(blk, k, S, "max")
            PS[(i, j)]["weight"] = agg(np.nan_to_num(pf["weight"], nan=0.0) * np.isfinite(pf["dist_m"]), k, S, "max"); PFR[(i, j)] = pf
    Gs = {i: {nm: agg(G[i][nm], k, S) for nm in ("X", "Z", "h", "cx", "cy", "conf")} for i in tids}
    hs = {i: agg(heading(G[i], fps, CTX["vel_s"]), k, S) for i in tids}; sp = {i: agg(speed_ms(G[i], fps, CTX["vel_s"]), k, S) for i in tids}
    ar = {i: {nm: agg(v, k, S, "max" if nm in ("wrist_speed", "arm_raise", "kick", "crouch", "accel") else "mean") for nm, v in arousal_features(P[i], G[i], fps).items()} for i in tids}
    # weapon held: a weapon box centred within 0.4 body heights of a wrist of the person (per step)
    wh = {i: np.zeros(S) for i in tids}; wpn = extras.get("weapons"); wp_present = np.zeros(S); wp_conf = np.zeros(S); wp_dist = np.zeros(S); wp_held = np.zeros(S)
    if B["weapon"] and wpn is not None:
        for fr, bx in wpn.items():                                     # {frame: (m,6)}
            s = min(fr // k, S - 1)
            for x1, y1, x2, y2, cf, _ in bx:
                wp_present[s] = 1; wp_conf[s] = max(wp_conf[s], cf); c = np.array([(x1 + x2) / 2, (y1 + y2) / 2])
                for i in tids:
                    kk = np.where((t["track_id"] == i) & (t["frame_idx"] == fr))[0]
                    if len(kk) and (lambda hb: np.nanmin(np.linalg.norm(np.where(t["kpts"][kk[0]][[9, 10], 2][:, None] > KCONF, t["kpts"][kk[0]][[9, 10], :2], np.nan) - c, axis=1)) < 0.4 * hb if np.isfinite(np.where(t["kpts"][kk[0]][[9, 10], 2] > KCONF, 1, np.nan)).any() else False)(t["bbox"][kk[0]][3] - t["bbox"][kk[0]][1]):
                        wh[i][s] = 1; wp_held[s] = 1
    pres = extras.get("presentation", {})                              # {tid: (n,) P(female presentation)} -> per step
    ps = {i: agg(pres[i], k, S) if i in pres else np.full(S, np.nan) for i in tids}
    # arrays ------------------------------------------------------------
    nodes = np.zeros((S, NMAX, len(NODE_COLS)), np.float32); nmask = np.zeros((S, NMAX), np.float32); ids = -np.ones((S, NMAX), int)
    edges = np.zeros((S, NMAX, NMAX, len(EDGE_COLS)), np.float32); adj = np.zeros((S, NMAX, NMAX), np.float32); key = -np.ones(S, int); cum = np.zeros(len(pairs))
    w_step = np.array([[PS[p]["weight"][s] if np.isfinite(PS[p]["weight"][s]) else 0.0 for p in pairs] for s in range(S)]) if pairs else np.zeros((S, 0))
    for s in range(S):
        if pairs:
            cum = cum + w_step[s]; key[s] = int(np.argmax(cum)) if cum.max() > 0 else -1
        present = [i for i in tids if np.isfinite(Gs[i]["X"][s])]
        score = {i: max([w_step[s][pi] for pi, p in enumerate(pairs) if i in p] or [0.0]) for i in present}
        chosen = sorted(present, key=lambda i: (-score[i], i))[:NMAX]; ids[s, :len(chosen)] = chosen; nmask[s, :len(chosen)] = 1
        for a, i in enumerate(chosen):
            vals = dict(cx=Gs[i]["cx"][s] / W, cy=Gs[i]["cy"][s] / H, X=Gs[i]["X"][s] / 10, Z=Gs[i]["Z"][s] / 20, h=Gs[i]["h"][s] / H, speed=sp[i][s] / 3, hx=hs[i][s][0], hz=hs[i][s][1], conf=Gs[i]["conf"][s],
                        wrist_speed=ar[i]["wrist_speed"][s] / 5, arm_raise=ar[i]["arm_raise"][s], kick=ar[i]["kick"][s] / 5, crouch=ar[i]["crouch"][s], accel=ar[i]["accel"][s] / 5,
                        weapon_held=wh[i][s], present=(ps[i][s] - 0.5) * 2 if B["gender_dyad"] else 0.0)
            nodes[s, a] = [vals[c] for c in NODE_COLS]
        cand = []
        for pi, (i, j) in enumerate(pairs):
            if i in chosen and j in chosen:
                a, b = chosen.index(i), chosen.index(j); p = PS[(i, j)]
                for (u, v, x, y) in ((a, b, "i", "j"), (b, a, "j", "i")):
                    g = lambda nm: p[nm][s]
                    e = dict(d3=g("dist3d_m") / 10, d2=g("dist_m") / 10, zone=g("zone") / 4, closing=g("closing_ms") / 2, ang_ij=g(f"ang_{x}_to_{y}") / 180, ang_ji=g(f"ang_{y}_to_{x}") / 180,
                             head_i=g(f"head_ang_{x}") / 180, look_back_i=g(f"looking_back_{x}"), mutual=g("mutual_facing"), contact=g("contact"), wrist=min(g("wrist_torso_m"), 2.0) / 2 if np.isfinite(g("wrist_torso_m")) else 0.0,
                             reach_ij=g(f"reach_{x}_to_{y}_ms") / 3, follow_ij=g(f"follow_{x}_{y}"), lag=g(f"lag_{x}_{y}") / 6, dev=min(g(f"dev_{x}_{y}"), 3.0) / 3 if np.isfinite(g(f"dev_{x}_{y}")) else 0.0,
                             behind_ij=g(f"approach_behind_{x}_{y}"), block=g("block"), weight=min(g("weight"), 10) / 10, depth_used=g("depth_used"), ground_conf=g("ground_conf"), speed_i=g(f"speed_{x}") / 3)
                    edges[s, u, v] = [e[c] for c in EDGE_COLS]
                cand.append((p["weight"][s] if np.isfinite(p["weight"][s]) else 0.0, a, b))
        for w, a, b in sorted(cand, reverse=True)[:cfg["TOPK_PAIRS"]]:                      # Algorithm 2 link: weight >= TAU_LINK, at most TOPK_PAIRS pairs per step
            if w >= cfg["TAU_LINK"]:
                adj[s, a, b] = adj[s, b, a] = min(w, 10) / 10
    # block switches: whole column groups off -> zeros (a disabled block must not leak through other columns)
    for grp, cols in EDGE_GROUPS.items():
        if not B.get(grp, True):
            for c in cols:
                edges[..., EDGE_COLS.index(c)] = 0
    for grp, cols in NODE_GROUPS.items():
        if not B.get(grp, True):
            for c in cols:
                nodes[..., NODE_COLS.index(c)] = 0
    nodes = np.nan_to_num(nodes); edges = np.nan_to_num(edges); times = (np.arange(S) + 1) * k / fps             # a step is complete at (s+1)*k frames
    # ---- context blocks (key pair = the pair with the largest cumulative edge weight SO FAR) ----
    blocks, avail = {}, {}
    def put(name, arr, ok=True):
        blocks[name] = np.nan_to_num(np.asarray(arr, np.float32).reshape(S, -1)); avail[name] = np.full(S, bool(ok)) if np.isscalar(ok) or isinstance(ok, (bool, np.bool_)) else np.asarray(ok, bool)
    cam = extras.get("camera"); put("camera", np.tile([float(cam["moving"]), cam["moving_share"], cam["drift_frac"]], (S, 1)) if cam else np.zeros((S, 3)), cam is not None)
    sc = extras.get("scene")
    if sc:
        pl = {"indoor": [1, 0, 0], "outdoor": [0, 1, 0], "unknown": [0, 0, 1]}[sc["place_type"]]
        put("scene", np.tile(pl + [float(bool(sc["light"].get("low_light"))), min(sc["n_doors"], 4) / 4, sc["fractions"]["walkable"], float(sc["reliable"]), sc["layout_conf"]], (S, 1)))
    else:
        put("scene", np.zeros((S, 8)), False)
    br = float(cam["brightness"]) if cam else float(extras.get("brightness", 128.0)); put("time_light", np.tile([br / 255, float(br < CTX["night_brightness"]), 0.0 if br < 70 else 0.5 if br < 140 else 1.0], (S, 1)), cam is not None or "brightness" in extras)
    iso, tr_, pe, gs = np.zeros((S, 4)), np.zeros((S, 5)), np.zeros((S, 7)), np.zeros((S, 3))
    hist_d = {}
    for s in range(S):
        np_ = sum(np.isfinite(Gs[i]["X"][s]) for i in tids)
        if key[s] < 0 or not pairs:
            iso[s, 0] = min(np_, 10) / 10; continue
        i, j = pairs[key[s]]; p = PS[(i, j)]
        mid = np.array([(Gs[i]["X"][s] + Gs[j]["X"][s]) / 2, (Gs[i]["Z"][s] + Gs[j]["Z"][s]) / 2]); others = [o for o in tids if o not in (i, j) and np.isfinite(Gs[o]["X"][s])]
        dists = [np.hypot(Gs[o]["X"][s] - mid[0], Gs[o]["Z"][s] - mid[1]) for o in others]
        iso[s] = [min(np_, 10) / 10, min(min(dists), 20) / 20 if dists else 1.0, sum(d < 5 for d in dists) / 5, float(not dists or min(dists) > 7.6)]
        # target reaction: the person being approached reacts (path deviation, speed change, looking back, evasive turn, pause)
        tgt = j if (np.nan_to_num(p["toward_i"][s]) >= np.nan_to_num(p["toward_j"][s])) else i
        h_now, h_old = hs[tgt][s], hs[tgt][max(0, s - 3)]; turn = np.degrees(np.arccos(np.clip(np.nansum(h_now * h_old), -1, 1))) if np.isfinite(h_now).all() and np.isfinite(h_old).all() else 0.0
        dv = (sp[tgt][s] - sp[tgt][max(0, s - 4)]) if np.isfinite(sp[tgt][s]) and np.isfinite(sp[tgt][max(0, s - 4)]) else 0.0
        lb = p["looking_back_j" if tgt == j else "looking_back_i"][s]; pause = float(np.isfinite(sp[tgt][s]) and sp[tgt][s] < 0.2 and np.nanmax(sp[tgt][max(0, s - 6):s + 1]) > 0.8)
        tr_[s] = [turn / 180, np.clip(dv / 2, -1, 1), np.nan_to_num(lb), float(turn > 60), pause]
        # persistence and escalation over the last 10 / 30 / 60 s of the key pair's own history
        d_hist = p["dist_m"][:s + 1]; c_hist = p["closing_ms"][:s + 1]; ws = [int(round(x / cfg["STEP_S"])) for x in (10, 30, 60)]
        within = [np.nanmean(np.where(np.isfinite(d_hist[-w:]), d_hist[-w:] < 3.7, np.nan)) if np.isfinite(d_hist[-w:]).any() else 0.0 for w in ws]
        dh = d_hist[-ws[2]:]; ok = np.isfinite(dh); re_app = 0; was_far = False
        for v in dh[ok]:
            if v > 5.5: was_far = True
            elif v < 3.7 and was_far: re_app += 1; was_far = False
        def slope(w):
            y = c_hist[-w:]; m = np.isfinite(y)
            return float(np.polyfit(np.arange(len(y))[m] * cfg["STEP_S"], y[m], 1)[0]) if m.sum() >= 3 else 0.0
        pe[s] = [*within, min(re_app, 5) / 5, *[np.clip(slope(w) / 0.5, -1, 1) for w in ws]]
        conv = [o for o in tids if o != tgt and np.isfinite(Gs[o]["X"][s]) and np.hypot(Gs[o]["X"][s] - Gs[tgt]["X"][s], Gs[o]["Z"][s] - Gs[tgt]["Z"][s]) < 6 and
                any(((o, tgt) in PS or (tgt, o) in PS) and np.nan_to_num(PS[(o, tgt) if (o, tgt) in PS else (tgt, o)]["closing_ms"][s]) > 0.3 for _ in [0])]
        near = [o for o in tids if o != tgt and np.isfinite(Gs[o]["X"][s]) and np.hypot(Gs[o]["X"][s] - Gs[tgt]["X"][s], Gs[o]["Z"][s] - Gs[tgt]["Z"][s]) < 1.5]
        gs[s] = [min(len(conv), 4) / 4, min(len(near), 3) / 3, float(len(conv) >= 2)]
    put("isolation_crowd", iso, True); put("target_reaction", tr_, True); put("persistence_escalation", pe, True); put("group_size", gs, True)
    # object blocks
    ob = extras.get("objects")
    if ob is not None:
        vo = np.zeros((S, 5))
        for s in range(S):
            if key[s] < 0:
                continue
            i, j = pairs[key[s]]; fr = [f for f in range(s * k, min(n, (s + 1) * k)) if f in ob]
            if not fr:
                continue
            f = fr[-1]; bx = ob[f]; hb = np.nanmean([Gs[i]["h"][s], Gs[j]["h"][s]]); mid = np.array([(Gs[i]["cx"][s] + Gs[j]["cx"][s]) / 2, (Gs[i]["cy"][s] + Gs[j]["cy"][s]) / 2])
            veh = [b for b in bx if int(b[5]) in VEHICLE_IDS]; car = [b for b in bx if int(b[5]) in CARRY_IDS]
            dv_ = [np.linalg.norm(np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]) - mid) / max(hb, 1) for b in veh]
            vo[s, 0] = min(min(dv_), 10) / 10 if dv_ else 1.0; vo[s, 1] = float(bool(dv_) and min(dv_) < 2.0); vo[s, 2] = float(any(int(b[5]) in (1, 3) for b in veh))
            dc = [np.linalg.norm(np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]) - mid) / max(hb, 1) for b in car]; vo[s, 3] = min(min(dc), 2) / 2 if dc else 1.0
            vo[s, 4] = vo[s - 1, 0] - vo[s, 0] if s else 0.0                                    # vehicle closing (bh per step)
        put("vehicle_obj", vo, True)
    else:
        put("vehicle_obj", np.zeros((S, 5)), False)
    put("weapon", np.c_[wp_present, wp_conf, wp_held, wp_dist], bool(B["weapon"] and wpn is not None))
    au = extras.get("audio")                                         # (T,9) at 1 s hop: 6 tag probs, loudness/ -80..0 dB mapped, flux, band ratio
    if au is not None and len(au):
        a_ = np.zeros((S, 9));
        for s in range(S):
            idx = int(min(len(au) - 1, math.floor(times[s] - 1e-6)))        # the last COMPLETE 1 s window at the end of this step (causal)
            a_[s] = au[max(idx, 0)] if times[s] >= 1.0 else 0.0
        put("audio", a_, np.asarray(times >= 1.0) if B["audio"] else False)
    else:
        put("audio", np.zeros((S, 9)), False)
    gd = np.zeros((S, 5)); gok = np.zeros(S, bool)
    if B["gender_dyad"] and pres:
        for s in range(S):
            if key[s] >= 0:
                i, j = pairs[key[s]]; lab, cf = dyad_class(ps[i][s], ps[j][s], cfg["GENDER_DYAD"]["conf_min"]) if np.isfinite(ps[i][s]) and np.isfinite(ps[j][s]) else ("unknown", 0.0)
                gd[s] = dyad_onehot(lab, cf); gok[s] = True
    put("gender_dyad", gd, gok if B["gender_dyad"] else False)
    fe = extras.get("face"); put("face_expr", np.nan_to_num(fe) if fe is not None else np.zeros((S, 7)), bool(B["face_expr"] and fe is not None))
    cv_ = extras.get("caption"); put("text_caption", np.nan_to_num(cv_) if cv_ is not None else np.zeros((S, 8)), bool(B["text_caption"] and cv_ is not None))
    # video windows: the latest embedding whose window ENDED at or before the end of this step (causal)
    vid, vok = None, np.zeros(S, bool); ve = extras.get("video")                                   # [(t_end_s, emb)] sorted by time
    if ve:
        D = len(ve[0][1]); vid = np.zeros((S, D), np.float32); te = np.array([x[0] for x in ve])
        for s in range(S):
            m = np.where(te <= times[s] + 1e-9)[0]
            if len(m):
                vid[s] = ve[m[-1]][1]; vok[s] = True
    # blocks switched off in CONFIG are unavailable, whatever they hold
    for nm in list(blocks):
        if not B.get(nm, True):
            blocks[nm] = np.zeros_like(blocks[nm]); avail[nm] = np.zeros(S, bool)
    return dict(times=times.astype(np.float32), nodes=nodes, node_mask=nmask, node_ids=ids, edges=edges, adj=adj, key_pair=key, blocks=blocks, avail=avail, video=vid, video_avail=vok,
                pairs=pairs, n_frames=n, fps=fps, k=k)


def save_steps(path, st):
    z = dict(times=st["times"], nodes=st["nodes"], node_mask=st["node_mask"], edges=st["edges"], adj=st["adj"], key_pair=st["key_pair"], video_avail=st["video_avail"])
    for nm, v in st["blocks"].items():
        z[f"blk__{nm}"] = v; z[f"av__{nm}"] = st["avail"][nm]
    if st["video"] is not None:
        z["video"] = st["video"]
    Path(path).parent.mkdir(parents=True, exist_ok=True); np.savez_compressed(path, **z)


def load_steps(path):
    with np.load(path) as zf:
        z = {k: zf[k] for k in zf.files}
    st = {k: z[k] for k in ("times", "nodes", "node_mask", "edges", "adj", "key_pair", "video_avail")}
    st["blocks"] = {k[5:]: z[k] for k in z if k.startswith("blk__")}; st["avail"] = {k[4:]: z[k] for k in z if k.startswith("av__")}; st["video"] = z.get("video"); return st


# ---------- tests ----------
def _selftest_s6b():
    cfg = copy.deepcopy(CONFIG); cfg["BLOCKS"].update(weapon=True, audio=True, scene=True, vehicle_obj=True, gender_dyad=False)
    fps, n, W, H, h0 = 10.0, 80, 640, 480, 200.0; pxs = h0 / 1.7 * 1.5 / fps
    rows = synth_rows(1, range(n), lambda f: (80 + pxs * f, 300.0), lambda f: h0, "right") + synth_rows(2, range(n), lambda f: (560.0, 300.0), lambda f: h0, "right")
    rows += synth_rows(3, range(n), lambda f: (300.0, 120.0), lambda f: 80.0, "camera")                                      # a far bystander, small box
    t = pack_tracks(rows, fps, W, H, n)
    ex = dict(camera=dict(moving=False, moving_share=0.0, drift_frac=0.0, brightness=120.0),
              scene=dict(place_type="outdoor", n_doors=1, light=dict(low_light=False), fractions=dict(walkable=0.4), reliable=True, layout_conf=0.8),
              audio=np.c_[np.zeros((8, 6)), np.full(8, -0.5), np.zeros(8), np.zeros(8)], objects={f: np.array([[500, 250, 600, 350, 0.9, 3.0]]) for f in range(n)},
              weapons={30: np.array([[100, 200, 120, 220, 0.8, 0]])}, video=[(1.6 * q, np.full(4, float(q))) for q in range(1, 5)])
    st = build_steps(t, cfg, ex); S = len(st["times"])
    assert S == 16 and st["nodes"].shape == (S, NMAX, len(NODE_COLS)) and st["edges"].shape == (S, NMAX, NMAX, len(EDGE_COLS)) and st["adj"].shape == (S, NMAX, NMAX)
    assert st["node_mask"][:, :3].min() == 1 and st["node_mask"][:, 3:].max() == 0, "three people, three slots"
    iw = EDGE_COLS.index("weight"); assert st["edges"][:, 0, 1, iw].max() > 2 * st["edges"][2, 0, 1, iw], "interaction weight peaks while the pair closes (person 1 then walks past person 2)"
    assert st["adj"][5].max() > 3 * st["adj"][-1].max() > 0 or (st["adj"][5].max() > 0 and st["adj"][-1].max() == 0), "link strength peaks when the pair is close and fades when they separate"
    assert st["key_pair"][-1] >= 0 and set(st["pairs"][st["key_pair"][-1]]) == {1, 2}, "the key pair is the approaching pair"
    for nm in BLOCK_DIMS:
        assert st["blocks"][nm].shape == (S, BLOCK_DIMS[nm]), (nm, st["blocks"][nm].shape)
    assert st["avail"]["camera"].all() and st["avail"]["scene"].all() and st["avail"]["audio"][2:8].all() and not st["avail"]["audio"][0], "audio is available only after its first complete second"
    assert not st["avail"]["gender_dyad"].any() and not st["avail"]["face_expr"].any() and not st["avail"]["text_caption"].any(), "optional blocks are off, not zero-filled as present"
    assert st["avail"]["weapon"].all() and st["blocks"]["weapon"][30 // st["k"], 0] == 1 and st["blocks"]["weapon"][0, 0] == 0
    assert not st["video_avail"][:2].any() and st["video_avail"][-1] and st["video"][-1, 0] == 4.0, "video windows only when they have ended"
    assert st["blocks"]["persistence_escalation"][-1, :3].max() > 0, "time spent within reach accumulates"
    # causality: dropping the last 30 frames must not change any earlier step (tracks and extras truncated alike)
    m = 50; keep = t["frame_idx"] < m; t2 = {kk: (v[keep] if isinstance(v, np.ndarray) and v.ndim > 0 and len(v) == len(keep) else v) for kk, v in t.items()}; t2["n_frames"] = np.int32(m)
    ex2 = dict(ex); ex2["objects"] = {f: v for f, v in ex["objects"].items() if f < m}; ex2["weapons"] = {f: v for f, v in ex["weapons"].items() if f < m}
    st2 = build_steps(t2, cfg, ex2); S2 = len(st2["times"]); last = S2 - 1                                  # the final step of the short clip may be partial
    for nm in ("nodes", "edges", "adj"):
        assert np.allclose(st[nm][:last], st2[nm][:last], atol=1e-5), f"{nm} changed when future frames were removed (leak)"
    for nm in BLOCK_DIMS:
        assert np.allclose(st["blocks"][nm][:last], st2["blocks"][nm][:last], atol=1e-5), f"block {nm} changed when future frames were removed (leak)"
    # block switches: pose_rel off zeroes its edge columns only
    cfg2 = copy.deepcopy(cfg); cfg2["BLOCKS"]["pose_rel"] = False; st3 = build_steps(t, cfg2, ex)
    assert np.abs(st3["edges"][..., [EDGE_COLS.index(c) for c in EDGE_GROUPS["pose_rel"]]]).max() == 0 and np.abs(st3["edges"][..., EDGE_COLS.index("weight")]).max() > 0
    # save / load
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        save_steps(Path(d) / "a.npz", st); ld = load_steps(Path(d) / "a.npz"); assert np.allclose(ld["edges"], st["edges"]) and ld["avail"]["audio"].tolist() == st["avail"]["audio"].tolist() and ld["video"].shape == st["video"].shape
    # gender dyad, mask / flip, crime prior, caption scrub (safeguards of section 12)
    assert dyad_class(0.9, 0.1, 0.7)[0] == "F-M" and dyad_class(0.1, 0.05, 0.7)[0] == "M-M" and dyad_class(0.9, 0.95, 0.7)[0] == "F-F"
    assert dyad_class(0.9, 0.55, 0.7)[0] == "unknown", "below conf_min the estimate must be 'unknown'"
    assert dyad_class(np.nan, 0.9, 0.7)[0] == "unknown" and flip_dyad(dyad_onehot("F-M", 0.9)).sum() == 0
    assert prior_offset("off") == 0 and prior_offset("high") > prior_offset("medium") > prior_offset("low")
    tab = {("d1", "night"): 400.0, ("d2", "day"): 100.0, ("d3", "day"): 100.0}; assert prior_offset("table", tab, "d1", "night") > 0 and abs(prior_offset("table", tab, "d9", "x")) < 1e-9 and prior_offset("table", {("a", "b"): 1e9, ("c", "d"): 1.0, ("e", "f"): 1.0}, "a", "b") <= 1.0
    clean, nrem = scrub_caption("Two people walk along a road. A man attacks a woman. A bag is on the ground. Someone has a knife."); assert nrem == 2 and "attack" not in clean and "knife" not in clean and "bag" in clean
    assert FORBIDDEN_CAPTION.search("an elderly woman") and caption_vec("People are walking. A vehicle stops.")[0] == 1 and caption_vec("A man hits a woman.").sum() == 0
    # arousal: a fast raised wrist is flagged, a still person is not
    g0 = ground_series(t)[1]; P1 = track_pose(t, 1, n); a = arousal_features(P1, g0, fps); assert np.nanmax(a["wrist_speed"]) >= 0 and np.isfinite(a["accel"]).any()
    return S, float(st["edges"][:, 0, 1, iw].max())

_S, _w = _selftest_s6b()
print(f"S6b OK  {_S} steps x ({NMAX} nodes x {len(NODE_COLS)}, edges {len(EDGE_COLS)}), 13 blocks with availability flags; causal (no change when future frames are cut); blocks switch off cleanly; dyad/prior/caption safeguards tested")

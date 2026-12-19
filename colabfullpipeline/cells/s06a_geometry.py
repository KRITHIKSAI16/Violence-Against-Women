# %% [markdown]
# ## S6a. Feature engineering, part 1: geometry (ported from `src/context/`)
#
# **BEFORE RUNNING THIS CELL: NOTHING TO CHANGE.**
# *Why:* the proposal's interaction graph needs people in metres, who faces whom, who reaches / touches, who follows whom, and a camera that is
# known to be still or moving. These functions are copied from the repo (ground plane, camera motion, pose relations, lagged-path following) and
# re-tested here with the same kind of synthetic worlds (approach from behind vs frontal, following vs side by side, contact, cropped boxes).
# They run at `PERCEPTION_FPS`, so every duration in seconds is converted with the cached track's own fps.
# Added here: Algorithm 2 (DAIR), the depth-corrected pair distance and the thresholded edge weight.

# %%
CTX = dict(person_height_m=1.7, fov_deg=60.0, smooth_s=0.5, vel_s=0.5, gap_fill_s=0.3, follow_window_s=4.0, follow_lag_min_s=0.5, follow_lag_max_s=6.0,
           follow_max_path_dev_m=1.0, follow_rel_dev=0.6, follow_min_leader_path_m=2.0, follow_max_sep_m=10.0, contact_wrist_m=0.25, contact_max_ground_m=1.2,
           facing_toward_deg=60.0, facing_away_deg=120.0, min_ground_conf=0.8, camera_move_frac=0.002, camera_moving_share=0.30, night_brightness=70,
           approach_closing_ms=0.3, approach_max_d_m=4.0, approach_min_speed_ms=0.5)
HALL_ZONES = [(0.46, "intimate"), (1.2, "personal"), (3.7, "social"), (7.6, "public")]


# ---------- small helpers (gate.py in the repo) ----------
def _fill_gaps(x, max_gap):
    valid = np.where(~np.isnan(x[:, 0]))[0]
    for a, b in zip(valid[:-1], valid[1:]):
        gap = b - a - 1
        if 0 < gap <= max_gap:
            for c in range(x.shape[1]):
                x[a + 1:b, c] = np.interp(np.arange(a + 1, b), [a, b], [x[a, c], x[b, c]])


def _trailing_mean(x, w):
    out = np.full_like(x, np.nan)
    for t in np.where(~np.isnan(x[:, 0]))[0]:
        out[t] = np.nanmean(x[max(0, t - w + 1):t + 1], axis=0)
    return out


def runs_of(mask, min_len):
    """Inclusive (start, end) index pairs of True runs at least min_len long."""
    out, start = [], None
    for t, v in enumerate(np.append(np.asarray(mask, bool), False)):
        if v and start is None:
            start = t
        elif not v and start is not None:
            if t - start >= min_len:
                out.append((start, t - 1))
            start = None
    return out


# ---------- camera motion (src/context/camera.py), on perception frames ----------
def _small(frame, scale):
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else g


def _mask(shape, boxes, scale, pad=0.15):
    m = np.full(shape, 255, np.uint8)
    for x1, y1, x2, y2 in boxes:
        w, h = x2 - x1, y2 - y1
        a, b, c, d = int((x1 - pad * w) * scale), int((y1 - pad * h) * scale), int((x2 + pad * w) * scale), int((y2 + pad * h) * scale)
        m[max(b, 0):max(d, 0), max(a, 0):max(c, 0)] = 0
    return m


def estimate_camera(video_path, k=3, boxes_by_frame=None, max_side=320, cuts=None):
    """Per perception frame (every k-th video frame): similarity transform to the previous one (sparse LK flow + RANSAC, person boxes masked out), cumulative
    transform T to the first frame of the shot, brightness, sharpness. `cuts` = perception-frame indices where a shot starts (identity there)."""
    boxes_by_frame = boxes_by_frame or {}; cuts = set(cuts or []) - {0}
    cap = cv2.VideoCapture(str(video_path)); ok, frame = cap.read()
    if not ok:
        cap.release(); raise ValueError(f"cannot read {video_path}")
    h0, w0 = frame.shape[:2]; scale = min(1.0, max_side / max(h0, w0)); prev = _small(frame, scale)
    ms, good, lum, sharp = [np.eye(3)], [True], [float(prev.mean())], [float(cv2.Laplacian(prev, cv2.CV_64F).var())]
    f_in, t = 0, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        f_in += 1
        if f_in % k:
            continue
        t += 1; cur = _small(frame, scale); M = np.eye(3); g = False
        pts = None if t in cuts else cv2.goodFeaturesToTrack(prev, maxCorners=200, qualityLevel=0.01, minDistance=7, mask=_mask(prev.shape, boxes_by_frame.get(t - 1, []), scale))
        if pts is not None and len(pts) >= 10:
            nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev, cur, pts, None); sel = st.ravel() == 1
            if sel.sum() >= 10:
                A, inl = cv2.estimateAffinePartial2D(pts[sel], nxt[sel], method=cv2.RANSAC, ransacReprojThreshold=1.5)
                if A is not None and inl is not None and inl.sum() >= 8:
                    M = np.vstack([A, [0, 0, 1]]); M[:2, 2] /= scale; g = True
        ms.append(M); good.append(g); lum.append(float(cur.mean())); sharp.append(float(cv2.Laplacian(cur, cv2.CV_64F).var())); prev = cur
    cap.release()
    ms = np.array(ms); T = np.empty_like(ms); T[0] = np.eye(3)
    for i in range(1, len(ms)):
        T[i] = np.eye(3) if i in cuts else T[i - 1] @ np.linalg.inv(ms[i])
    return {"M": ms, "T": T, "ok": np.array(good), "size": (w0, h0), "brightness": float(np.mean(lum)), "sharpness": float(np.median(sharp)), "cuts": sorted(cuts)}


def summarize_camera(cam, cfg=CTX):
    w, h = cam["size"]; side = float(max(w, h)); cuts = set(cam.get("cuts", []))
    steps = np.linalg.norm(cam["M"][1:, :2, 2], axis=1) / side if len(cam["M"]) > 1 else np.zeros(1)
    keep = np.array([(i + 1) not in cuts for i in range(len(steps))], bool) if len(steps) else np.ones(0, bool)
    tr = steps[keep] if keep.any() else np.zeros(1)
    drift = float(max(np.linalg.norm(T[:2, 2]) for T in cam["T"]) / side)
    share = float((tr > cfg["camera_move_frac"]).mean()) if len(tr) else 0.0
    return {"moving": bool(share > cfg["camera_moving_share"] or drift > 0.15), "moving_share": round(share, 3), "drift_frac": round(drift, 3),
            "brightness": round(cam["brightness"], 1), "night": bool(cam["brightness"] < cfg["night_brightness"]), "sharpness": round(cam["sharpness"], 1),
            "flow_ok_frac": round(float(cam["ok"].mean()), 3)}


def compensate(T, frames, xy):
    if T is None:
        return np.asarray(xy, float)
    frames = np.minimum(np.asarray(frames, int), len(T) - 1); p = np.c_[np.asarray(xy, float), np.ones(len(frames))]
    return np.einsum("nij,nj->ni", T[frames], p)[:, :2]


# ---------- ground plane in metres (src/context/ground.py) ----------
def focal_px(width, fov_deg):
    return (width / 2.0) / math.tan(math.radians(fov_deg) / 2.0)


def zone_index(d_m):
    """0 intimate .. 3 public, 4 far; -1 unknown (Hall's proxemic zones)."""
    d = np.asarray(d_m, float); out = np.full(d.shape, 4)
    for k in range(len(HALL_ZONES) - 1, -1, -1):
        out = np.where(d < HALL_ZONES[k][0], k, out)
    return np.where(np.isnan(d), -1, out)


def standing_confidence(bbox, width, height, margin=3):
    """1.0 for an upright, uncropped box; 0.3 otherwise (sitting, cut by the frame edge, odd aspect): box height is the depth cue, so these are unreliable."""
    x1, y1, x2, y2 = bbox; w, h = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    cropped = y1 <= margin or y2 >= height - margin or x1 <= margin or x2 >= width - margin
    return 1.0 if (h / w >= 1.6 and not cropped) else 0.3


def ground_series(t, cfg=CTX, cam_T=None, tids=None):
    """{tid: {"X","Z","h","cx","cy","conf"}} smoothed arrays over all n frames (NaN where absent). X, Z metres; h box height px; conf in {0.3, 1}."""
    fps = float(t["fps"]); n = int(t["n_frames"]); W, H = float(t["width"]), float(t["height"]); f = focal_px(W, cfg["fov_deg"]); hm = cfg["person_height_m"]
    gap = max(1, round(cfg["gap_fill_s"] * fps)); win = max(1, round(cfg["smooth_s"] * fps)); out = {}
    for tid in (sorted(set(t["track_id"].tolist())) if tids is None else tids):
        k = np.where(t["track_id"] == tid)[0]; fr = t["frame_idx"][k]; b = t["bbox"][k]
        cx, cy = (b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2; h = np.maximum(b[:, 3] - b[:, 1], 1.0)
        cc = compensate(cam_T, fr, np.c_[cx, cy]); conf = np.array([standing_confidence(bb, W, H) for bb in b])
        P = np.full((n, 6), np.nan); P[fr] = np.c_[(cc[:, 0] - W / 2.0) * hm / h, f * hm / h, h, cc[:, 0], cc[:, 1], conf]
        _fill_gaps(P, gap); S = _trailing_mean(P, win)
        out[tid] = {"X": S[:, 0], "Z": S[:, 1], "h": S[:, 2], "cx": S[:, 3], "cy": S[:, 4], "conf": S[:, 5]}
    return out


def speed_ms(g, fps, vel_s):
    L = max(1, round(vel_s * fps))
    dx = g["X"] - np.r_[[np.nan] * L, g["X"][:-L]]; dz = g["Z"] - np.r_[[np.nan] * L, g["Z"][:-L]]
    return np.hypot(dx, dz) / (L / fps)


def heading(g, fps, vel_s):
    """Unit direction of motion (X, Z) over a trailing window; NaN when standing still."""
    L = max(1, round(vel_s * fps))
    dx = g["X"] - np.r_[[np.nan] * L, g["X"][:-L]]; dz = g["Z"] - np.r_[[np.nan] * L, g["Z"][:-L]]; n = np.hypot(dx, dz)
    with np.errstate(all="ignore"):
        return np.where(n[:, None] > 0.05, np.stack([dx, dz], 1) / n[:, None], np.nan)


# ---------- pose relations (src/context/pose_features.py) ----------
NOSE, LEYE, REYE, LEAR, REAR, LSHO, RSHO, LELB, RELB, LWRI, RWRI, LHIP, RHIP, LKNE, RKNE, LANK, RANK = range(17)
SHOULDER_W, KCONF = 0.23, 0.4


def _unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.where(n > 1e-9, v / np.maximum(n, 1e-9), np.nan)


def body_facing(kp, hb):
    """kp (N,17,3), hb (N,) box heights -> (vec (N,2) [fx, fz], conf). Facing the camera = (0,-1), away = (0,+1); sideways from the nose offset."""
    c = kp[:, :, 2]; ok = (c[:, LSHO] > KCONF) & (c[:, RSHO] > KCONF)
    s = np.clip((kp[:, LSHO, 0] - kp[:, RSHO, 0]) / (SHOULDER_W * hb), -1.0, 1.0); mid = (kp[:, LSHO, 0] + kp[:, RSHO, 0]) / 2; off = kp[:, NOSE, 0] - mid
    sx = np.where((c[:, NOSE] > KCONF) & (np.abs(off) > 0.02 * hb), np.sign(off), 0.0)
    vec = np.stack([sx * np.sqrt(1 - s ** 2), -s], axis=1); conf = np.where(ok, np.where((np.abs(s) > 0.35) | (sx != 0), 0.8, 0.5), 0.0); vec[~ok] = np.nan
    return vec, conf


def head_facing(kp, hb):
    c = kp[:, :, 2]
    front = (c[:, NOSE] > 0.5) & (c[:, LEYE] > 0.5) & (c[:, REYE] > 0.5)
    back = (c[:, NOSE] < 0.3) & (c[:, LEYE] < 0.3) & (c[:, REYE] < 0.3) & ((c[:, LEAR] > KCONF) | (c[:, REAR] > KCONF))
    side = ~front & ~back & ((c[:, NOSE] > KCONF) | (c[:, LEAR] > KCONF) | (c[:, REAR] > KCONF))
    hs = np.where(front, 0.9, np.where(back, -0.9, 0.0)); mid = (kp[:, LSHO, 0] + kp[:, RSHO, 0]) / 2; off = kp[:, NOSE, 0] - mid
    hx = np.where((c[:, NOSE] > KCONF) & ~front & (np.abs(off) > 0.02 * hb), np.sign(off), 0.0)
    vec = np.stack([hx * np.sqrt(1 - hs ** 2), -hs], axis=1); conf = np.where(front | back, 0.8, np.where(side, 0.4, 0.0)); vec[conf == 0] = np.nan
    return vec, conf


def angle_deg(vec, direction):
    a, b = _unit(vec), _unit(direction)
    return np.degrees(np.arccos(np.clip((a * b).sum(axis=1), -1.0, 1.0)))


def track_pose(t, tid, n):
    """Per-frame pose arrays of one track over n frames (NaN where absent)."""
    k = np.where(t["track_id"] == tid)[0]; fr = t["frame_idx"][k]; kp = t["kpts"][k]; hb = np.maximum(t["bbox"][k][:, 3] - t["bbox"][k][:, 1], 1.0)
    bv, bc = body_facing(kp, hb); hv, hc = head_facing(kp, hb)
    def put(a, shape, fill=np.nan):
        o = np.full((n,) + shape, fill); o[fr] = a; return o
    def pts(idx):
        p = kp[:, idx, :2].copy(); p[kp[:, idx, 2] < KCONF] = np.nan; return p
    return {"body": put(bv, (2,)), "body_conf": put(bc, (), 0.0), "head": put(hv, (2,)), "head_conf": put(hc, (), 0.0),
            "wrist": put(np.stack([pts(LWRI), pts(RWRI)], 1), (2, 2)), "torso": put(np.stack([pts(LSHO), pts(RSHO), pts(LHIP), pts(RHIP)], 1), (4, 2)),
            "shoulder": put(np.stack([pts(LSHO), pts(RSHO)], 1), (2, 2)), "ankle": put(np.stack([pts(LANK), pts(RANK)], 1), (2, 2)), "hip": put(np.stack([pts(LHIP), pts(RHIP)], 1), (2, 2)),
            "hpx": put(hb, ())}


def _min_dist_px(a, b):
    d = np.linalg.norm(a[:, :, None, :] - b[:, None, :, :], axis=-1).reshape(len(a), -1)
    with np.errstate(all="ignore"):
        m = np.nanmin(np.where(np.isnan(d), np.inf, d), axis=1)
    return np.where(np.isinf(m), np.nan, m)


def contact_features(pi, pj, hm, vel_frames, fps):
    """Wrist-to-torso distance (m) between the two people and the speed (m/s) of a wrist toward the other's torso."""
    h = (pi["hpx"] + pj["hpx"]) / 2; scale = hm / h
    out = {"wrist_torso_m": np.fmin(_min_dist_px(pi["wrist"], pj["torso"]), _min_dist_px(pj["wrist"], pi["torso"])) * scale}
    def reach(pa, pb):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            tc = np.nanmean(pb["torso"], axis=1) if np.isfinite(pb["torso"]).any() else np.full((len(h), 2), np.nan)
        best = np.full(len(h), np.nan)
        for w in (0, 1):
            wr = pa["wrist"][:, w, :]; prev = np.vstack([np.full((vel_frames, 2), np.nan), wr[:-vel_frames]]); v = (wr - prev) / (vel_frames / fps)
            to = tc - wr; u = to / np.maximum(np.linalg.norm(to, axis=1, keepdims=True), 1e-9)
            toward = np.where(np.linalg.norm(to, axis=1) * scale < 1.0, (v * u).sum(axis=1) * scale, np.nan); best = np.fmax(best, toward)
        return best
    with np.errstate(all="ignore"):
        out["reach_i_to_j_ms"] = reach(pi, pj); out["reach_j_to_i_ms"] = reach(pj, pi)
    return out


# ---------- following (src/context/follow.py) ----------
def rolling_mean(x, w, min_valid=0.6):
    valid = ~np.isnan(x); cs = np.concatenate([[0.0], np.cumsum(np.where(valid, x, 0.0))]); cn = np.concatenate([[0], np.cumsum(valid)])
    idx = np.arange(len(x)); lo = np.maximum(idx + 1 - w, 0); n = cn[idx + 1] - cn[lo]
    with np.errstate(all="ignore"):
        m = (cs[idx + 1] - cs[lo]) / n
    return np.where(n >= min_valid * np.minimum(w, idx + 1), m, np.nan)


def _path_length(P, w):
    step = np.linalg.norm(np.diff(P, axis=0, prepend=P[:1]), axis=1); step = np.where(np.isnan(step), 0.0, step); cs = np.cumsum(step); idx = np.arange(len(P))
    return cs - cs[np.maximum(idx - w, 0)]


def follow_scores(a, b, fps, cfg=CTX):
    """Does `a` follow `b`? a, b (n,2) ground trajectories. The follower retraces the leader's path with an unknown lag, is closer to that old path than to the
    leader now, and both really walk. Returns follow (bool), lag_s, dev_m, sep_m."""
    n = len(a); W = max(2, round(cfg["follow_window_s"] * fps))
    lags = np.arange(max(1, round(cfg["follow_lag_min_s"] * fps)), round(cfg["follow_lag_max_s"] * fps) + 1, max(1, round(0.25 * fps)))
    sep = rolling_mean(np.linalg.norm(a - b, axis=1), W); best_dev = np.full(n, np.inf); best_lag = np.zeros(n, int)
    for L in lags:
        if L >= n:
            continue
        shifted = np.vstack([np.full((L, 2), np.nan), b[:-L]]); dev = rolling_mean(np.linalg.norm(a - shifted, axis=1), W)
        better = np.nan_to_num(dev, nan=np.inf) < best_dev; best_dev = np.where(better, np.nan_to_num(dev, nan=np.inf), best_dev); best_lag = np.where(better, L, best_lag)
    best_dev = np.where(np.isinf(best_dev), np.nan, best_dev); lp, fp = _path_length(b, W), _path_length(a, W)
    with np.errstate(invalid="ignore"):
        fol = ((best_dev <= cfg["follow_max_path_dev_m"]) & (best_dev <= cfg["follow_rel_dev"] * sep) & (lp >= cfg["follow_min_leader_path_m"]) & (fp >= 1.0) & (sep <= cfg["follow_max_sep_m"]))
    return {"follow": np.nan_to_num(fol, nan=0).astype(bool), "lag_s": best_lag / fps, "dev_m": best_dev, "sep_m": sep}


# ---------- Algorithm 2 (DAIR): depth-aware interaction distance and edge weight ----------
def depth_series(depth_keyframes, n, i_key="depth"):
    """Linear interpolation of a relative-depth value known at a few gated frames: depth_keyframes {frame: value}. NaN outside [first, last]."""
    if not depth_keyframes:
        return np.full(n, np.nan)
    fr = np.array(sorted(depth_keyframes)); v = np.array([depth_keyframes[f] for f in fr]); out = np.full(n, np.nan)
    ok = (np.arange(n) >= fr[0]) & (np.arange(n) <= fr[-1]); out[ok] = np.interp(np.arange(n)[ok], fr, v)
    return out


def dair_distance(d_m, depth_i, depth_j, mode, m_per_unit):
    """'2d': the ground-plane distance. '3d': add the depth gap (relative depth * m_per_unit, an assumption) as a third axis, so people who overlap in the
    image but sit at different depths are NOT close. Falls back to 2d where depth is unknown. Returns (d3, used_depth bool array)."""
    if mode == "2d":
        return d_m.copy(), np.zeros(len(d_m), bool)
    dz = (depth_i - depth_j) * m_per_unit; ok = ~np.isnan(dz)
    return np.where(ok, np.hypot(d_m, np.nan_to_num(dz)), d_m), ok


def edge_weight(d3, closing_ms, blocking, p=ALG1):
    """w'_ij = w1/d3D + w2*v + w3*b with the Algorithm 1 weights re-applied on the corrected distance (d floored)."""
    return p["w1"] / np.maximum(d3, 0.3) + p["w2"] * np.nan_to_num(closing_ms) + p["w3"] * blocking


def pair_features(t, i, j, G, P, cfg=CTX, depth_i=None, depth_j=None, dair=None):
    """All per-frame pair arrays for people i, j (the repo's `_pairs.npz` keys, plus the DAIR distance). NaN where not co-tracked."""
    fps = float(t["fps"]); n = int(t["n_frames"]); gi, gj = G[i], G[j]; hm = cfg["person_height_m"]; dair = dair or dict(mode="2d", depth_m_per_unit=8.0)
    d = np.hypot(gi["X"] - gj["X"], gi["Z"] - gj["Z"]); vf = max(1, round(cfg["vel_s"] * fps))
    closing = (np.r_[[np.nan] * vf, d[:-vf]] - d) / (vf / fps)
    si, sj = speed_ms(gi, fps, cfg["vel_s"]), speed_ms(gj, fps, cfg["vel_s"])
    good = (gi["conf"] >= cfg["min_ground_conf"]) & (gj["conf"] >= cfg["min_ground_conf"])         # speeds only for upright, uncropped people
    si, sj, closing = np.where(good, si, np.nan), np.where(good, sj, np.nan), np.where(good, closing, np.nan)
    ij = np.stack([gj["X"] - gi["X"], gj["Z"] - gi["Z"]], 1)                                         # direction i -> j on the ground
    ang_i = angle_deg(P[i]["body"], ij); ang_j = angle_deg(P[j]["body"], -ij)                         # 0 deg = faces the other
    head_i = angle_deg(P[i]["head"], ij); head_j = angle_deg(P[j]["head"], -ij)
    ct = contact_features(P[i], P[j], hm, vf, fps)
    contact = (ct["wrist_torso_m"] <= cfg["contact_wrist_m"]) & (d <= cfg["contact_max_ground_m"])
    hi, hj = heading(gi, fps, cfg["vel_s"]), heading(gj, fps, cfg["vel_s"])
    toward_i = (hi * ij).sum(1) / np.maximum(np.linalg.norm(ij, axis=1), 1e-9); toward_j = (hj * -ij).sum(1) / np.maximum(np.linalg.norm(ij, axis=1), 1e-9)
    with np.errstate(invalid="ignore"):
        # i approaches j from behind: closing, i moves toward j, and j's body faces AWAY from i (angle j-facing vs direction j->i beyond facing_away_deg)
        def behind(approacher_toward, speed, ang_target_to_approacher, bconf_target):
            return ((closing > cfg["approach_closing_ms"]) & (d < cfg["approach_max_d_m"]) & (speed > cfg["approach_min_speed_ms"]) & (approacher_toward > 0.5)
                    & (ang_target_to_approacher > cfg["facing_away_deg"]) & (bconf_target > 0))
        ab_ij = behind(toward_i, si, ang_j, P[j]["body_conf"]); ab_ji = behind(toward_j, sj, ang_i, P[i]["body_conf"])
        looking_back_i = (head_i < 60) & (ang_i > cfg["facing_away_deg"]) & (si > 0.3); looking_back_j = (head_j < 60) & (ang_j > cfg["facing_away_deg"]) & (sj > 0.3)
        mutual = (ang_i < cfg["facing_toward_deg"]) & (ang_j < cfg["facing_toward_deg"]) & (d < 3.7)
    Xi, Xj = np.stack([gi["X"], gi["Z"]], 1), np.stack([gj["X"], gj["Z"]], 1)
    f_ij, f_ji = follow_scores(Xi, Xj, fps, cfg), follow_scores(Xj, Xi, fps, cfg)
    di = depth_i if depth_i is not None else np.full(n, np.nan); dj = depth_j if depth_j is not None else np.full(n, np.nan)
    d3, used = dair_distance(d, di, dj, dair["mode"], dair["depth_m_per_unit"])
    return {"dist_m": d, "dist3d_m": d3, "depth_used": used, "closing_ms": closing, "zone": zone_index(d), "speed_i": si, "speed_j": sj, "ang_i_to_j": ang_i, "ang_j_to_i": ang_j,
            "head_ang_i": head_i, "head_ang_j": head_j, "toward_i": toward_i, "toward_j": toward_j, **ct, "contact": contact, "approach_behind_i_j": ab_ij, "approach_behind_j_i": ab_ji,
            "looking_back_i": looking_back_i, "looking_back_j": looking_back_j, "mutual_facing": mutual, "follow_i_j": f_ij["follow"], "follow_j_i": f_ji["follow"],
            "lag_i_j": f_ij["lag_s"], "lag_j_i": f_ji["lag_s"], "dev_i_j": f_ij["dev_m"], "dev_j_i": f_ji["dev_m"], "ground_conf": np.minimum(gi["conf"], gj["conf"])}


# ---------- synthetic worlds for the tests ----------
def synth_kpts(cx, cy, h, facing, n_arms=None):
    """One person's 17 keypoints. facing: 'camera' | 'away' | 'left' | 'right' (image directions). Arms hang at the sides unless n_arms gives the wrist offset (dx, dy) in px."""
    kp = np.zeros((17, 3)); sw = SHOULDER_W * h; sy = cy - 0.25 * h
    kp[:, 0], kp[:, 1], kp[:, 2] = cx, cy, 0.9
    if facing == "camera":
        kp[LSHO, :2], kp[RSHO, :2] = (cx + sw / 2, sy), (cx - sw / 2, sy); kp[NOSE, :2] = (cx, sy - 0.1 * h); kp[LEYE, 2] = kp[REYE, 2] = 0.9; kp[LEAR, 2] = kp[REAR, 2] = 0.2
    elif facing == "away":
        kp[LSHO, :2], kp[RSHO, :2] = (cx - sw / 2, sy), (cx + sw / 2, sy); kp[NOSE, 2] = kp[LEYE, 2] = kp[REYE, 2] = 0.05; kp[LEAR, 2] = kp[REAR, 2] = 0.9
    else:
        s = 1.0 if facing == "right" else -1.0
        kp[LSHO, :2], kp[RSHO, :2] = (cx + 0.01 * h, sy), (cx - 0.01 * h, sy); kp[NOSE, :2] = (cx + s * 0.06 * h, sy - 0.1 * h); kp[NOSE, 2] = 0.9; kp[LEYE, 2] = 0.4; kp[REYE, 2] = 0.1; kp[LEAR, 2] = 0.6; kp[REAR, 2] = 0.3
    kp[LHIP, :2], kp[RHIP, :2] = (cx + sw / 3, cy + 0.05 * h), (cx - sw / 3, cy + 0.05 * h)
    kp[LANK, :2], kp[RANK, :2] = (cx + sw / 3, cy + 0.5 * h), (cx - sw / 3, cy + 0.5 * h)
    off = n_arms if n_arms is not None else (0.0, 0.25 * h)
    kp[LWRI, :2] = (cx + sw / 2 + off[0], sy + off[1]); kp[RWRI, :2] = (cx - sw / 2 + off[0], sy + off[1])
    return kp


def synth_rows(tid, frames, path_fn, h_fn, facing, arms_fn=None, w=None):
    rows = []
    for f in frames:
        cx, cy = path_fn(f); h = h_fn(f); ww = w or h * 0.35
        bb = np.array([cx - ww / 2, cy - h / 2, cx + ww / 2, cy + h / 2], np.float32)
        rows.append((f, tid, bb, 0.9, synth_kpts(cx, cy, h, facing, arms_fn(f) if arms_fn else None).astype(np.float32)))
    return rows


def _selftest_s6a():
    fps = 10.0; n = 60; W, H = 640, 480; h0 = 200.0
    def world(rows_a, rows_b):
        t = pack_tracks(rows_a + rows_b, fps, W, H, n); G = ground_series(t); P = {i: track_pose(t, i, n) for i in (1, 2)}
        return t, G, P
    # 1. approach from behind vs frontal: i walks right toward j at ~1.5 m/s; j stands facing right (away from i) or left (toward i)
    pxs = h0 / 1.7 * 1.5 / fps                                              # pixels per frame for 1.5 m/s at this depth
    A = lambda f: (80 + pxs * f, 300.0)
    for facing_j, expect_behind in (("right", True), ("left", False)):
        rows_a = synth_rows(1, range(n), A, lambda f: h0, "right"); rows_b = synth_rows(2, range(n), lambda f: (520.0, 300.0), lambda f: h0, facing_j)
        t, G, P = world(rows_a, rows_b); pf = pair_features(t, 1, 2, G, P)
        got = bool(np.nansum(pf["approach_behind_i_j"][20:]) > 0)
        assert got == expect_behind, (facing_j, got, np.nanmax(pf["closing_ms"]))
        assert np.nanmean(pf["closing_ms"][20:50]) > 1.0 and np.nanmean(pf["speed_i"][20:50]) > 1.0
        assert not pf["approach_behind_j_i"][20:].any()
    # 2. following vs side by side (pure trajectories)
    tt = np.arange(200) / fps; leader = np.stack([1.4 * tt, np.zeros_like(tt)], 1)
    fol = follow_scores(np.vstack([np.full((20, 2), np.nan), leader[:-20]]) + 0.0, leader, fps)            # follower retraces the path 2 s later
    side = follow_scores(leader + np.array([0.0, 1.5]), leader, fps)                                         # side by side: aligned and close, nobody follows
    assert fol["follow"][100:].mean() > 0.9 and abs(np.nanmedian(fol["lag_s"][100:]) - 2.0) < 0.6, (fol["follow"][100:].mean(), np.nanmedian(fol["lag_s"][100:]))
    assert side["follow"].mean() < 0.05, side["follow"].mean()
    # 3. contact: j's wrist at i's torso while close; no contact when arms hang
    rows_a = synth_rows(1, range(n), lambda f: (300.0, 300.0), lambda f: h0, "right"); rows_b = synth_rows(2, range(n), lambda f: (380.0, 300.0), lambda f: h0, "left", arms_fn=lambda f: (-0.28 * h0, 0.0))
    t, G, P = world(rows_a, rows_b); pf = pair_features(t, 1, 2, G, P)
    assert pf["contact"][30:].mean() > 0.9 and np.nanmin(pf["wrist_torso_m"]) <= 0.25, np.nanmin(pf["wrist_torso_m"])
    rows_b2 = synth_rows(2, range(n), lambda f: (380.0, 300.0), lambda f: h0, "left"); t, G, P = world(rows_a, rows_b2); pf2 = pair_features(t, 1, 2, G, P)
    assert pf2["contact"].mean() < 0.1 and pf["mutual_facing"][30:].mean() > 0.5
    # 4. cropped boxes get low confidence and produce no speed / closing (the repo's 'fake running away' bug)
    rows_c = synth_rows(1, range(n), lambda f: (100.0, 380.0), lambda f: 200.0 + 4 * f, "right"); rows_d = synth_rows(2, range(n), lambda f: (400.0, 300.0), lambda f: h0, "left")
    t, G, P = world(rows_c, rows_d)
    assert (G[1]["conf"][40:] < 0.8).all(), "box cut by the frame bottom is unreliable"
    pf = pair_features(t, 1, 2, G, P); assert np.isnan(pf["speed_i"][40:]).all() and np.isnan(pf["closing_ms"][40:]).all()
    # 5. ground plane: a person twice as far (half the box height) is twice as deep; 2 m apart laterally -> 2 m
    rows_e = synth_rows(1, range(n), lambda f: (220.0, 300.0), lambda f: 200.0, "camera"); rows_f = synth_rows(2, range(n), lambda f: (220.0 + 200.0 / 1.7 * 2.0, 300.0), lambda f: 200.0, "camera")
    t, G, P = world(rows_e, rows_f); assert abs(np.nanmedian(pair_features(t, 1, 2, G, P)["dist_m"]) - 2.0) < 0.05
    assert abs(G[1]["Z"][30] - focal_px(W, 60) * 1.7 / 200.0) < 1e-6
    # 6. DAIR: same image position but different depth is not close; unknown depth falls back to 2d; 2d mode ignores depth
    d = np.full(10, 0.5); di, dj = np.full(10, 0.9), np.full(10, 0.1)
    d3, used = dair_distance(d, di, dj, "3d", 8.0); assert d3[0] > 6.0 and used.all()
    d3b, usedb = dair_distance(d, np.full(10, np.nan), dj, "3d", 8.0); assert (d3b == d).all() and not usedb.any()
    assert (dair_distance(d, di, dj, "2d", 8.0)[0] == d).all()
    assert edge_weight(np.array([1.0]), np.array([1.0]), np.array([0]))[0] > edge_weight(np.array([5.0]), np.array([1.0]), np.array([0]))[0]
    ds = depth_series({10: 0.2, 30: 0.6}, 50); assert np.isnan(ds[5]) and abs(ds[20] - 0.4) < 1e-9 and np.isnan(ds[40])
    # 7. camera: a panning synthetic video is detected as moving, a static one is not
    import tempfile
    rng = np.random.RandomState(0); tex = (rng.rand(300, 700) * 255).astype(np.uint8); tex = cv2.GaussianBlur(tex, (0, 0), 2); tex = cv2.normalize(tex, None, 0, 255, cv2.NORM_MINMAX)
    with tempfile.TemporaryDirectory() as dd:
        for name, shift in (("pan", 6), ("still", 0)):
            wr = cv2.VideoWriter(str(Path(dd) / f"{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 240))
            for f in range(40):
                wr.write(cv2.cvtColor(tex[20:260, shift * f:shift * f + 320], cv2.COLOR_GRAY2BGR))
            wr.release()
        cm = summarize_camera(estimate_camera(Path(dd) / "pan.mp4", k=1)); cs = summarize_camera(estimate_camera(Path(dd) / "still.mp4", k=1))
    assert cm["moving"] and not cs["moving"], (cm, cs)
    return float(np.nanmedian(pf["dist_m"])), cm["drift_frac"]

_dmed, _drift = _selftest_s6a()
print(f"S6a OK  approach-from-behind vs frontal, following (lag 2 s) vs side-by-side, contact, cropped boxes, metres (2.0 m), DAIR depth, camera pan (drift {_drift:.2f}) all behave as in the repo's tests")

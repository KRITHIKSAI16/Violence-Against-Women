# %% [markdown]
# ## 🔴 S5. Perception at the edge: tracks, identity stitching, track table, gate
#
# **BEFORE RUNNING THE REAL TRACKING (S16): RUNTIME MUST BE A T4 GPU (ultralytics downloads `yolov8n-pose.pt`, about 6 MB). THE SELF-TEST BELOW NEEDS NO GPU.**
# *Why:* the camera-side stage. YOLOv8n-pose + ByteTrack give, per 5 fps frame, a track id, a box and 17 keypoints. **Identity stitching** joins a track that broke for a few frames (a person who changes id breaks the per-person memory; count id switches per minute on a few clips and look at them).
# The track table has one row per 0.8 s step and one **slot** per person (a slot keeps one track id while it lives, so a per-person GRU can run along it): `geo` = 57 numbers `[cx, cy, w, h, vx, vy, 34 box-normalised keypoint coordinates, 17 keypoint confidences]`.
# The **gate** is a tiny network (shared MLP per track, mean + max pooling, GRU) that scores each step and each pair; it is trained in S12 to predict where the main model is surprised, never to spot violence (principle 3). Until then a **stand-in gate** (>= 2 tracks in view) is used.
# A segment is passed when the score crosses the threshold, with a 10 s pre-trigger pad, plus a 5% random audit sample of everything else. Tracks travel with the clip, so the server never repeats detection.

# %%
GEO_DIM = 57; GATE_IN = 40
TRACK_EMPTY = -1

def track_video_yolo(path, cfg, device=DEVICE):
    """🔴 GPU, not unit-tested. Reads the video at FPS_EDGE (vid_stride), runs YOLOv8n-pose + ByteTrack with the repo's tuned yaml. Returns dense arrays
    dict(box [T,K,4] cx,cy,w,h px; kp [T,K,17,2] px; kpc [T,K,17]; tid [T,K] (-1 empty); fps; width; height)."""
    from ultralytics import YOLO
    import cv2
    fps0, W, H, dur = probe_video(path); stride = max(int(round(fps0 / cfg["FPS_EDGE"])), 1)
    scale = cfg["EDGE_MAX_SIDE"] / max(W, H); imgsz = int(math.ceil(cfg["EDGE_MAX_SIDE"] / 32) * 32)
    yaml_path = cfg["TRACKER_YAML"] if Path(cfg["TRACKER_YAML"]).exists() else "bytetrack.yaml"
    model = YOLO(cfg["POSE_WEIGHTS"]); frames = []
    for r in model.track(source=str(path), stream=True, persist=True, tracker=yaml_path, imgsz=imgsz, conf=0.1, vid_stride=stride, device=device, verbose=False):
        if r.boxes is None or r.boxes.id is None or len(r.boxes) == 0:
            frames.append((np.zeros((0, 4)), np.zeros((0, 17, 2)), np.zeros((0, 17)), np.zeros(0, int))); continue
        frames.append((r.boxes.xywh.cpu().numpy(), r.keypoints.xy.cpu().numpy(), r.keypoints.conf.cpu().numpy() if r.keypoints.conf is not None else np.ones((len(r.boxes), 17)),
                       r.boxes.id.cpu().numpy().astype(int)))
    return dense_from_frames(frames, fps0 / stride, W, H)

def dense_from_frames(frames, fps, W, H):
    """List of (box[n,4], kp[n,17,2], kpc[n,17], ids[n]) per frame -> padded dense dict."""
    K = max([len(f[3]) for f in frames] + [1]); T = len(frames)
    box = np.zeros((T, K, 4), np.float32); kp = np.zeros((T, K, 17, 2), np.float32); kpc = np.zeros((T, K, 17), np.float32); tid = np.full((T, K), TRACK_EMPTY, np.int64)
    for t, (b, k, c, i) in enumerate(frames):
        n = len(i); box[t, :n] = b; kp[t, :n] = k; kpc[t, :n] = c; tid[t, :n] = i
    return dict(box=box, kp=kp, kpc=kpc, tid=tid, fps=float(fps), width=int(W), height=int(H))

def track_video_fake(world, drop=None, switch=None):
    """Tracks from a synthetic world's ground truth. `drop=(frame_a, frame_b, id)` removes a person for those frames, `switch=(frame, old_id, new_id)` renames an id from that frame on."""
    T, N = world["boxes"].shape[:2]; box = world["boxes"].copy(); kp = world["kps"].copy(); tid = world["ids"].copy().astype(np.int64)
    kpc = np.ones((T, N, 17), np.float32)
    if drop: a, b, i = drop; tid[a:b, i] = TRACK_EMPTY
    if switch: f, o, n = switch; tid[f:][tid[f:] == o] = n
    return dict(box=box, kp=kp, kpc=kpc, tid=tid, fps=float(world["fps"]), width=int(world["frames"].shape[2]), height=int(world["frames"].shape[1]))

def stitch_ids(tr, gap_s=2.0, dist_h=1.5):
    """Identity stitching: a track that starts shortly after another ended, close to where it ended (in body heights), is the same person. Returns a copy with merged ids."""
    tid = tr["tid"].copy(); box = tr["box"]; fps = tr["fps"]; T = tid.shape[0]; gap = int(round(gap_s * fps))
    first, last = {}, {}
    for t in range(T):
        for k in range(tid.shape[1]):
            i = tid[t, k]
            if i >= 0:
                first.setdefault(i, (t, k)); last[i] = (t, k)
    remap = {}
    for new in sorted(first, key=lambda i: first[i][0]):
        t0, k0 = first[new]; c0 = box[t0, k0, :2]; h0 = max(box[t0, k0, 3], 1e-3)
        best, bd = None, None
        for old in last:
            if old == new or old in remap.values() and old == new: continue
            t1, k1 = last[old]
            if t1 < t0 and t0 - t1 <= gap and remap.get(old, old) != remap.get(new, new):
                if any(tid[t, :].tolist().count(old) for t in range(t0, min(t0 + 1, T))): continue
                d = np.linalg.norm(box[t1, k1, :2] - c0) / h0
                if d <= dist_h and (bd is None or d < bd): best, bd = old, d
        if best is not None:
            root = remap.get(best, best); remap[new] = root
            last[root] = last[new] if new in last else last[root]
    if remap:
        for t in range(T):
            for k in range(tid.shape[1]):
                if tid[t, k] in remap: tid[t, k] = remap[tid[t, k]]
    out = dict(tr); out["tid"] = tid; return out

def count_id_switches(tid_pred, tid_true):
    """Id switches in `tid_pred` compared with ground-truth ids on the same detections: how often a true person's predicted id changes."""
    sw = 0; cur = {}
    for t in range(tid_pred.shape[0]):
        for k in range(tid_pred.shape[1]):
            a, b = tid_pred[t, k], tid_true[t, k]
            if a < 0 or b < 0: continue
            if b in cur and cur[b] != a: sw += 1
            cur[b] = a
    return sw

def assign_slots(tid, max_people):
    """Greedy interval colouring: each track id keeps one slot while it lives; a freed slot can be reused. Returns slot_of [T,K] (-1 none/dropped) and dropped ids.
    When more than max_people tracks overlap, the shorter-lived tracks are dropped."""
    T, K = tid.shape; ids = [i for i in np.unique(tid) if i >= 0]
    span = {i: (int(np.where((tid == i).any(1))[0][0]), int(np.where((tid == i).any(1))[0][-1]), int((tid == i).any(1).sum())) for i in ids}
    slot_free_at = [-1] * max_people; slot_of_id = {}; dropped = []
    for i in sorted(ids, key=lambda j: (span[j][0], -span[j][2])):
        s0, s1, _ = span[i]; cand = [s for s in range(max_people) if slot_free_at[s] < s0]
        if cand: s = cand[0]; slot_of_id[i] = s; slot_free_at[s] = s1
        else: dropped.append(i)
    slot_of = np.full((T, K), -1, np.int64)
    for t in range(T):
        for k in range(K):
            slot_of[t, k] = slot_of_id.get(tid[t, k], -1) if tid[t, k] >= 0 else -1
    return slot_of, dropped

def build_step_table(tr, cfg, S=None):
    """Track table per step. Returns dict(times [S], geo [S,N,57], pid [S,N] (-1 empty), age [S,N] (steps since first seen), frame_idx [S], slot_frames [T] mapping)."""
    N = cfg["MAX_PEOPLE"]; fps, W, H = tr["fps"], tr["width"], tr["height"]; T = tr["box"].shape[0]
    S = S if S is not None else n_steps(T / fps, cfg); times = step_times(S, cfg)
    fidx = np.clip(np.round(times * fps).astype(int) - 1, 0, T - 1)
    slot_of, _ = assign_slots(tr["tid"], N)
    geo = np.zeros((S, N, GEO_DIM), np.float32); pid = np.full((S, N), TRACK_EMPTY, np.int64); first_seen = {}
    age = np.zeros((S, N), np.float32); prev = {}
    for s, f in enumerate(fidx):
        for k in range(tr["tid"].shape[1]):
            sl = slot_of[f, k]
            if sl < 0: continue
            cx, cy, w, h = tr["box"][f, k]; i = tr["tid"][f, k]
            pid[s, sl] = i; first_seen.setdefault(i, s); age[s, sl] = s - first_seen[i]
            x0, y0 = cx - w / 2, cy - h / 2; kp = (tr["kp"][f, k] - np.array([x0, y0])) / np.array([max(w, 1e-3), max(h, 1e-3)])
            v = np.zeros(2, np.float32)
            if i in prev and prev[i][0] == s - 1: v = (np.array([cx / W, cy / H]) - prev[i][1]) / cfg["STEP_S"]
            geo[s, sl, :6] = [cx / W, cy / H, w / H, h / H, v[0], v[1]]; geo[s, sl, 6:40] = np.clip(kp, -1, 2).reshape(-1); geo[s, sl, 40:] = tr["kpc"][f, k]
            prev[i] = (s, np.array([cx / W, cy / H]))
        prev = {i: p for i, p in prev.items() if p[0] == s}
    return dict(times=times, geo=geo, pid=pid, age=age, frame_idx=fidx, aspect=float(W) / float(H))

def gate_inputs(table):
    """[S,N,40] plain per-track numbers for the gate: centre, height, velocity, 34 keypoint coords, track age (in 10 s units)."""
    g = table["geo"]; return np.concatenate([g[..., [0, 1, 3, 4, 5]], g[..., 6:40], np.minimum(table["age"][..., None], 100) / 12.5], -1).astype(np.float32)

def pair_features(geo, i, j):
    """Relative geometry of person j with respect to i (body-height units): offset (2), height ratio (1), relative velocity (2)."""
    h = np.maximum(geo[..., i, 3], 1e-3)
    return np.stack([(geo[..., j, 0] - geo[..., i, 0]) / h, (geo[..., j, 1] - geo[..., i, 1]) / h, geo[..., j, 3] / h, (geo[..., j, 4] - geo[..., i, 4]) / h, (geo[..., j, 5] - geo[..., i, 5]) / h], -1)

def shortlist_pairs(pid, geo, M, scores=None):
    """Top-M pairs per step as slot indices [S,M,2] (-1 padded). Without gate scores: nearest pairs by centre distance in body heights."""
    S, N = pid.shape; out = np.full((S, M, 2), -1, np.int64)
    iu = np.array([(i, j) for i in range(N) for j in range(i + 1, N)])
    for s in range(S):
        pres = pid[s] >= 0; sc = []
        for i, j in iu:
            if pres[i] and pres[j]:
                if scores is not None: v = -float(scores[s, i, j])
                else: v = float(np.linalg.norm(geo[s, i, :2] - geo[s, j, :2]) / max(0.5 * (geo[s, i, 3] + geo[s, j, 3]), 1e-3))
                sc.append((v, i, j))
        sc.sort()
        for m, (_, i, j) in enumerate(sc[:M]): out[s, m] = (i, j)
    return out

class TinyGate(nn.Module):
    """Shared 2-layer MLP over each track's numbers -> mean and max pooling over tracks -> causal GRU -> gate score and a score per pair. About 100 thousand parameters at hidden=64 (a target, measured in the self-test)."""
    def __init__(self, hidden=64, n_in=GATE_IN):
        super().__init__(); self.h = hidden
        self.track = nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.gru = nn.GRU(2 * hidden, hidden, batch_first=True); self.gate_head = nn.Linear(hidden, 1)
        self.pair = nn.Sequential(nn.Linear(3 * hidden + 5, hidden), nn.ReLU(), nn.Linear(hidden, 1))
    def forward(self, x, mask, pair_geo=None):
        """x [B,S,N,40], mask [B,S,N] bool -> gate [B,S], pair_scores [B,S,N,N] (higher = more interesting; needs pair_geo [B,S,N,N,5])."""
        B, S, N, _ = x.shape; e = self.track(x); m = mask.unsqueeze(-1).float()
        mean = (e * m).sum(2) / m.sum(2).clamp(min=1); mx = (e - 1e4 * (1 - m)).max(2).values; mx = torch.where(m.sum(2) > 0, mx, torch.zeros_like(mx))
        z, _ = self.gru(torch.cat([mean, mx], -1)); gate = self.gate_head(z).squeeze(-1); pair = None
        if pair_geo is not None:
            zi = z.unsqueeze(2).unsqueeze(3).expand(B, S, N, N, self.h)
            pair = self.pair(torch.cat([e.unsqueeze(3).expand(B, S, N, N, self.h), e.unsqueeze(2).expand(B, S, N, N, self.h), zi, pair_geo], -1)).squeeze(-1)
        return gate, pair

def all_pair_geo(geo):
    """[S,N,N,5] relative geometry for every ordered pair (numpy)."""
    S, N, _ = geo.shape; out = np.zeros((S, N, N, 5), np.float32)
    for i in range(N):
        for j in range(N): out[:, i, j] = pair_features(geo, i, j)
    return out

def standin_gate_scores(pid, min_tracks=2):
    """Stand-in rule gate: score 1 where at least `min_tracks` people are in view, else 0. Permissive on purpose (stage 1 starts from it)."""
    return ((pid >= 0).sum(1) >= min_tracks).astype(np.float32)

def runs_of(mask):
    """[(start, end_exclusive)] of True runs in a 1-D bool array."""
    m = np.asarray(mask, bool); out = []; i = 0
    while i < len(m):
        if m[i]:
            j = i
            while j < len(m) and m[j]: j += 1
            out.append((i, j)); i = j
        else: i += 1
    return out

def gate_segments(score, thr, cfg, rng, step_s=None):
    """Passed steps = (score >= thr, plus the pre-trigger pad before every trigger) OR audit sample (a random fraction of the other steps).
    Returns passed [S] bool, audit [S] bool, triggered [S] bool."""
    step_s = step_s or cfg["STEP_S"]; pad = int(round(cfg["GATE"]["pad_s"] / step_s)); trig = np.asarray(score) >= thr; passed = trig.copy()
    for t in np.where(trig)[0]: passed[max(0, t - pad): t + 1] = True
    seg = max(int(round(cfg["GATE"]["audit_seg_s"] / step_s)), 1); audit = np.zeros(len(score), bool)       # audit = random short SEGMENTS of unflagged video (covering about audit_rate of the steps), so the model gets context there
    for t in np.where((~passed) & (rng.rand(len(score)) < cfg["GATE"]["audit_rate"] / seg))[0]: audit[t: t + seg] = True
    audit &= ~passed
    return passed | audit, audit, trig

def gate_onset_recall(score, thr, times, onset_s, window_s):
    """An onset is recalled if some step in [T_e - window_s, T_e) triggers (spec 8.1)."""
    sel = (times >= onset_s - window_s) & (times < onset_s)
    return bool((np.asarray(score)[sel] >= thr).any()) if sel.any() else False

def choose_gate_threshold(scores, times_list, onsets, floor, window_s, grid=200):
    """Highest threshold at which at least `floor` of the onsets are recalled. scores/times_list: per video; onsets: per video float or None. Returns (thr, recall, pass_share)."""
    allv = np.concatenate([np.asarray(s) for s in scores]); cands = np.unique(np.quantile(allv, np.linspace(0, 1, grid)))[::-1]
    idx = [i for i, o in enumerate(onsets) if o is not None and not (isinstance(o, float) and np.isnan(o))]
    for thr in cands:
        rec = np.mean([gate_onset_recall(scores[i], thr, times_list[i], onsets[i], window_s) for i in idx]) if idx else 1.0
        if rec >= floor:
            share = np.mean(np.concatenate([np.asarray(s) >= thr for s in scores])); return float(thr), float(rec), float(share)
    return float(cands[-1]), 1.0, 1.0

def _selftest_s5():
    cfg = apply_smoke(CONFIG); w = make_world(4, seed=5)[0]; N = cfg["MAX_PEOPLE"]
    tr = track_video_fake(w); tab = build_step_table(tr, cfg); S = len(tab["times"])
    assert tab["geo"].shape == (S, N, 57) and tab["pid"].shape == (S, N) and tab["times"][0] == cfg["WINDOW_S"]
    n = w["n_people"]; assert ((tab["pid"] >= 0).sum(1) == n).all(), "every person must occupy exactly one slot"
    for sl in range(n):                                                  # slot keeps one id for the whole clip
        assert len(set(tab["pid"][:, sl])) == 1
    g = tab["geo"]; f = tab["frame_idx"][3]; assert abs(g[3, 0, 0] - w["boxes"][f, 0, 0] / 64) < 1e-5, "cx normalised by image width"
    assert abs(g[3, 0, 4] - ((w["boxes"][f, 0, 0] - w["boxes"][tab["frame_idx"][2], 0, 0]) / 64) / cfg["STEP_S"]) < 1e-4, "velocity = displacement over one step"
    assert (g[:, n:] == 0).all() and (tab["pid"][:, n:] == -1).all()
    # identity stitching: person 1 vanishes for 3 frames and comes back under a new id
    tr2 = track_video_fake(w, drop=(20, 23, 1), switch=(23, 1, 9)); st = stitch_ids(tr2, cfg["STITCH"]["gap_s"], cfg["STITCH"]["dist_h"])
    assert count_id_switches(tr2["tid"], w["ids"]) >= 1 and count_id_switches(st["tid"], w["ids"]) == 0, "stitching must repair the broken id"
    # a track that vanishes and a DIFFERENT person far away must not be merged
    tr3 = track_video_fake(w, drop=(20, 23, 1), switch=(23, 1, 9)); tr3["box"][23:, :, 0] += 0.0; far = copy.deepcopy(tr3); far["box"][23:, 1, :2] += 60
    assert count_id_switches(stitch_ids(far, cfg["STITCH"]["gap_s"], cfg["STITCH"]["dist_h"])["tid"], w["ids"]) >= 1, "far-away new tracks are not merged"
    # slots: more than MAX_PEOPLE simultaneous tracks -> the extra ones are dropped, never share a slot
    tid = np.tile(np.arange(10), (6, 1)); so, dr = assign_slots(tid, 8); assert len(dr) == 2 and so.max() == 7 and all(len(set(r[r >= 0])) == (r >= 0).sum() for r in so)
    # pairs: nearest first
    pr = shortlist_pairs(tab["pid"], tab["geo"], cfg["PAIRS_KEPT"]); d01 = np.linalg.norm(tab["geo"][:, 0, :2] - tab["geo"][:, 1, :2], axis=-1)
    assert pr.shape == (S, cfg["PAIRS_KEPT"], 2) and (pr[:, 0] >= 0).all()
    # gate: shapes, size at the real hidden=64, causality (future input cannot change the past)
    gate = TinyGate(64); npar = sum(p.numel() for p in gate.parameters()); print("TinyGate parameters (hidden=64):", npar); assert 40_000 < npar < 200_000
    gate = TinyGate(cfg["GATE"]["hidden"]).eval(); x = torch.tensor(gate_inputs(tab))[None]; mk = torch.tensor(tab["pid"] >= 0)[None]; pg = torch.tensor(all_pair_geo(tab["geo"]))[None]
    with torch.no_grad():
        a, pa = gate(x, mk, pg); x2 = x.clone(); x2[:, -3:] += 5.0; b, pb = gate(x2, mk, pg)
    assert a.shape == (1, S) and pa.shape == (1, S, N, N) and torch.allclose(a[:, :-3], b[:, :-3], atol=1e-5), "gate must be causal"
    # stand-in gate, segments with pad and audit, threshold for the recall floor
    sc = standin_gate_scores(tab["pid"], 2); assert sc.all()
    rng = np.random.RandomState(0); score = np.zeros(40); score[25] = 1.0; times = step_times(40, cfg)
    passed, audit, trig = gate_segments(score, 0.5, cfg, rng); pad = int(round(cfg["GATE"]["pad_s"] / cfg["STEP_S"]))
    assert trig.sum() == 1 and passed[25 - pad: 26].all() and not passed[26:][~audit[26:]].any()
    sc_list = [np.r_[np.zeros(10), 1.0, np.zeros(9)], np.r_[np.zeros(5), 0.6, np.zeros(14)]]; tm = [step_times(20, cfg)] * 2
    onsets = [float(tm[0][10]) + 0.1, float(tm[1][5]) + 0.1]
    thr, rec, share = choose_gate_threshold(sc_list, tm, onsets, 1.0, 1.0); assert rec == 1.0 and thr <= 0.6 and share < 0.2
    thr2, rec2, _ = choose_gate_threshold(sc_list, tm, onsets, 0.5, 1.0); assert thr2 > thr and rec2 >= 0.5
    assert runs_of([0, 1, 1, 0, 1]) == [(1, 3), (4, 5)]
    print("S5 self-test ok: track table, slots, stitching, pairs, gate shape / size / causality, segments, threshold")

_selftest_s5()

# %% [markdown]
# ## S5. Perception caches (modules M8a, M9 gate)
#
# **BEFORE RUNNING THIS CELL: NOTHING TO CHANGE FOR THE SELF-TEST. FOR THE REAL RUN: WEAPON.weights (S1) MUST POINT TO YOUR WEAPON DETECTOR OR THE WEAPON BLOCK STAYS UNAVAILABLE; pip install panns_inference FOR AUDIO TAGS; HF_TOKEN SECRET FOR INTERNVIDEO2.**
# *Why:* the slow models run once per clip and write to Drive; every later experiment (thousands of trials) reads the cache.
# Contents: pose + tracks (YOLOv8-pose + ByteTrack / BoT-SORT, identity stitching, shot-aware), Algorithm 1 gate, COCO objects, weapon detections
# (tiling + wrist crops), gated depth and layout, audio energy and AudioSet tags, video-window embeddings (InternVideo2 -> V-JEPA 2 -> X-CLIP chain).
# Everything that touches a GPU model is isolated in small functions; the logic around it is tested here with synthetic worlds.
# Deviation from the spec text: COCO objects come from a second detector pass (the pose model only detects people), run on gated frames only.

# %%
SHOT_BASE = 100000        # track ids are made unique per shot: shot * SHOT_BASE + local id, so nothing links across an editing cut
N_KPTS = 17


def shot_of_id(i):
    return int(i) // SHOT_BASE


# ---------- editing cuts (cheap histogram test; the repo used a dedicated module) ----------
def detect_cuts(video_path, step=3, thresh=0.5, min_gap_s=0.7):
    """Frame indices where a new shot starts: HSV-histogram correlation between sampled frames drops below `thresh`."""
    cap = cv2.VideoCapture(str(video_path)); fps = cap.get(cv2.CAP_PROP_FPS) or 30
    cuts, prev, last_cut, f = [], None, -10**9, 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if f % step == 0:
            h = cv2.calcHist([cv2.cvtColor(cv2.resize(fr, (64, 48)), cv2.COLOR_BGR2HSV)], [0, 1], None, [16, 8], [0, 180, 0, 256])
            cv2.normalize(h, h)
            if prev is not None and cv2.compareHist(prev, h, cv2.HISTCMP_CORREL) < thresh and (f - last_cut) / fps >= min_gap_s:
                cuts.append(f); last_cut = f
            prev = h
        f += 1
    cap.release()
    return cuts


# ---------- tracks: pack, stitch (ported from src/assm/track_poses.py) ----------
def pack_tracks(rows, fps, width, height, n_frames):
    n = len(rows)
    return {"frame_idx": np.array([r[0] for r in rows], np.int32).reshape(n), "track_id": np.array([r[1] for r in rows], np.int32).reshape(n),
            "raw_track_id": np.array([r[1] for r in rows], np.int32).reshape(n), "bbox": np.array([r[2] for r in rows], np.float32).reshape(n, 4),
            "conf": np.array([r[3] for r in rows], np.float32).reshape(n), "kpts": np.array([r[4] for r in rows], np.float32).reshape(n, N_KPTS, 3),
            "fps": np.float32(fps), "width": np.int32(width), "height": np.int32(height), "n_frames": np.int32(n_frames)}


def stitch_tracks(t, max_gap=45, max_dist=1.5, size_ratio=1.7):
    """Join broken tracklets of one person: B attaches to chain A if A ended before B starts, the gap <= max_gap frames, A's last position is within
    max_dist body heights of B's first, heights agree within size_ratio. A and B never overlap in time; ids never join across a shot."""
    out = dict(t); ids = t["raw_track_id"]
    if len(ids) == 0:
        return out
    info = {}
    for tid in sorted(set(ids.tolist())):
        k = np.where(ids == tid)[0]; k = k[np.argsort(t["frame_idx"][k])]; b = t["bbox"][k]
        c = np.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2], 1)
        info[tid] = {"first": int(t["frame_idx"][k[0]]), "last": int(t["frame_idx"][k[-1]]), "c0": c[0], "c1": c[-1], "h": float((b[:, 3] - b[:, 1]).mean())}
    chains, label = {}, {}
    for tid in sorted(info, key=lambda x: info[x]["first"]):
        a = info[tid]; best, best_d = None, None
        for cid, ch in chains.items():
            if shot_of_id(cid) != shot_of_id(tid):
                continue
            gap = a["first"] - ch["last"]
            if not 0 < gap <= max_gap:
                continue
            ratio = max(a["h"], ch["h"]) / max(min(a["h"], ch["h"]), 1e-6)
            d = float(np.linalg.norm(a["c0"] - ch["c1"])) / ((a["h"] + ch["h"]) / 2)
            if ratio <= size_ratio and d <= max_dist and (best is None or d < best_d):
                best, best_d = cid, d
        if best is None:
            chains[tid] = {"last": a["last"], "c1": a["c1"], "h": a["h"]}; label[tid] = tid
        else:
            chains[best].update(last=a["last"], c1=a["c1"], h=a["h"]); label[tid] = best
    out["track_id"] = np.array([label[i] for i in ids.tolist()], np.int32)
    return out


def write_tracker_yaml(path, cfg):
    T = cfg["TRACKER"]
    lines = [f"tracker_type: {'bytetrack' if T['name'] == 'bytetrack' else 'botsort'}", "track_high_thresh: 0.4", "track_low_thresh: 0.1", "new_track_thresh: 0.4",
             f"track_buffer: {T['buffer']}", "match_thresh: 0.8", "fuse_score: True"]
    if T["name"] != "bytetrack":
        lines += ["gmc_method: sparseOptFlow", "proximity_thresh: 0.5", "appearance_thresh: 0.25", f"with_reid: {T['name'] == 'botsort_reid'}", "model: auto"]
    Path(path).write_text("\n".join(lines) + "\n"); return str(path)


def track_clip(video_path, cfg, work_dir, max_frames=None):
    """GPU: YOLO pose + tracker over one clean clip at PERCEPTION_FPS (every k-th frame of the 30 fps clip), shot by shot. Not unit-tested (needs weights)."""
    from ultralytics import YOLO
    model = YOLO(cfg["YOLO"]["model"]); tracker = write_tracker_yaml(Path(work_dir) / "tracker.yaml", cfg)
    cap = cv2.VideoCapture(str(video_path)); fps_in = cap.get(cv2.CAP_PROP_FPS) or cfg["TARGET_FPS"]
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    k = max(1, int(round(fps_in / cfg["PERCEPTION_FPS"]))); fps = fps_in / k
    cuts = set(c // k for c in detect_cuts(video_path))                 # cut positions in perception-frame units
    rows, shot, f_in, f = [], 0, 0, 0
    while True:
        ok, frame = cap.read()
        if not ok or (max_frames is not None and f >= max_frames):
            break
        if f_in % k == 0:
            if f in cuts:
                shot += 1; model.predictor = None                       # fresh tracker: no identity or motion state crosses a cut
            r = model.track(frame, persist=True, tracker=tracker, conf=cfg["YOLO"]["conf"], imgsz=cfg["YOLO"]["imgsz"], verbose=False)[0]
            if r.boxes is not None and r.boxes.id is not None and r.keypoints is not None:
                ids = r.boxes.id.int().cpu().numpy(); xyxy = r.boxes.xyxy.cpu().numpy(); cf = r.boxes.conf.cpu().numpy(); kp = r.keypoints.data.cpu().numpy()
                for j in range(len(ids)):
                    rows.append((f, shot * SHOT_BASE + int(ids[j]), xyxy[j], cf[j], kp[j]))
            f += 1
        f_in += 1
    cap.release()
    t = pack_tracks(rows, fps, W, H, f)
    t["shot_starts"] = np.array([0] + sorted(cuts), np.int32)
    return stitch_tracks(t, cfg["TRACKER"]["stitch_gap"], cfg["TRACKER"]["stitch_dist"]) if cfg["TRACKER"]["stitch_gap"] > 0 else t


# ---------- Algorithm 1 (M8b), ported: also the screening gate ----------
def centroids(t, kpt_conf=0.5, min_kpts=3):
    box_c = np.stack([(t["bbox"][:, 0] + t["bbox"][:, 2]) / 2, (t["bbox"][:, 1] + t["bbox"][:, 3]) / 2], axis=1)
    kp = t["kpts"]; ok = kp[:, :, 2] > kpt_conf; n = ok.sum(axis=1)
    sums = (kp[:, :, :2] * ok[:, :, None]).sum(axis=1); out = box_c.copy(); use = n >= min_kpts
    out[use] = sums[use] / n[use][:, None]
    return out


def blocks_path(ci, cj, size, corridor):
    """True if j lies on the segment from i to the nearest frame edge (the stand-in exit) within `corridor` px."""
    w, h = size; x, y = ci
    gaps = {"left": x, "right": w - x, "top": y, "bottom": h - y}; edge = min(gaps, key=gaps.get)
    exit_pt = {"left": (0.0, y), "right": (float(w), y), "top": (x, 0.0), "bottom": (x, float(h))}[edge]
    a = np.array(ci, float); ab = np.array(exit_pt, float) - a; L2 = float(ab @ ab)
    if L2 < 1e-9:
        return False
    s = float((np.array(cj, float) - a) @ ab) / L2
    if not 0.0 < s < 1.0:
        return False
    return bool(np.linalg.norm(np.array(cj, float) - (a + s * ab)) <= corridor)


ALG1 = dict(w1=1.0, w2=0.5, w3=1.0, d_floor=0.25, lag_frames=5, corridor=0.5, kpt_conf=0.5)    # E2 sweeps these; defaults are the repo's (untuned)


def algorithm1(t, p=ALG1):
    """score_ij = w1/d + w2*v + w3*b per (frame, pair) with d in body heights, v closing speed (bh/s, + = approaching), b path obstruction."""
    fps = float(t["fps"]); size = (float(t["width"]), float(t["height"])); cen = centroids(t, p["kpt_conf"])
    bh = (t["bbox"][:, 3] - t["bbox"][:, 1]).clip(min=1.0)
    by_frame = collections.defaultdict(dict)
    for k, (f, tid) in enumerate(zip(t["frame_idx"].tolist(), t["track_id"].tolist())):
        by_frame[f][tid] = k
    hist = collections.defaultdict(dict); rows = []
    for f in sorted(by_frame):
        cur, prev = by_frame[f], by_frame.get(f - 1, {})
        for i in sorted(cur):
            for j in sorted(cur):
                if j <= i or i not in prev or j not in prev:
                    continue
                ki, kj = cur[i], cur[j]; hp = (bh[ki] + bh[kj]) / 2
                d = float(np.linalg.norm(cen[ki] - cen[kj]) / hp); hist[(i, j)][f] = d
                back = next((L for L in range(p["lag_frames"], 0, -1) if (f - L) in hist[(i, j)]), None)
                if back is None:
                    kpi, kpj = prev[i], prev[j]; d_prev = float(np.linalg.norm(cen[kpi] - cen[kpj]) / ((bh[kpi] + bh[kpj]) / 2)); back = 1
                else:
                    d_prev = hist[(i, j)][f - back]
                v = (d_prev - d) / (back / fps); cor = p["corridor"] * hp
                b = int(blocks_path(cen[ki], cen[kj], size, cor) or blocks_path(cen[kj], cen[ki], size, cor))
                rows.append(dict(frame=f, id_i=i, id_j=j, d=d, v=v, b=b, score=p["w1"] / max(d, p["d_floor"]) + p["w2"] * v + p["w3"] * b))
    return rows


def alg1_curve(rows, n_frames):
    c = np.zeros(n_frames)
    for r in rows:
        c[r["frame"]] = max(c[r["frame"]], r["score"])
    return c


def calibrate_gate(curves, quantile):
    """tau_interaction = the `quantile` of pair scores over a pool of (training) clips; pooled so a Normal clip is not forced to trigger."""
    pool = np.concatenate([c[c > 0] for c in curves]) if curves else np.array([])
    return float(np.quantile(pool, quantile)) if pool.size else float("inf")


def gate_mask(curve, tau, pad_s, fps):
    """True on frames the heavy blocks must process: score >= tau, widened by pad_s on both sides."""
    on = curve >= tau; pad = int(round(pad_s * fps))
    if not on.any() or pad == 0:
        return on
    return np.convolve(on.astype(float), np.ones(2 * pad + 1), mode="same") > 0


# ---------- objects, weapons: tiling + wrist crops (pure geometry here, detector on GPU) ----------
def tile_boxes(w, h, tile, overlap=0.2):
    """Windows (x1, y1, x2, y2) of size tile covering the frame with the given overlap; a small frame gives one window."""
    if w <= tile and h <= tile:
        return [(0, 0, w, h)]
    stride = max(1, int(tile * (1 - overlap)))
    xs = list(range(0, max(w - tile, 0) + 1, stride)); ys = list(range(0, max(h - tile, 0) + 1, stride))
    if xs[-1] + tile < w: xs.append(w - tile)
    if ys[-1] + tile < h: ys.append(h - tile)
    return [(x, y, min(x + tile, w), min(y + tile, h)) for y in ys for x in xs]


def wrist_crops(kpts_row, bbox, scale=0.45, conf=0.4):
    """Square crops around the confident wrists of one person, side = scale * body height. Returns [(keypoint index, (x1,y1,x2,y2))]."""
    hb = max(bbox[3] - bbox[1], 1.0); side = scale * hb; out = []
    for idx in (9, 10):
        x, y, c = kpts_row[idx]
        if c >= conf:
            out.append((idx, (x - side / 2, y - side / 2, x + side / 2, y + side / 2)))
    return out


def nms(boxes, scores, iou=0.5):
    """Plain NMS; boxes (n,4). Returns kept indices (merging detections from overlapping tiles)."""
    boxes = np.asarray(boxes, float); order = np.argsort(-np.asarray(scores)); keep = []
    area = lambda b: (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    while len(order):
        i = order[0]; keep.append(int(i))
        if len(order) == 1:
            break
        r = order[1:]
        xx1 = np.maximum(boxes[i, 0], boxes[r, 0]); yy1 = np.maximum(boxes[i, 1], boxes[r, 1]); xx2 = np.minimum(boxes[i, 2], boxes[r, 2]); yy2 = np.minimum(boxes[i, 3], boxes[r, 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        order = r[inter / np.maximum(area(boxes[i]) + area(boxes[r]) - inter, 1e-9) <= iou]
    return keep


COCO = dict(person=0, bicycle=1, car=2, motorcycle=3, bus=5, truck=7, backpack=24, handbag=26, suitcase=28, knife=43, cell_phone=67)
VEHICLE_IDS = (1, 2, 3, 5, 7); CARRY_IDS = (24, 26, 28, 67)


def detect_objects(model, frame, ids, conf):
    """GPU: one COCO detector pass restricted to `ids` -> (n,6) [x1,y1,x2,y2,conf,cls]."""
    r = model.predict(frame, conf=conf, classes=list(ids), verbose=False)[0]
    if r.boxes is None or len(r.boxes) == 0:
        return np.zeros((0, 6), np.float32)
    return np.c_[r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()].astype(np.float32)


def detect_weapons(model, frame, tracks_at_frame, cfg):
    """GPU: weapon detector on tiles and wrist crops, merged with NMS -> (n,6) [x1,y1,x2,y2,conf,cls]. `model` is a gun/knife detector you fine-tuned on
    CCTV-Gun / ACF / YouTube-GDD (licences: verify). Without such weights the weapon block is unavailable (the COCO 'knife' class is the only fallback)."""
    W = cfg["WEAPON"]; H_, W_ = frame.shape[:2]; boxes, scores, cls = [], [], []
    windows = [(b, (b[0], b[1])) for b in tile_boxes(W_, H_, W["tile_px"])] if W["tile"] else [((0, 0, W_, H_), (0, 0))]
    if W["wrist_crop"]:
        for (bb, kp) in tracks_at_frame:
            for _, (x1, y1, x2, y2) in wrist_crops(kp, bb):
                x1, y1, x2, y2 = max(0, int(x1)), max(0, int(y1)), min(W_, int(x2)), min(H_, int(y2))
                if x2 - x1 > 8 and y2 - y1 > 8:
                    windows.append(((x1, y1, x2, y2), (x1, y1)))
    for (x1, y1, x2, y2), (ox, oy) in windows:
        crop = frame[y1:y2, x1:x2]
        up = max(1.0, 320.0 / max(x2 - x1, 1)) if (x2 - x1) < 160 else 1.0       # small wrist crops are enlarged before detection
        if up > 1.0:
            crop = cv2.resize(crop, None, fx=up, fy=up)
        sx, sy = (x2 - x1) / crop.shape[1], (y2 - y1) / crop.shape[0]
        r = model.predict(crop, conf=W["conf"], verbose=False)[0]
        for b, c, k in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()):
            boxes.append([ox + b[0] * sx, oy + b[1] * sy, ox + b[2] * sx, oy + b[3] * sy]); scores.append(float(c)); cls.append(int(k))
    if not boxes:
        return np.zeros((0, 6), np.float32)
    keep = nms(boxes, scores)
    return np.array([boxes[i] + [scores[i], cls[i]] for i in keep], np.float32)


# ---------- scene layout + depth, gated (ported from src/context/scene.py) ----------
GROUP = {"other": 0, "walkable": 1, "obstacle": 2, "door": 3, "vehicle": 4, "sky": 5, "vegetation": 6, "furniture": 7}
NAME_GROUPS = {
    "walkable": {"floor", "flooring", "road", "route", "sidewalk", "pavement", "path", "grass", "field", "earth", "ground", "sand", "rug", "carpet", "runway", "stage", "dirt track", "land"},
    "obstacle": {"wall", "building", "edifice", "fence", "railing", "column", "pillar", "bookcase", "cabinet", "counter", "shelf", "wardrobe", "house", "skyscraper", "tower", "bannister", "booth", "kitchen island"},
    "door": {"door", "screen door"}, "vehicle": {"car", "bus", "truck", "van", "minibike", "bicycle", "boat", "airplane", "ship"}, "sky": {"sky"},
    "vegetation": {"tree", "plant", "flora", "palm", "flower"},
    "furniture": {"ceiling", "bed", "sofa", "couch", "chair", "armchair", "table", "desk", "curtain", "cushion", "lamp", "television", "pool table", "bathtub", "stove", "refrigerator"}}
ROAD_LIKE = {"road", "route", "sidewalk", "pavement", "path"}


def light_facts(grays):
    """Median luma and share of dark pixels: robust against a single lamp (the mean read a lamp-lit night street as daylight)."""
    if not grays:
        return {"median_luma": None, "dark_frac": None, "low_light": None}
    med = float(np.median([np.median(g) for g in grays])); dark = float(np.mean([(g < 50).mean() for g in grays]))
    return {"median_luma": round(med, 1), "dark_frac": round(dark, 3), "low_light": bool(med < 70 or dark > 0.55)}


def layout_facts(labels, conf, road_frac=0.0, moving_camera=False, min_conf=0.5, light=None):
    n = labels.size; frac = {g: float((labels == c).sum() / n) for g, c in GROUP.items()}
    outdoor = frac["sky"] > 0.03 or road_frac > 0.15 or frac["vegetation"] > 0.08; indoor = frac["furniture"] > 0.08
    place = "outdoor" if outdoor and not indoor else "indoor" if indoor and not outdoor else "unknown"
    mask = (labels == GROUP["door"]).astype(np.uint8); cnt, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    H, W = labels.shape; doors = []
    for k in range(1, cnt):
        x, y, w, h, area = stats[k]
        if area / n >= 0.004 and h >= 0.6 * w:
            doors.append(dict(cx=(x + w / 2) / W, base_y=(y + h) / H, area=float(area / n)))
    return dict(fractions={k: round(v, 3) for k, v in frac.items()}, place_type=place, n_doors=len(doors), doors=sorted(doors, key=lambda d: -d["area"])[:4],
                layout_conf=round(float(conf), 3), light=light or light_facts([]), reliable=bool(conf >= min_conf and not moving_camera))


def person_depth(dm, bbox):
    """Median relative depth (larger = nearer) on the lower torso of a person box."""
    x1, y1, x2, y2 = bbox; w, h = x2 - x1, y2 - y1; cx = (x1 + x2) / 2
    patch = dm[int(max(0, y1 + 0.45 * h)):int(min(dm.shape[0], y1 + 0.75 * h) + 1), int(max(0, cx - 0.15 * w)):int(min(dm.shape[1], cx + 0.15 * w) + 1)]
    return float(np.median(patch)) if patch.size else np.nan


class SceneModels:
    """SegFormer-B0 (ADE20K) layout and Depth Anything V2 Small, loaded on first use (transformers + one weight download)."""
    SEG = "nvidia/segformer-b0-finetuned-ade-512-512"; DEPTH = "depth-anything/Depth-Anything-V2-Small-hf"

    def __init__(self, device="auto"):
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device; self._seg = self._depth = None

    def _load_seg(self):
        if self._seg is None:
            from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor
            self._proc = SegformerImageProcessor.from_pretrained(self.SEG); self._seg = SegformerForSemanticSegmentation.from_pretrained(self.SEG).eval().to(self.device)
            idl = self._seg.config.id2label; self._lut = np.zeros(max(int(k) for k in idl) + 1, np.uint8)
            for k, name in idl.items():
                words = {w.strip() for w in str(name).split(",")}
                for g, names in NAME_GROUPS.items():
                    if words & names:
                        self._lut[int(k)] = GROUP[g]; break
            self._road = [int(k) for k, nm in idl.items() if {w.strip() for w in str(nm).split(",")} & ROAD_LIKE]

    def segment(self, frame_bgr):
        self._load_seg(); rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1])
        with torch.no_grad():
            lg = self._seg(**self._proc(images=rgb, return_tensors="pt").to(self.device)).logits; conf, cls = lg.softmax(1).max(1)
        cls = cls[0].cpu().numpy()
        return cv2.resize(self._lut[cls], (128, 128), interpolation=cv2.INTER_NEAREST), float(conf.mean()), float(np.isin(cls, self._road).mean())

    def depth(self, frame_bgr):
        if self._depth is None:
            from transformers import pipeline
            self._depth = pipeline("depth-estimation", model=self.DEPTH, device=0 if self.device == "cuda" else -1)
        from PIL import Image
        d = np.array(self._depth(Image.fromarray(np.ascontiguousarray(frame_bgr[:, :, ::-1])))["depth"], np.float32)
        d = (d - d.min()) / max(float(d.max() - d.min()), 1e-6)
        return cv2.resize(d, (frame_bgr.shape[1], frame_bgr.shape[0]))


# ---------- audio: energy features (numpy, no librosa needed) and AudioSet tags ----------
def audio_energy(wave, sr, hop_s=1.0):
    """Per hop: loudness (dB re full scale), spectral flux (summed positive change of the magnitude spectrum relative to the previous hop's total, about 0.4 for steady noise) and the share of energy in the
    300-3400 Hz band ('speech_band_ratio': a band-energy proxy, NOT a speech detector)."""
    hop = int(sr * hop_s); n = len(wave) // hop
    if n == 0:
        return np.zeros((0, 3))
    out = np.zeros((n, 3)); prev = None; freqs = np.fft.rfftfreq(hop, 1 / sr)
    for i in range(n):
        seg = wave[i * hop:(i + 1) * hop].astype(np.float64); spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))) + 1e-9
        out[i, 0] = 20 * np.log10(np.sqrt(np.mean(seg ** 2)) + 1e-9)
        out[i, 1] = 0.0 if prev is None else float(np.clip(spec - prev, 0, None).sum() / prev.sum()); prev = spec
        band = (freqs >= 300) & (freqs <= 3400); out[i, 2] = float(spec[band].sum() / spec.sum())
    return out


def read_wav(path):
    import wave as _w
    with _w.open(str(path), "rb") as f:
        sr = f.getframerate(); x = np.frombuffer(f.readframes(f.getnframes()), np.int16).astype(np.float32) / 32768.0
        if f.getnchannels() > 1:
            x = x.reshape(-1, f.getnchannels()).mean(1)
    return x, sr


class AudioTagger:
    """AudioSet tag probabilities for the configured tags: 'panns_cnn14' (panns_inference package, AudioSet mAP 0.431) or the transformers AST fallback.
    GPU / network, not unit-tested. Tag names are matched against the AudioSet ontology labels."""

    def __init__(self, cfg, device="auto"):
        self.tags = cfg["AUDIO"]["tags"]; self.kind = cfg["AUDIO"]["model"]; self.dev = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        if self.kind == "panns_cnn14":
            from panns_inference import AudioTagging, labels
            self.m = AudioTagging(checkpoint_path=None, device=self.dev); self.labels = labels
        else:
            from transformers import pipeline
            self.m = pipeline("audio-classification", model="MIT/ast-finetuned-audioset-10-10-0.4593", top_k=527, device=0 if self.dev == "cuda" else -1)

    def __call__(self, wave16k, hop_s=1.0):
        hop = int(16000 * hop_s); n = max(1, len(wave16k) // hop); out = np.zeros((n, len(self.tags)), np.float32)
        for i in range(n):
            seg = wave16k[i * hop:(i + 1) * hop]
            if len(seg) < 800:
                continue
            if self.kind == "panns_cnn14":
                import librosa
                x = librosa.resample(seg, orig_sr=16000, target_sr=32000)[None]; probs, _ = self.m.inference(x); probs = probs[0]
                for j, tag in enumerate(self.tags):
                    out[i, j] = max([probs[k] for k, l in enumerate(self.labels) if tag.lower() in l.lower()] or [0.0])
            else:
                res = {d["label"].lower(): d["score"] for d in self.m(seg, sampling_rate=16000)}
                for j, tag in enumerate(self.tags):
                    out[i, j] = max([v for l, v in res.items() if tag.lower() in l] or [0.0])
        return out


# ---------- video-window embeddings (fallback chain) ----------
def window_frame_idx(t0, win_s, fps, n_frames_total, k=8):
    """k evenly spaced frame indices of the window [t0, t0+win_s), clipped to the clip."""
    return np.clip(np.linspace(t0 * fps, (t0 + win_s) * fps - 1, k).round().astype(int), 0, max(n_frames_total - 1, 0))


class VideoEmbedder:
    """InternVideo2-1B (only if loadable; its Hub page documents no usage, I4) -> V-JEPA 2 -> X-CLIP base. The chosen name is stored with the cache.
    GPU, not unit-tested. embed(list of 8 RGB frames) -> (D,) float32."""

    def __init__(self, order=("internvideo2", "vjepa2", "xclip"), device="auto"):
        self.dev = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device; self.name = None; self.err = {}
        for nm in order:
            try:
                getattr(self, "_load_" + nm)(); self.name = nm; break
            except Exception as e:
                self.err[nm] = str(e)[:120]
        if self.name is None:
            raise RuntimeError(f"no video encoder loadable: {self.err}")

    def _load_internvideo2(self):
        """InternVideo2-Stage2 1B, vision tower + projection only (the text side is not needed for embeddings).
        The Hub repo holds only a raw checkpoint (no transformers code), so the architecture comes from the official GitHub repo (cloned once):
        InternVideo/InternVideo2/multi_modality, `pretrain_internvideo2_1b_patch14_224`, built with the settings of its demo config
        (224 px, patch 14, 4 frames, tubelet 1). The checkpoint is GATED: accept the terms on the model page and set HF_TOKEN
        (Colab: Secrets). Needs `einops timm`; flash-attn is NOT needed (use_flash_attn=False). Untested here: first run on GPU may need the
        'relative import' fix from the repo's DEMO_USAGE_GUIDE (we put multi_modality on sys.path so absolute imports work)."""
        import types
        root = Path(os.environ.get("VAW_IV2_DIR", "/content/InternVideo" if IN_COLAB else str(Path.home() / "InternVideo")))
        if not root.exists():
            subprocess.run(["git", "clone", "--depth", "1", "https://github.com/OpenGVLab/InternVideo.git", str(root)], check=True)
        mm = str(root / "InternVideo2" / "multi_modality")
        if mm not in sys.path:
            sys.path.insert(0, mm)
        from models.backbones.internvideo2 import pretrain_internvideo2_1b_patch14_224
        from huggingface_hub import hf_hub_download
        ck = hf_hub_download("OpenGVLab/InternVideo2-Stage2_1B-224p-f4", "InternVideo2-stage2_1b-224p-f4.pt", token=os.environ.get("HF_TOKEN"))
        def ns(d):
            return types.SimpleNamespace(**{k: ns(v) if isinstance(v, dict) else v for k, v in d.items()})
        ve = dict(name="pretrain_internvideo2_1b_patch14_224", img_size=224, num_frames=4, tubelet_size=1, patch_size=14, d_model=1408, clip_embed_dim=768,
                  clip_teacher_embed_dim=3200, clip_teacher_final_dim=768, clip_norm_type="l2", clip_return_layer=6, clip_student_return_interval=1, pretrained=None,
                  use_checkpoint=False, checkpoint_num=0, use_flash_attn=False, use_fused_rmsnorm=False, use_fused_mlp=False, clip_teacher=None,
                  clip_input_resolution=224, clip_teacher_return_interval=1, video_mask_type="random", video_mask_ratio=0.8, image_mask_type="random",
                  image_mask_ratio=0.5, sep_image_video_pos_embed=True, keep_temporal=False, only_mask=True)
        enc = pretrain_internvideo2_1b_patch14_224(ns(dict(vision_encoder=ve)))
        sd = torch.load(ck, map_location="cpu")
        sd = sd.get("model", sd.get("module", sd)) if isinstance(sd, dict) else sd
        ve_sd = {k[len("vision_encoder."):]: v for k, v in sd.items() if k.startswith("vision_encoder.")}
        msg = enc.load_state_dict(ve_sd, strict=False)
        if len(msg.missing_keys) > 20:                       # a few buffers may be missing; a mass of missing keys means the wrong key layout
            raise RuntimeError(f"InternVideo2 weights did not match the architecture ({len(msg.missing_keys)} missing keys)")
        w = sd["vision_proj.weight"]; proj = torch.nn.Linear(w.shape[1], w.shape[0]); proj.load_state_dict({"weight": w, "bias": sd["vision_proj.bias"]})
        self.m = enc.to(self.dev).eval(); self.proj = proj.to(self.dev).eval(); self.fn = "internvideo2"

    def _load_vjepa2(self):
        from transformers import AutoModel, AutoVideoProcessor
        self.p = AutoVideoProcessor.from_pretrained("facebook/vjepa2-vitl-fpc64-256"); self.m = AutoModel.from_pretrained("facebook/vjepa2-vitl-fpc64-256").to(self.dev).eval(); self.fn = "vjepa2"

    def _load_xclip(self):
        from transformers import XCLIPModel, XCLIPProcessor
        self.p = XCLIPProcessor.from_pretrained("microsoft/xclip-base-patch16"); self.m = XCLIPModel.from_pretrained("microsoft/xclip-base-patch16").to(self.dev).eval(); self.fn = "xclip"

    @torch.no_grad()
    def embed(self, frames_rgb):
        if self.fn == "xclip":
            x = self.p(videos=[list(frames_rgb)], return_tensors="pt")["pixel_values"].to(self.dev)
            return self.m.get_video_features(pixel_values=x)[0].float().cpu().numpy()
        if self.fn == "vjepa2":
            x = self.p(list(frames_rgb), return_tensors="pt").to(self.dev)
            return self.m(**x).last_hidden_state.mean(1)[0].float().cpu().numpy()
        # internvideo2: 4 evenly spaced frames, resize 224, ImageNet normalisation, [B,C,T,H,W]; pooled vision embedding -> vision_proj -> L2 norm
        fr = list(frames_rgb); idx = np.linspace(0, len(fr) - 1, 4).round().astype(int)
        x = np.stack([(cv2.resize(np.asarray(fr[i]), (224, 224)) / 255.0 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225] for i in idx]).astype(np.float32)
        x = torch.from_numpy(x).permute(3, 0, 1, 2)[None].to(self.dev)
        _, pooled, _, _ = self.m(x, None, False)
        v = self.proj(pooled.reshape(1, -1).float()); return (v / v.norm(dim=-1, keepdim=True))[0].cpu().numpy()


# ---------- the per-clip cache writer (resumable) ----------
def perceive_clip(row, run_dirs, cfg, models):
    """Write cache/perception/<ds>/<clip>_tracks.npz (skipped if it exists) and report the gate load. Objects, weapons, scene, audio and video
    embeddings follow the same pattern and are written by `perceive_heavy` below on the gated frames. Returns a small dict."""
    base = Path(run_dirs["perception"]) / row["dataset"]; base.mkdir(parents=True, exist_ok=True); cid = row["clip_id"]; out = {}
    tp = base / f"{cid}_tracks.npz"
    if not tp.exists():
        t = track_clip(row["clean_path"], cfg, run_dirs["work"]); np.savez_compressed(tp, **t)
    out["tracks"] = str(tp)
    with np.load(tp) as z:
        t = {k: z[k] for k in z.files}
    fps = float(t["fps"]); curve = alg1_curve(algorithm1(t), int(t["n_frames"])); out["curve"] = curve
    tau = models.get("gate_tau", float("inf")) if cfg["GATE"]["on"] else -1.0
    gm = gate_mask(curve, tau, cfg["GATE"]["pad_s"], fps) if cfg["GATE"]["on"] else np.ones(len(curve), bool)
    out["gate"] = gm; out["gate_frames"] = int(gm.sum()); out["frames"] = int(len(gm))
    return out


# ---------- self-tests: a synthetic world (the same idea as the repo's tests) ----------
def _person_rows(tid, frames, start, vel, h=100.0, w=40.0, shot=0):
    rows = []
    for f in frames:
        cx, cy = start[0] + vel[0] * f, start[1] + vel[1] * f
        bb = np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], np.float32); kp = np.zeros((N_KPTS, 3), np.float32)
        kp[:, 0], kp[:, 1], kp[:, 2] = cx, cy, 0.9
        rows.append((f, shot * SHOT_BASE + tid, bb, 0.9, kp))
    return rows


def _selftest_s5():
    fps = 10
    # (1) stitching: person A's track breaks into two ids after a short gap and is rejoined; person B (walking in parallel) is never merged with A
    A1 = _person_rows(1, range(0, 30), (100, 150), (2, 0)); A2 = _person_rows(7, range(36, 60), (100, 150), (2, 0))
    B = _person_rows(2, range(0, 60), (400, 150), (-1, 0))
    t = stitch_tracks(pack_tracks(A1 + A2 + B, fps, 640, 480, 60), max_gap=15)
    tid = lambda raw: set(t["track_id"][t["raw_track_id"] == raw].tolist())
    assert tid(1) == tid(7) and len(tid(1)) == 1, "broken tracklets of one person must be stitched"
    assert tid(2) != tid(1), "two people seen together must never merge"
    # (2) ids never join across an editing cut
    C1 = _person_rows(1, range(0, 20), (100, 150), (2, 0), shot=0); C2 = _person_rows(1, range(23, 40), (150, 150), (2, 0), shot=1)
    t2 = stitch_tracks(pack_tracks(C1 + C2, fps, 640, 480, 40), max_gap=15)
    assert len(set(t2["track_id"].tolist())) == 2, "no stitching across shots"
    # (3) Algorithm 1: an approaching pair scores higher than a pair walking apart; the gate triggers on the approach only
    P1 = _person_rows(1, range(0, 60), (100, 240), (0, 0)); P2 = _person_rows(2, range(0, 60), (500, 240), (-6.0, 0))       # P2 walks toward P1
    Q1 = _person_rows(3, range(0, 60), (100, 240), (0, 0)); Q2 = _person_rows(4, range(0, 60), (200, 240), (+6.0, 0))       # Q2 walks away
    ra = algorithm1(pack_tracks(P1 + P2, fps, 640, 480, 60)); rb = algorithm1(pack_tracks(Q1 + Q2, fps, 640, 480, 60))
    ca, cb = alg1_curve(ra, 60), alg1_curve(rb, 60)
    assert ca[40:60].mean() > ca[5:15].mean(), "score must rise as people approach"
    assert ca[40:60].mean() > cb[40:60].mean() and np.mean([r["v"] for r in ra]) > 0 > np.mean([r["v"] for r in rb]), "closing speed sign"
    tau = calibrate_gate([ca, cb], 0.7); gm = gate_mask(ca, tau, 1.0, fps)
    assert gm[50] and not gm[2], "gate on at the end of the approach, off at the start"
    assert gate_mask(np.zeros(30), tau, 1.0, fps).sum() == 0 and gate_mask(cb, 10 * tau, 1.0, fps).sum() == 0
    # (4) tiling and NMS
    tl = tile_boxes(640, 480, 320); cov = np.zeros((480, 640), bool)
    for x1, y1, x2, y2 in tl:
        cov[y1:y2, x1:x2] = True
    assert cov.all() and len(tl) >= 4 and tile_boxes(200, 100, 320) == [(0, 0, 200, 100)]
    assert nms([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], [0.9, 0.8, 0.7]) == [0, 2], "overlapping tile detections merge"
    kp = np.zeros((17, 3)); kp[9] = (100, 100, 0.9); kp[10] = (0, 0, 0.1)
    wc = wrist_crops(kp, (80, 40, 120, 240)); assert len(wc) == 1 and abs((wc[0][1][2] - wc[0][1][0]) - 0.45 * 200) < 1e-6
    # (5) audio energy: a loud burst is visible in loudness and flux; silence is not
    sr = 16000; x = 1e-4 * np.random.RandomState(0).randn(sr * 6).astype(np.float32)
    x[sr * 3:sr * 4] += 0.5 * np.sin(2 * np.pi * 1000 * np.arange(sr) / sr).astype(np.float32)
    ae = audio_energy(x, sr)
    assert ae[3, 0] > ae[1, 0] + 40 and ae[3, 1] > 3 * ae[1, 1] + 1.0 and ae[3, 2] > 0.5, ae
    assert window_frame_idx(2.0, 1.6, 30, 1000).tolist()[0] == 60 and len(window_frame_idx(0, 1.6, 30, 10)) == 8
    # (6) light facts: a lamp-lit dark scene is low light (median luma), a bright one is not; layout doors and reliability
    dark = np.full((50, 50), 20, np.uint8); dark[:3, :3] = 255
    assert light_facts([dark])["low_light"] is True and light_facts([np.full((50, 50), 150, np.uint8)])["low_light"] is False
    lab = np.full((128, 128), GROUP["walkable"], np.uint8); lab[20:100, 60:70] = GROUP["door"]
    lf = layout_facts(lab, 0.9); assert lf["n_doors"] == 1 and lf["reliable"] and not layout_facts(lab, 0.9, moving_camera=True)["reliable"]
    # (7) shot detection on a synthetic video with one hard cut
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        pth = Path(d) / "cut.mp4"; wr = cv2.VideoWriter(str(pth), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48)); rng = np.random.RandomState(1)
        a = np.full((48, 64, 3), (200, 40, 40), np.uint8); b = np.full((48, 64, 3), (30, 220, 30), np.uint8)
        for i in range(30):
            wr.write((a if i < 15 else b) + (rng.rand(48, 64, 3) * 5).astype(np.uint8))
        wr.release(); cuts = detect_cuts(pth, step=1, min_gap_s=0.3)
        assert len(cuts) == 1 and abs(cuts[0] - 15) <= 1, cuts
    return len(tl), int(gm.sum()), cuts


_ntiles, _ngate, _cuts = _selftest_s5()
print(f"S5 OK  stitching (no merge of simultaneous people, none across cuts); Algorithm 1 rises on approach; gate on {_ngate}/60 frames; {_ntiles} tiles cover the frame; cut found at {_cuts}")


# %% [markdown]
# ### 🔴 S5 profile (GPU): milliseconds per frame for each block that is installed
#
# **BEFORE RUNNING THIS CELL: RUNTIME MUST BE A GPU (T4). OTHERWISE THE TIMINGS ARE CPU TIMINGS AND USELESS FOR SIZING THE RUN.**
# *Why:* the T4 budget decides how much of the dataset fits in a session. Blocks whose package or weights are missing are named as unavailable, not skipped silently.

# %%
def profile_blocks(n=5):
    fr = (np.random.RandomState(0).rand(480, 640, 3) * 255).astype(np.uint8); res = {}
    def timeit(name, fn):
        try:
            fn(); t0 = time.time()
            for _ in range(n):
                fn()
            res[name] = round((time.time() - t0) / n * 1000, 1)
        except Exception as e:
            res[name] = f"unavailable ({str(e)[:50]})"
    timeit("alg1 (60-frame clip, 2 people; ms per clip)", lambda: algorithm1(pack_tracks(_person_rows(1, range(60), (100, 240), (1, 0)) + _person_rows(2, range(60), (300, 240), (-1, 0)), 10, 640, 480, 60)))
    timeit("audio_energy (6 s; ms per clip)", lambda: audio_energy(np.zeros(16000 * 6, np.float32), 16000))
    if not CONFIG["SMOKE"]:
        try:
            from ultralytics import YOLO
            m = YOLO(CONFIG["YOLO"]["model"]); timeit("yolo_pose (ms per frame)", lambda: m.predict(fr, verbose=False))
        except Exception as e:
            res["yolo_pose"] = f"unavailable ({str(e)[:50]})"
        try:
            sm = SceneModels(); timeit("segformer (ms per frame)", lambda: sm.segment(fr)); timeit("depth_anything (ms per frame)", lambda: sm.depth(fr))
        except Exception as e:
            res["scene models"] = f"unavailable ({str(e)[:50]})"
    return res


print(json.dumps(profile_blocks(2 if CONFIG["SMOKE"] else 5), indent=1))

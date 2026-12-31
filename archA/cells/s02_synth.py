# %% [markdown]
# ## S2. Synthetic worlds (self-test fixture)
#
# **BEFORE RUNNING THIS CELL: NOTHING TO CHANGE.**
# *Why:* every stage below is tested on small worlds whose answer is known: people (coloured rectangles) walk around; in violent clips one person closes in on another after a pause (the planted precursor), the onset is a known time `T_e`, and afterwards both jitter.
# Normal clips contain random walks and hard negatives (people passing close). Datasets differ in brightness, noise and length (a deliberate style shortcut), so the style probe and the centring have something to find.
# A world is a plain dict (`frames`, ground-truth `boxes`, `ids`, `kps`, labels); `write_world` stores it as `.synth.npz` so the real file-scanning code (S3) runs on it unchanged.

# %%
SYNTH_FPS = FPS_SYN = 5

def make_world(n_videos=12, seed=0, h=64, w=64, min_s=14.0, max_s=26.0, pos_frac=0.5, with_style=True):
    """Return a list of video dicts. Known answer: `onset_s` (None for Normal) and `precursor_start_s` (onset minus a 5-6 s approach)."""
    rng = np.random.RandomState(seed); out = []
    for i in range(n_videos):
        pos = (i % 2 == 0) if pos_frac == 0.5 else (rng.rand() < pos_frac)
        ds = "ucf_crime" if i % 3 else "extranom"
        dur = float(rng.uniform(min_s, max_s)); T = int(dur * SYNTH_FPS)
        n = int(rng.randint(2, 5)); style_b = (40 if ds == "ucf_crime" else -25) if with_style else 0
        bg = np.clip(110 + style_b + rng.randint(-8, 8), 10, 240)
        pos_xy = rng.uniform([0.2 * w, 0.4 * h], [0.8 * w, 0.8 * h], size=(n, 2)); vel = rng.normal(0, 0.6, size=(n, 2))
        bh = rng.uniform(0.28, 0.36, size=n) * h; bw = bh * 0.4
        onset = float(rng.uniform(0.55, 0.75) * dur) if pos else None
        pre = onset - 5.5 if pos else None
        boxes = np.zeros((T, n, 4), np.float32)
        for t in range(T):
            ts = t / SYNTH_FPS
            vel += rng.normal(0, 0.12, size=vel.shape); vel = np.clip(vel, -1.2, 1.2)
            if pos and ts >= pre and ts < onset and n >= 2:          # the follower (person 0) closes in on person 1 after a pause
                d = pos_xy[1] - pos_xy[0]; dist = np.linalg.norm(d) + 1e-6
                vel[0] = 0.8 * d / dist * 1.4; vel[1] *= 0.3
            elif pos and ts >= onset and n >= 2:                      # the act: both jitter in place
                vel[:2] = rng.normal(0, 1.3, size=(2, 2)); pos_xy[1] = pos_xy[1] * 0.98 + pos_xy[0] * 0.02
            pos_xy += vel; pos_xy[:, 0] = np.clip(pos_xy[:, 0], 0.08 * w, 0.92 * w); pos_xy[:, 1] = np.clip(pos_xy[:, 1], 0.5 * h, 0.95 * h)
            boxes[t, :, 0] = pos_xy[:, 0]; boxes[t, :, 1] = pos_xy[:, 1] - bh / 2; boxes[t, :, 2] = bw; boxes[t, :, 3] = bh
        cols = rng.randint(60, 255, size=(n, 3))
        frames = np.zeros((T, h, w, 3), np.uint8)
        noise_sd = (6 if ds == "ucf_crime" else 2) if with_style else 1
        for t in range(T):
            fr = np.full((h, w, 3), bg, np.float32)
            for j in range(n):
                cx, cy, bw_, bh_ = boxes[t, j]; x0, x1 = int(max(cx - bw_ / 2, 0)), int(min(cx + bw_ / 2, w)); y0, y1 = int(max(cy - bh_ / 2, 0)), int(min(cy + bh_ / 2, h))
                fr[y0:y1, x0:x1] = cols[j]
            fr += rng.normal(0, noise_sd, fr.shape); frames[t] = np.clip(fr, 0, 255).astype(np.uint8)
        kps = _synth_keypoints(boxes)
        cat = ("Assault" if ds == "ucf_crime" else "Kidnapping") if pos else "Normal"
        out.append(dict(video_id=f"{ds}_{cat}_{i:03d}", dataset=ds, category=cat, fps=float(SYNTH_FPS), width=w, height=h, duration_s=dur, frames=frames,
                        boxes=boxes, ids=np.tile(np.arange(n), (T, 1)), kps=kps, onset_s=onset, precursor_start_s=pre, n_people=n))
    return out

def _synth_keypoints(boxes):
    """17 COCO-like keypoints as fractions of the box (head, shoulders, hips, knees ...); [T,N,17,2] in pixels."""
    rel = np.array([[0.5, 0.05], [0.45, 0.04], [0.55, 0.04], [0.4, 0.06], [0.6, 0.06], [0.35, 0.22], [0.65, 0.22], [0.3, 0.4], [0.7, 0.4], [0.3, 0.55],
                    [0.7, 0.55], [0.42, 0.55], [0.58, 0.55], [0.4, 0.75], [0.6, 0.75], [0.4, 0.95], [0.6, 0.95]], np.float32)
    T, N, _ = boxes.shape; k = np.zeros((T, N, 17, 2), np.float32)
    k[..., 0] = boxes[..., 0:1] - boxes[..., 2:3] / 2 + rel[None, None, :, 0] * boxes[..., 2:3]
    k[..., 1] = boxes[..., 1:2] + rel[None, None, :, 1] * boxes[..., 3:4]
    return k

def write_world(vids, root):
    """Write worlds as <root>/<dataset dir>/<category>/<video_id>.synth.npz and the label CSVs. Returns paths."""
    root = Path(root); rows_T = []
    for v in vids:
        sub = (root / "ucf_crime" / v["category"]) if v["dataset"] == "ucf_crime" else (root / v["category"])
        sub.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(sub / f"{v['video_id']}.synth.npz", frames=v["frames"], boxes=v["boxes"], ids=v["ids"], kps=v["kps"], fps=v["fps"],
                            onset_s=-1.0 if v["onset_s"] is None else v["onset_s"])
        if v["onset_s"] is not None and v["dataset"] == "extranom":
            rows_T.append((v["video_id"], v["onset_s"]))
    lab = root / "labels"; lab.mkdir(exist_ok=True)
    with open(lab / "extranom_T.csv", "w", newline="") as f:
        wri = csv.writer(f); wri.writerow(["clip_id", "T_e"]); wri.writerows(rows_T)
    return root

def load_synth(path):
    z = np.load(path, allow_pickle=False); return {k: z[k] for k in z.files}

def _selftest_s2():
    vids = make_world(8, seed=1)
    for v in vids:
        T = len(v["frames"]); assert v["frames"].shape == (T, 64, 64, 3) and v["boxes"].shape == (T, v["n_people"], 4)
        assert (v["onset_s"] is None) == (v["category"] == "Normal")
        if v["onset_s"] is not None:                                     # known answer: the follower really gets closer during the precursor
            t0, t1 = int(v["precursor_start_s"] * SYNTH_FPS), int(v["onset_s"] * SYNTH_FPS) - 1
            d = lambda t: np.linalg.norm(v["boxes"][t, 0, :2] - v["boxes"][t, 1, :2])
            assert d(t1) < d(t0), "the planted precursor must reduce the distance"
    assert np.mean([v["frames"].mean() for v in vids if v["dataset"] == "ucf_crime"]) > np.mean([v["frames"].mean() for v in vids if v["dataset"] == "extranom"]), "planted style shortcut missing"
    print("S2 self-test ok:", len(vids), "worlds, planted precursor and style shortcut present")

_selftest_s2()

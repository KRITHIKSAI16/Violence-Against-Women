# %% [markdown]
# ## S2. Data: manifests for the three datasets, audit (module M1)
#
# **BEFORE RUNNING THIS CELL: NOTHING TO CHANGE (IT ONLY DEFINES THE BUILDERS AND SELF-TESTS THEM). THE SIX CATEGORY FOLDERS MUST SIT DIRECTLY INSIDE VAW/violence, NEXT TO THE ucf_crime FOLDER.**
# *Why:* every later step keys on one manifest. The audit exposes things that decide the design: which clips have audio (O3),
# how fps / resolution differ by source (the style shortcut, I3), duplicates (leakage), and the missing Normal clips (I2).
# Layout expected under `DRIVE_ROOT/DATA_DIR` (shared drive `VAW`, folder `violence`): the six ExtrAnom category folders directly inside it (`<Category>/*.mp4`, Normal included),
# plus `ucf_crime/` (filled automatically from Kaggle by the driver), optionally `xd_violence/{train,test}/*.mp4` + `annotations.txt`, optionally `holdout_clips.txt`. **(verify at first run)**
#
# **BEFORE RUNNING THIS CELL: NOTHING TO CHANGE.** It only defines the manifest builders and runs a self-test on synthetic clips (CPU).

# %%
import cv2, re

EXTRANOM_PAPER = dict(total=1001, normal=500)                   # arXiv 2605.25806 (verified in the spec)
EXTRANOM_REPO_COUNTS = dict(Normal=294, Harassment=188, Chain_Snatching=176, Kidnapping=73, Stalking=39, Assassination=23)   # STATUS_REPORT section 4
# held-out ExtrAnom clips (configs/holdout_clips.txt in the repo); a copy on Drive named holdout_clips.txt overrides this
EXTRANOM_HOLDOUT = """Assassination_v1 Assassination_v10 Assassination_v2 Assassination_v23 Assassination_v4 Chain_Snatching_v1 Chain_Snatching_v13
Chain_Snatching_v14 Chain_Snatching_v2 Chain_Snatching_v26 Harassment_v24 Harassment_v3 Harassment_v30 Harassment_v35 Harassment_v5 Kidnapping_v28
Kidnapping_v30 Kidnapping_v36 Kidnapping_v41 Normal_v1 Normal_v11 Normal_v22 Normal_v6 Stalking_v11 Stalking_v3 Stalking_v36 Stalking_v9""".split()
# XD-Violence label codes inside file names: A normal; B1 Fighting; B2 Shooting; B4 Riot; B5 Abuse; B6 Car accident; G Explosion  (verify on the real files)
XD_CODES = {"A": "Normal", "B1": "Fighting", "B2": "Shooting", "B4": "Riot", "B5": "Abuse", "B6": "CarAccident", "G": "Explosion"}
VIDEO_EXT = (".mp4", ".avi", ".mkv", ".mov", ".webm")
OTHER_TIME_FIELDS = ("onset_s",)


def probe_video(path):
    """fps, size, duration, frames via OpenCV; ffprobe adds the audio flag when available. Never raises: errors go into `error`."""
    out = dict(fps=None, width=None, height=None, duration_s=None, frame_count=None, has_audio=None, error=None)
    try:
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise ValueError("cannot open")
        fps = cap.get(cv2.CAP_PROP_FPS); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        out.update(fps=round(float(fps), 3), width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), frame_count=n)
        out["duration_s"] = round(n / fps, 3) if fps and fps > 0 else None
        ok, _ = cap.read(); cap.release()
        if not ok:
            raise ValueError("first frame could not be decoded (AV1?)")
    except Exception as e:
        out["error"] = str(e)[:100]
    if shutil.which("ffprobe"):
        try:
            r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(path)],
                               capture_output=True, text=True, timeout=30)
            out["has_audio"] = bool(r.stdout.strip())
        except Exception:
            pass
    return out


def dhash64(path, frame_at=0.5):
    """64-bit difference hash of the frame at `frame_at` of the clip (near-duplicate groups; same idea as the repo's edgecases.py)."""
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if n > 1:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * frame_at))
    ok, fr = cap.read(); cap.release()
    if not ok:
        return None
    g = cv2.resize(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), (9, 8), interpolation=cv2.INTER_AREA)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def _hamming(a, b):
    return bin(a ^ b).count("1")


def dup_groups(hashes, max_bits=4, same=()):
    """{clip_id: group_id}: clips whose hashes differ in <= max_bits bits share a group (union-find). None hashes stay alone. `same`: id pairs known to be one video."""
    ids = [k for k, h in hashes.items() if h is not None]
    parent = {k: k for k in ids}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for a in range(len(ids)):
        for b in range(a + 1, len(ids)):
            if _hamming(hashes[ids[a]], hashes[ids[b]]) <= max_bits:
                parent[find(ids[a])] = find(ids[b])
    for a, b in same:
        if a != b and a in parent and b in parent:
            parent[find(a)] = find(b)
    roots = {}
    out = {}
    for k in hashes:
        r = find(k) if k in parent else k
        out[k] = roots.setdefault(r, f"g{len(roots)}")
    return out


def _videos(folder):
    folder = Path(folder)
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in VIDEO_EXT) if folder.exists() else []


def klass(dataset, category, cfg):
    """'violent' | 'normal' | 'other' (an anomaly that is not interpersonal violence: kept out of positives, I12)."""
    if "normal" in category.lower():          # any folder name containing "normal" (Kaggle UCF mirrors name them differently)
        return "normal"
    key = dict(extranom="extranom", xd_violence="xd", ucf_crime="ucf")[dataset]
    return "violent" if category in cfg["POSITIVE_CLASSES"][key] else "other"


EXTRANOM_CATEGORIES = ["Assassination", "Chain_Snatching", "Harassment", "Kidnapping", "Normal", "Stalking"]
_MISSPELT = {"harrasment": "harassment", "harassement": "harassment", "harasment": "harassment", "chainsnatch": "chainsnatching"}
_letters = lambda s: re.sub(r"[^a-z]", "", str(s).lower())


def canonical_category(name):
    """'CHAIN SNATCHING' / 'chain-snatching' -> 'Chain_Snatching'. Unknown names are returned unchanged (they become klass 'other' and are printed)."""
    k = _letters(name); k = _MISSPELT.get(k, k)
    return next((c for c in EXTRANOM_CATEGORIES if _letters(c) == k), str(name))


def canonical_clip_id(name):
    """'Assassination_v4 (1).mp4' / 'CHAIN SNATCHING v13' -> 'Assassination_v4' / 'Chain_Snatching_v13'; None when it is not an ExtrAnom clip name."""
    m = re.match(r"^\s*([A-Za-z][A-Za-z _\-]*?)[ _\-]*v0*(\d+)(?!\d)", str(name), re.I)
    cat = canonical_category(m.group(1)) if m else None
    return f"{cat}_v{int(m.group(2))}" if cat in EXTRANOM_CATEGORIES else None


NON_CATEGORY_DIRS = {"ucf_crime", "xd_violence", "labels", "_kaggle", "_kaggle_cache"}      # sit beside the ExtrAnom category folders inside `violence/`


def build_extranom(root, cfg):
    """`root` is the `violence` folder itself: every sub-folder that is not a dataset folder is one ExtrAnom category."""
    holdout = set(EXTRANOM_HOLDOUT)
    hp = Path(root) / "holdout_clips.txt"
    if hp.exists():
        holdout = {l.strip() for l in hp.read_text().splitlines() if l.strip() and not l.startswith("#")}
    rows, used = [], set()
    for cdir in sorted(p for p in Path(root).glob("*") if p.is_dir() and p.name not in NON_CATEGORY_DIRS and not p.name.startswith(".")):
        for v in sorted(_videos(cdir), key=lambda v: (v.stem != canonical_clip_id(v.stem), v.name)):      # an exact name wins the id over 'v4 (1)'
            cid = canonical_clip_id(v.stem) or v.stem
            if cid in used:                                                                                # two files with one clip number: keep both, the second under its raw name
                cid = v.stem if v.stem not in used else f"{cdir.name}__{v.stem}"
            used.add(cid)
            rows.append(dict(clip_id=cid, source_stem=v.stem, dataset="extranom", category=canonical_category(cdir.name), path=str(v),
                             split="test" if canonical_clip_id(v.stem) in holdout else "train", has_time_labels=False))
    return rows


def build_xd(root, cfg):
    """File name carries the label: '..._label_B2-0-0.mp4'; split = folder train/test. Test frame labels from annotations.txt:
    '<video> start end start end ...' (frame indices, 24 fps in the original release -> converted with the probed fps)."""
    rows, ann = [], {}
    ap = Path(root) / "annotations.txt"
    if ap.exists():
        for line in ap.read_text().splitlines():
            p = line.split()
            if len(p) >= 3:
                ann[Path(p[0]).stem] = [(int(p[i]), int(p[i + 1])) for i in range(1, len(p) - 1, 2)]
    for split in ("train", "test"):
        for v in _videos(Path(root) / split):
            m = re.search(r"label_([A-Za-z0-9\-]+)", v.stem)
            codes = [c for c in (m.group(1).split("-") if m else []) if c and c != "0"]
            cats = [XD_CODES.get(c, f"code_{c}") for c in codes] or ["Normal"]
            cat = next((c for c in cats if c in cfg["POSITIVE_CLASSES"]["xd"]), cats[0])    # a video may carry several codes
            rows.append(dict(clip_id=v.stem, dataset="xd_violence", category=cat, all_categories=cats, path=str(v), split=split,
                             has_time_labels=(split == "test" and v.stem in ann), frame_intervals=ann.get(v.stem)))
    return rows


UCF_AUG = re.compile(r"^(.+_x264)A$")                      # 'Shooting008_x264A' is an altered copy of 'Shooting008_x264'


def source_video(clip_id):
    """The original a clip was made from: an augmented copy must always share a fold with its source."""
    m = UCF_AUG.match(clip_id); return m.group(1) if m else clip_id


def build_ucf(root, cfg):
    """Class = folder name. Official test list `Anomaly_Test.txt`; test temporal annotations `Abuse028_x264.mp4  Abuse  165 240 -1 -1` (30 fps frames)."""
    test = set()
    tp = Path(root) / "Anomaly_Test.txt"
    if tp.exists():
        test = {Path(l.strip().split()[0]).stem for l in tp.read_text().splitlines() if l.strip()}
    ann = {}
    ap = Path(root) / "Temporal_Anomaly_Annotation_for_Testing_Videos.txt"
    if ap.exists():
        for line in ap.read_text().splitlines():
            p = line.split()
            if len(p) >= 6:
                iv = [(int(p[i]), int(p[i + 1])) for i in (2, 4) if int(p[i]) >= 0]
                ann[Path(p[0]).stem] = iv
    rows, seen = [], set()
    for v in _videos(root):                               # class = the folder that directly holds the video (works for nested Kaggle layouts)
        if v.stem in seen or (UCF_AUG.match(v.stem) and not cfg.get("UCF_AUGMENTED")):       # the same video in a second folder / an altered copy of another video
            continue
        seen.add(v.stem)
        rows.append(dict(clip_id=v.stem, source_stem=v.stem, dataset="ucf_crime", category=v.parent.name, path=str(v),
                         split="test" if v.stem in test else "train", has_time_labels=v.stem in ann, frame_intervals=ann.get(v.stem)))
    return rows


def count_videos(folder):
    return len(_videos(folder))


def download_ucf_kaggle(dest, handle, log=print):
    """Download the UCF-Crime Kaggle mirror straight into `dest` (= violence/ucf_crime). Skips when `dest` already holds videos.
    Needs Kaggle credentials: Colab secrets KAGGLE_USERNAME and KAGGLE_KEY (or the same environment variables). Returns the number of videos found."""
    dest = Path(dest); dest.mkdir(parents=True, exist_ok=True)
    if count_videos(dest):
        log(f"UCF-Crime: {count_videos(dest)} videos already in {dest}, download skipped"); return count_videos(dest)
    for k in ("KAGGLE_USERNAME", "KAGGLE_KEY"):
        if not os.environ.get(k):
            try:
                from google.colab import userdata
                os.environ[k] = userdata.get(k)
            except Exception:
                pass
    if not (os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY")) and not (Path.home() / ".kaggle" / "kaggle.json").exists():
        raise RuntimeError("no Kaggle credentials: add Colab secrets KAGGLE_USERNAME and KAGGLE_KEY (key icon in the left bar, notebook access on), then rerun")
    import kagglehub
    cache = dest / "_kaggle"; os.environ["KAGGLEHUB_CACHE"] = str(cache)       # download lands inside the shared drive, no second copy on the small Colab disk
    got = Path(kagglehub.dataset_download(handle)); log(f"UCF-Crime downloaded to {got}")
    for item in got.iterdir():                                                # lift the dataset's top level into ucf_crime/ so class folders sit directly under it
        t = dest / item.name
        if not t.exists():
            shutil.move(str(item), str(t))
    shutil.rmtree(cache, ignore_errors=True)
    n = count_videos(dest)
    if n == 0:
        top = sorted(p.name for p in dest.iterdir())[:12]
        log(f"WARNING: no video files in {dest} after the download (top level: {top}). The Kaggle mirror may hold extracted frames, not videos: check the layout before running.")
    return n


def cap_per_split(rows, cfg):
    """Apply MAX_VIDEOS deterministically (sorted ids, evenly spaced) so reruns pick the same subset."""
    lim = cfg["MAX_VIDEOS"]; out = []
    for ds, key_tr, key_te in (("extranom", "extranom", "extranom"), ("xd_violence", "xd_violence_train", "xd_violence_test"), ("ucf_crime", "ucf_train", "ucf_test")):
        for split, key in (("train", key_tr), ("test", key_te)):
            sub = sorted((r for r in rows if r["dataset"] == ds and r["split"] == split), key=lambda r: r["clip_id"])
            n = lim.get(key)
            if n is not None and len(sub) > n:
                sub = [sub[i] for i in np.linspace(0, len(sub) - 1, n).round().astype(int)]
            out += sub
    return out


def extranom_missing_normal(rows):
    """Compare ExtrAnom counts with the paper (I2). Returns a dict with counts and the number of Normal clips missing."""
    cnt = collections.Counter(r["category"] for r in rows if r["dataset"] == "extranom")
    tot = sum(cnt.values())
    return dict(counts=dict(cnt), total=tot, normal=cnt.get("Normal", 0), missing_normal=max(0, EXTRANOM_PAPER["normal"] - cnt.get("Normal", 0)),
                normal_share=round(cnt.get("Normal", 0) / max(tot, 1), 3))


def select_known(rows, onset_ids):
    """LABEL_SCOPE 'known': Normal clips + violent clips with a dataset annotation or a human start time. Returns (kept rows, {(dataset, reason): dropped})."""
    kept, dropped = [], collections.Counter()
    for r in rows:
        if r["klass"] == "normal" or (r["klass"] == "violent" and (r.get("frame_intervals") or r["clip_id"] in onset_ids)):
            kept.append(r)
        else:
            dropped[(r["dataset"], "violent, no confirmed start time" if r["klass"] == "violent" else f"not interpersonal violence ({r['category']})")] += 1
    return kept, dict(dropped)


def build_manifest(raw_root, cfg, probe=True, onset_ids=None, log=print):
    """`raw_root` = DRIVE_ROOT/DATA_DIR (the `violence` folder). `onset_ids`: clip ids with a human start time (used by LABEL_SCOPE 'known')."""
    raw_root = Path(raw_root); rows = []
    if cfg["DATASETS"]["extranom"]: rows += build_extranom(raw_root, cfg)
    if cfg["DATASETS"]["xd_violence"]: rows += build_xd(raw_root / "xd_violence", cfg)
    if cfg["DATASETS"]["ucf_crime"]: rows += build_ucf(raw_root / "ucf_crime", cfg)
    for r in rows:
        r["klass"] = klass(r["dataset"], r["category"], cfg)
    odd = sorted({r["category"] for r in rows if r["dataset"] == "extranom" and r["category"] not in EXTRANOM_CATEGORIES})
    if odd:
        log(f"S2 WARNING: unknown category folders {odd}: their clips are not used as violent or normal")
    if cfg.get("LABEL_SCOPE") == "known":
        rows, dropped = select_known(rows, set(onset_ids or ()))
        for (ds, why), n in sorted(dropped.items()):
            log(f"S2 left out: {n} {ds} clips, {why}")
    rows = cap_per_split(rows, cfg)
    for r in rows:
        if probe:
            r.update(probe_video(r["path"]))
    if probe:
        hs = {r["clip_id"]: dhash64(r["path"]) if not r.get("error") else None for r in rows}
        g = dup_groups(hs, same=[(r["clip_id"], source_video(r["clip_id"])) for r in rows])
        for r in rows:
            r["dup_group"] = f"{r['dataset']}:{g[r['clip_id']]}"
    return rows


def audit_table(rows):
    """Per dataset x class: counts, audio share, fps / resolution spread, duration, errors, duplicate groups."""
    import pandas as pd
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    g = df.groupby(["dataset", "klass"])
    t = g.agg(n=("clip_id", "count"),
              audio=("has_audio", lambda s: "n/a" if s.isna().all() else f"{100*s.fillna(False).astype(bool).mean():.0f}%"),
              fps_med=("fps", "median"), w_med=("width", "median"), h_med=("height", "median"),
              dur_med=("duration_s", "median"), errors=("error", lambda s: int(s.notna().sum())),
              dup_groups=("dup_group", "nunique") if "dup_group" in df else ("clip_id", "count"))
    return t.reset_index()

# ---- self-test on a synthetic dataset tree (real tiny videos) ----
def _write_video(path, n=20, size=(64, 48), fps=10, seed=0, text_shift=0):
    path.parent.mkdir(parents=True, exist_ok=True)
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    rng = np.random.RandomState(seed)
    base = rng.randint(0, 255, (size[1], size[0], 3)).astype(np.uint8)
    for i in range(n):
        w.write(np.roll(base, i + text_shift, axis=1))
    w.release()

def _selftest_s2():
    import tempfile
    cfg = copy.deepcopy(CONFIG); cfg["DATASETS"].update(extranom=True, xd_violence=True, ucf_crime=True); cfg["LABEL_SCOPE"] = "all"; cfg["UCF_AUGMENTED"] = False
    cfg["MAX_VIDEOS"] = dict(extranom=None, xd_violence_train=600, xd_violence_test=800, ucf_train=600, ucf_test=290)     # the test must not depend on the caps you set for a real run
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        for i, (cat, n) in enumerate([("Normal", 3), ("Stalking", 2), ("Harassment", 2)]):
            for k in range(n): _write_video(d / cat / f"{cat}_v{k}.mp4", seed=10 * i + k)
        _write_video(d / "xd_violence/train/A.Movie__#01_label_B5-0-0.mp4", seed=50)
        _write_video(d / "xd_violence/train/B.Movie__#01_label_B6-0-0.mp4", seed=51)
        _write_video(d / "xd_violence/test/C.Movie__#01_label_A.mp4", seed=52)
        (d / "xd_violence/annotations.txt").write_text("A.Movie__#01_label_B5-0-0.mp4 3 9\n")
        _write_video(d / "ucf_crime/Assault/Assault001_x264.mp4", seed=60)
        _write_video(d / "ucf_crime/NormalVideos/Normal_Videos_001_x264.mp4", seed=61)
        _write_video(d / "ucf_crime/Assault/Assault002_x264.mp4", seed=60)       # same pixels as 001: must group as a duplicate
        (d / "ucf_crime/Anomaly_Test.txt").write_text("Assault/Assault002_x264.mp4\n")
        (d / "ucf_crime/Temporal_Anomaly_Annotation_for_Testing_Videos.txt").write_text("Assault002_x264.mp4  Assault  4 9 -1 -1\n")
        assert download_ucf_kaggle(d / "ucf_crime", "unused/handle", log=lambda *a: None) == 3, "a folder that already holds videos must not trigger a download"
        rows = build_manifest(d, cfg)
        by = {r["clip_id"]: r for r in rows}
        assert len(rows) == 7 + 3 + 3, len(rows)
        assert by["B.Movie__#01_label_B6-0-0"]["klass"] == "other", "car accident must not be a positive (I12)"
        assert by["A.Movie__#01_label_B5-0-0"]["klass"] == "violent" and by["C.Movie__#01_label_A"]["klass"] == "normal"
        assert by["Assault002_x264"]["split"] == "test" and by["Assault002_x264"]["frame_intervals"] == [(4, 9)]
        assert by["Assault001_x264"]["dup_group"] == by["Assault002_x264"]["dup_group"], "duplicate videos must share a group"
        assert by["Stalking_v0"]["dup_group"] != by["Stalking_v1"]["dup_group"]
        assert by["Stalking_v0"]["fps"] == 10.0 and by["Stalking_v0"]["width"] == 64
        cfg2 = copy.deepcopy(cfg); cfg2["MAX_VIDEOS"]["extranom"] = 4
        capped = cap_per_split(rows, cfg2)           # the cap is per split; Normal_v1 is in the built-in holdout list so it is a test clip
        assert sum(r["dataset"] == "extranom" and r["split"] == "train" for r in capped) == 4
        assert sum(r["dataset"] == "extranom" and r["split"] == "test" for r in capped) == 1
    # names as they really are on the shared drive: upper case, spaces, '(1)' copies, augmented UCF copies, other UCF classes
    assert [canonical_category(c) for c in ("CHAIN SNATCHING", "HARASSMENT", "chain-snatching", "NORMAL", "Misc")] == ["Chain_Snatching", "Harassment", "Chain_Snatching", "Normal", "Misc"]
    assert canonical_clip_id("Assassination_v4 (1)") == "Assassination_v4" and canonical_clip_id("CHAIN SNATCHING v013.mp4") == "Chain_Snatching_v13" and canonical_clip_id("Fighting003_x264") is None
    with tempfile.TemporaryDirectory() as d:
        d = Path(d); touch = lambda p: (p.parent.mkdir(parents=True, exist_ok=True), p.write_bytes(b""))
        for f in ("ASSASSINATION/Assassination_v4 (1).mp4", "ASSASSINATION/Assassination_v11.mp4", "CHAIN SNATCHING/Chain_Snatching_v1.mp4", "CHAIN SNATCHING/Chain_Snatching_v1 (1).mp4",
                  "NORMAL/Normal_v5.mp4", "ucf_crime/P/Fighting/Fighting003_x264.mp4", "ucf_crime/Aug/Fighting/Fighting003_x264A.mp4", "ucf_crime/All/Fighting/Fighting003_x264.mp4",
                  "ucf_crime/P/Fighting/Fighting009_x264.mp4", "ucf_crime/P/Arson/Arson001_x264.mp4", "ucf_crime/N/Normal_Videos_for_Event_Recognition/Normal_Videos_003_x264.mp4"):
            touch(d / f)
        (d / "ucf_crime/Temporal_Anomaly_Annotation_for_Testing_Videos.txt").write_text("Fighting003_x264.mp4  Fighting  60 90 -1 -1\nArson001_x264.mp4  Arson  60 90 -1 -1\n")
        c3 = copy.deepcopy(cfg); c3["DATASETS"]["xd_violence"] = False; quiet = lambda *a: None
        al = {r["clip_id"]: r for r in build_manifest(d, c3, probe=False, log=quiet)}
        assert sorted(k for k, r in al.items() if r["dataset"] == "extranom" and r["klass"] == "violent") == ["Assassination_v11", "Assassination_v4", "Chain_Snatching_v1", "Chain_Snatching_v1 (1)"], sorted(al)
        assert al["Assassination_v4"]["split"] == "test" and al["Assassination_v4"]["source_stem"] == "Assassination_v4 (1)" and al["Normal_v5"]["klass"] == "normal"
        assert "Fighting003_x264A" not in al and al["Normal_Videos_003_x264"]["klass"] == "normal" and al["Arson001_x264"]["klass"] == "other" and len(al) == 9, sorted(al)
        c3["LABEL_SCOPE"] = "known"; kn = {r["clip_id"] for r in build_manifest(d, c3, probe=False, onset_ids={"Assassination_v4"}, log=quiet)}
        assert kn == {"Assassination_v4", "Normal_v5", "Fighting003_x264", "Normal_Videos_003_x264"}, kn
    g = dup_groups({"Shooting008_x264": 0, "Shooting008_x264A": 2**40 - 1, "x": 2**64 - 1}, same=[("Shooting008_x264A", "Shooting008_x264")])
    assert g["Shooting008_x264"] == g["Shooting008_x264A"] != g["x"], "an altered copy must share its source's group even when the frames look different"
    # the repo's counts reproduce the missing-Normal finding (I2)
    fake = [dict(dataset="extranom", category=c) for c, n in EXTRANOM_REPO_COUNTS.items() for _ in range(n)]
    m = extranom_missing_normal(fake)
    assert m["total"] == 793 and m["missing_normal"] == 206 and abs(m["normal_share"] - 0.371) < 1e-3, m
    return audit_table(rows), m

_aud, _miss = _selftest_s2()
print(_aud.to_string(index=False))
print(f"S2 OK  ExtrAnom repo counts -> total {_miss['total']}, Normal {_miss['normal']} ({100*_miss['normal_share']:.0f}%), "
      f"~{_miss['missing_normal']} Normal clips missing vs the paper (I2); cars / explosions excluded from positives; real drive folder names, '(1)' copies and augmented copies handled")

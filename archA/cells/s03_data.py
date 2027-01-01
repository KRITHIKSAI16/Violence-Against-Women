# %% [markdown]
# ## S3. Data: manifest, audit, splits, onset labels
#
# **BEFORE RUNNING THIS CELL: NOTHING TO CHANGE (S1 DECIDES WHICH DATASETS ARE ON). FOLDERS EXPECTED IN DRIVE_ROOT/DATA_DIR: THE SIX EXTRANOM CATEGORY FOLDERS (Assassination ... Stalking, Normal); ucf_crime/ (OFFICIAL FILE NAMES, WITH Anomaly_Train.txt, Anomaly_Test.txt AND THE TEMPORAL ANNOTATION FILE); virat/ (ONLY IF DATASETS.virat). TIER A ONSETS: DRIVE_ROOT/RESULTS_DIR/labels/extranom_T.csv (clip_id,T_e). TIER B: labels/tierB_onsets.csv.**
# *Why:* the unit of splitting is the **video**; identical or near-identical videos stay together; the UCF official test videos and the ExtrAnom holdout list are the test split and are touched once (S16 `final_test`). The audit answers the open questions of the spec before anything is trained:
# how many clips are long enough for the 20-30 s centring baseline and for 10 s / 60 s leads (ExtrAnom clips are short: median 9.4 s on the local sample, 1 of 23 non-Normal clips >= 60 s), how many Tier A onsets exist, and whether Normal footage per resolution bucket is thin enough to justify adding VIRAT.
# This is the **only** place that reads label files; label-free code (S6-S9, stage 1-2) never calls `read_onsets` (a test checks the source text).

# %%
VIDEO_EXT = (".mp4", ".avi", ".mkv", ".mov", ".webm", ".synth.npz")
UCF_CLASSES = ["Abuse", "Arrest", "Arson", "Assault", "Burglary", "Explosion", "Fighting", "RoadAccidents", "Robbery", "Shooting", "Shoplifting", "Stealing", "Vandalism", "Normal"]
EXTRANOM_CLASSES = ["Assassination", "Chain_Snatching", "Harassment", "Kidnapping", "Normal", "Stalking"]
MANIFEST_COLS = ["video_id", "dataset", "path", "category", "fps", "width", "height", "duration_s", "split", "dup_group", "is_positive", "has_onset", "onset_s",
                 "onset_tier", "label_source", "camera_id", "res_bucket"]

def probe_video(path):
    """(fps, width, height, duration_s). Synthetic worlds are read from the npz; real files through OpenCV, ffprobe as fallback."""
    p = str(path)
    if p.endswith(".synth.npz"):
        z = np.load(p, allow_pickle=False); fr = z["frames"]; fps = float(z["fps"]); return fps, fr.shape[2], fr.shape[1], len(fr) / fps
    import cv2
    cap = cv2.VideoCapture(p); fps = cap.get(cv2.CAP_PROP_FPS) or 0.0; n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)); cap.release()
    if fps > 0 and n > 0 and w > 0:
        return float(fps), w, h, float(n / fps)
    try:                                                                   # AV1 or odd containers: ffprobe
        o = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,r_frame_rate,duration", "-of", "json", p],
                           capture_output=True, text=True, timeout=30).stdout
        s = json.loads(o)["streams"][0]; a, b = s["r_frame_rate"].split("/"); return float(a) / float(b), int(s["width"]), int(s["height"]), float(s["duration"])
    except Exception as e:
        raise RuntimeError(f"cannot probe {p}: {e}")

def res_bucket(height, edges):
    """Resolution bucket id: index of the first edge >= height (edges e.g. [240, 480, 720]); len(edges) = above the last."""
    return int(sum(height > e for e in edges))

def _is_video(p):
    return str(p).lower().endswith(VIDEO_EXT)

def ucf_category(path):
    """UCF-Crime category from the folder names or the file name (Abuse001_x264.mp4, Normal_Videos_001_x264.mp4, Testing_Normal_Videos_Anomaly/...)."""
    parts = [x for x in Path(path).parts]
    for part in reversed(parts[:-1]):
        for c in UCF_CLASSES:
            if part == c or part.startswith(c + "_") or part.lower() == c.lower():
                return c
        if "normal" in part.lower():
            return "Normal"
    name = Path(path).name
    if name.lower().startswith(("normal", "testing_normal")):
        return "Normal"
    m = re.match(r"([A-Za-z]+?)(\d+)", name)
    if m:
        for c in UCF_CLASSES:
            if m.group(1).lower() == c.lower():
                return c
    return "Unknown"

def scan_videos(cfg, data_root):
    """List (dataset, path, category) for every enabled dataset. ExtrAnom: category folders directly in data_root; UCF: data_root/ucf_crime/**; VIRAT: data_root/virat/** (all Normal)."""
    data_root = Path(data_root); rows = []
    if cfg["DATASETS"]["extranom"]:
        key = lambda s: "".join(ch for ch in s.lower() if ch.isalnum())          # Drive has "CHAIN SNATCHING" for Chain_Snatching
        names = {key(c): c for c in EXTRANOM_CLASSES}
        for d in sorted(data_root.iterdir()) if data_root.is_dir() else []:
            c = names.get(key(d.name))
            for p in sorted(d.rglob("*")) if c and d.is_dir() else []:
                if p.is_file() and _is_video(p):
                    rows.append(("extranom", str(p), c))
    if cfg["DATASETS"]["ucf_crime"] and (data_root / "ucf_crime").exists():
        for p in sorted((data_root / "ucf_crime").rglob("*")):
            if p.is_file() and _is_video(p):
                rows.append(("ucf_crime", str(p), ucf_category(p)))
    if cfg["DATASETS"]["virat"] and (data_root / "virat").exists():
        for p in sorted((data_root / "virat").rglob("*")):
            if p.is_file() and _is_video(p):
                rows.append(("virat", str(p), "Normal"))
    return rows

def make_holdout(rows, seed=0, frac=0.15):
    """ExtrAnom test clips from scan_videos rows: a seeded `frac` of EVERY category (at least 1), so no class is missing from the test split."""
    rng = np.random.RandomState(seed); by_cat = collections.defaultdict(list)
    for ds, p, c in rows:
        if ds == "extranom": by_cat[c].append(Path(p).name.split(".")[0])
    return sorted(str(v) for c in sorted(by_cat) for v in rng.choice(sorted(by_cat[c]), size=max(int(round(frac * len(by_cat[c]))), 1), replace=False))

def _file_fingerprint(path):
    """size + md5 of the first 64 KB: identical files (re-uploads) share it."""
    try:
        with open(path, "rb") as f:
            return f"{os.path.getsize(path)}_{hashlib.md5(f.read(65536)).hexdigest()[:12]}"
    except Exception:
        return Path(path).name

def build_dup_groups(df):
    """Group identical files (fingerprint) and near-duplicates (same dataset, category, size, fps and duration within 0.05 s). Returns an int array."""
    parent = list(range(len(df)))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    def union(a, b):
        parent[find(a)] = find(b)
    seen = {}
    for i, fp in enumerate(df["_fp"]):
        if fp in seen: union(i, seen[fp])
        else: seen[fp] = i
    key = {}
    for i, r in enumerate(df.itertuples()):
        k = (r.dataset, r.category, r.width, r.height, round(r.fps, 1), round(r.duration_s / 0.05))
        if k in key: union(i, key[k])
        else: key[k] = i
    return np.array([find(i) for i in range(len(df))])

def assign_splits(df, cfg, test_names=None, holdout_ids=None, seed=0):
    """Video-level split. test: UCF official test list, ExtrAnom holdout list; VIRAT and the rest: grouped random train/val(/test for VIRAT). A dup group is never split."""
    rng = np.random.RandomState(seed); test_names = set(test_names or []); holdout_ids = set(holdout_ids or [])
    split = np.array(["train"] * len(df), dtype=object)
    for i, r in enumerate(df.itertuples()):
        if (r.dataset == "ucf_crime" and Path(r.path).name in test_names) or (r.dataset == "extranom" and (r.video_id in holdout_ids or Path(r.path).name in holdout_ids)):
            split[i] = "test"
    df = df.copy(); df["split"] = split
    # a dup group containing a test video goes entirely to test
    tg = set(df.loc[df.split == "test", "dup_group"]); df.loc[df.dup_group.isin(tg), "split"] = "test"
    free = df[df.split != "test"]
    for (ds, cat), g in free.groupby(["dataset", "category"]):
        groups = np.array(sorted(g.dup_group.unique())); rng.shuffle(groups)
        n_val = max(1 if len(groups) >= 4 else 0, int(round(cfg["VAL_FRAC"] * len(groups))))
        n_test = max(1, int(round(0.15 * len(groups)))) if ds == "virat" and len(groups) >= 6 else 0
        val_g, test_g = set(groups[:n_val]), set(groups[n_val:n_val + n_test])
        df.loc[g.index[g.dup_group.isin(val_g)], "split"] = "val"; df.loc[g.index[g.dup_group.isin(test_g)], "split"] = "test"
    return df

def read_onsets(cfg, root, df):
    """The ONLY label reader. Returns {video_id: dict(onset_s, tier, source)}: Tier A (human / dataset) beats Tier B (VLM + change point), Tier B beats nothing.
    Tier A: ExtrAnom start times CSV (clip_id,T_e) and the UCF-Crime temporal annotation file (frames -> seconds). Tier B: CSV clip_id,T_e,confidence (never from this model's surprise).
    Classes in NO_HORIZON_CLASSES (Stalking, Harassment) get no onset on purpose."""
    root = Path(root); out = {}; res = Path(cfg["DRIVE_ROOT"]) / cfg["RESULTS_DIR"]
    def csv_rows(p):
        if not Path(p).exists(): return []
        with open(p, newline="", encoding="utf-8") as f: return list(csv.DictReader(f))
    fps = dict(zip(df.video_id, df.fps)); names = {Path(p).name: v for v, p in zip(df.video_id, df.path)}
    stems = {Path(p).name.split(".")[0]: v for v, p in zip(df.video_id, df.path)}
    for r in csv_rows(res / cfg["TIER_B_CSV"]):
        vid = stems.get(r["clip_id"]) or r["clip_id"]
        if vid in fps and (r.get("T_e") or "").strip() not in ("", "None", "nan"): out[vid] = dict(onset_s=float(r["T_e"]), tier="B", source="vlm")
    for p in [Path(cfg["DRIVE_ROOT"]) / cfg["DATA_DIR"] / "ucf_crime" / cfg["UCF_TEMPORAL"], root / cfg["UCF_TEMPORAL"]]:
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                t = line.split()
                if len(t) >= 6 and t[0] in names:
                    f0 = int(t[2]); vid = names[t[0]]
                    if f0 >= 0 and fps.get(vid, 0) > 0: out[vid] = dict(onset_s=f0 / fps[vid], tier="A", source="dataset")
            break
    for r in csv_rows(res / cfg["EXTRANOM_T_CSV"]):
        vid = stems.get(r["clip_id"]) or r["clip_id"]
        if vid in fps and (r.get("T_e") or "").strip() not in ("", "None", "nan"): out[vid] = dict(onset_s=float(r["T_e"]), tier="A", source="human")
    cat = dict(zip(df.video_id, df.category))
    return {v: o for v, o in out.items() if cat.get(v) not in cfg["NO_HORIZON_CLASSES"] and 0 <= o["onset_s"] <= df.set_index("video_id").loc[v, "duration_s"]}

def build_manifest(cfg, data_root, probe=probe_video, test_names=None, holdout_ids=None, results_root=None):
    """Scan, probe, group duplicates, split, attach onsets. Returns the manifest DataFrame (MANIFEST_COLS)."""
    import pandas as pd
    rows = scan_videos(cfg, data_root); mv = cfg["MAX_VIDEOS"]; keep = []; cnt = collections.Counter()
    for ds, p, c in rows:                                                  # MAX_VIDEOS caps per dataset (all categories kept in proportion by sorted order)
        cap = mv.get(ds)
        if cap is not None and cnt[ds] >= cap: continue
        keep.append((ds, p, c)); cnt[ds] += 1
    recs = []
    for ds, p, c in keep:
        try: fps, w, h, dur = probe(p)
        except Exception as e: print("skip", p, e); continue
        vid = Path(p).name.split(".")[0]; vid = vid if ds == "extranom" else f"{ds}_{vid}"
        pos = c in cfg["POSITIVE_CLASSES"].get(ds, [])
        recs.append(dict(video_id=vid, dataset=ds, path=p, category=c, fps=fps, width=w, height=h, duration_s=dur, is_positive=bool(pos), _fp=_file_fingerprint(p),
                         camera_id=f"{ds}_{vid}" if ds != "virat" else f"virat_{vid.split('_')[1] if '_' in vid else vid}",
                         res_bucket=res_bucket(h, cfg["VIRAT_AUDIT"]["res_buckets"])))
    df = pd.DataFrame(recs)
    if df.empty: raise RuntimeError("no videos found: check DRIVE_ROOT/DATA_DIR and the S1 dataset switches")
    assert df.video_id.is_unique, "video ids must be unique"
    df["dup_group"] = build_dup_groups(df); df = assign_splits(df, cfg, test_names, holdout_ids, seed=cfg["SEEDS"][0])
    on = read_onsets(cfg, data_root, df)
    df["has_onset"] = df.video_id.isin(on); df["onset_s"] = df.video_id.map(lambda v: on.get(v, {}).get("onset_s", np.nan))
    df["onset_tier"] = df.video_id.map(lambda v: on.get(v, {}).get("tier", "none")); df["label_source"] = df.video_id.map(lambda v: on.get(v, {}).get("source", ""))
    return df.drop(columns=["_fp"])[MANIFEST_COLS]

def maybe_split_confirm(df, cfg, seed=0):
    """If fewer than MIN_TIER_A_CONFIRM Tier A positives exist outside test, split the UCF test videos with Tier A onsets by video and category: half 'confirm', half stay 'test'."""
    a_nontest = ((df.onset_tier == "A") & (df.split != "test")).sum()
    if a_nontest >= cfg["MIN_TIER_A_CONFIRM"]: return df, False
    rng = np.random.RandomState(seed); df = df.copy()
    cand = df[(df.split == "test") & (df.dataset == "ucf_crime") & (df.onset_tier == "A")]
    for c, g in cand.groupby("category"):
        idx = list(g.index); rng.shuffle(idx); df.loc[idx[: len(idx) // 2], "split"] = "confirm"
    return df, True

def audit_manifest(df, cfg):
    """Counts, lengths, resolution buckets, Tier A, Normal hours per bucket, supported leads, VIRAT recommendation. Returns a dict of tables; prints the answers."""
    import pandas as pd
    a = {}
    a["counts"] = df.groupby(["dataset", "category", "split"]).size().unstack("split", fill_value=0)
    a["length"] = df.groupby("dataset").duration_s.describe(percentiles=[0.5]).round(1)
    pos = df[df.is_positive]
    a["long_share"] = {ds: {f">={L}s": float((g.duration_s >= L).mean()) for L in (20, 30, 60)} for ds, g in pos.groupby("dataset")}
    a["tierA"] = int(((df.onset_tier == "A")).sum()); a["tierB"] = int(((df.onset_tier == "B")).sum())
    nrm = df[(~df.is_positive) & (df.category == "Normal")]
    hrs = nrm.groupby("res_bucket").duration_s.sum() / 3600.0
    a["normal_hours_by_bucket"] = hrs.round(2).to_dict()
    need = [b for b in range(len(cfg["VIRAT_AUDIT"]["res_buckets"]) + 1) if hrs.get(b, 0.0) < cfg["VIRAT_AUDIT"]["min_normal_hours_per_bucket"]]
    a["virat_recommended"] = bool(need) and not cfg["DATASETS"]["virat"]; a["thin_buckets"] = need
    a["bucket_positive_vs_normal"] = pd.crosstab(df.res_bucket, df.is_positive.map({True: "violent", False: "normal"}))
    lead = (pos[pos.has_onset].onset_s).values
    a["supported_lead"] = {f"{L}s": int((lead >= L).sum()) for L in (2, 5, 10, 20, 30, 45, 60)}      # positives with at least L s of pre-onset footage
    a["short_clip_share_below_baseline"] = float((df.duration_s < cfg["CENTRING"]["baseline_s"]).mean())
    print("clips:", len(df), "| hours: %.1f" % (df.duration_s.sum() / 3600), "| Tier A onsets:", a["tierA"], "| Tier B:", a["tierB"])
    print("positives with >= L s before onset:", a["supported_lead"])
    print("share of clips shorter than the centring baseline (%.0f s): %.0f%%" % (cfg["CENTRING"]["baseline_s"], 100 * a["short_clip_share_below_baseline"]),
          "-> centring leans on the train-mean prior for those clips")
    print("Normal hours per resolution bucket:", a["normal_hours_by_bucket"], "| thin buckets:", need)
    if a["virat_recommended"]: print("RECOMMENDATION: Normal footage is thin in the buckets above -> set DATASETS.virat=True (VIRAT is a THIRD source: the style probe and cross-source test are then mandatory).")
    if a["tierA"] < cfg["MIN_TIER_A_CONFIRM"]: print("WARNING: fewer than %d Tier A onsets: discovery will be confirmed on half of the UCF test videos (maybe_split_confirm)." % cfg["MIN_TIER_A_CONFIRM"])
    return a

def check_no_leakage(df):
    """Every video in exactly one split, and no dup group across splits. Raises on violation."""
    assert df.video_id.is_unique, "a video appears twice"
    bad = df.groupby("dup_group").split.nunique(); bad = bad[bad > 1]
    assert bad.empty, f"duplicate groups spread over several splits: {list(bad.index)[:5]}"
    return True

def label_free_modules_clean(source_text, forbidden=("read_onsets", "onset_s", "onset_tier", "has_onset", "TIER_B_CSV", "EXTRANOM_T_CSV")):
    """Source-text check used by the leakage self-test: the listed label names must not appear in label-free code."""
    return [f for f in forbidden if f in source_text]

def code_names(obj):
    """All identifiers and string constants used by a function or class (recursively), from the compiled code; works inside notebooks, where inspect.getsource does not."""
    out = set()
    def walk(code):
        out.update(code.co_names); out.update(code.co_varnames); out.update(c for c in code.co_consts if isinstance(c, str))
        for c in code.co_consts:
            if hasattr(c, "co_names"): walk(c)
    if isinstance(obj, type):
        for v in vars(obj).values():
            if callable(v) and hasattr(v, "__code__"): walk(v.__code__)
    elif hasattr(obj, "__code__"): walk(obj.__code__)
    return out

def _selftest_s3():
    import tempfile, pandas as pd
    cfg = apply_smoke(CONFIG); cfg["DRIVE_ROOT"] = tempfile.mkdtemp(prefix="vaw_s3_"); cfg["DATASETS"]["virat"] = False
    vids = make_world(18, seed=3); root = Path(cfg["DRIVE_ROOT"]) / cfg["DATA_DIR"]; write_world(vids, root)
    res = Path(cfg["DRIVE_ROOT"]) / cfg["RESULTS_DIR"] / "labels"; res.mkdir(parents=True, exist_ok=True)
    shutil.copy2(root / "labels" / "extranom_T.csv", res / "extranom_T.csv")
    df = build_manifest(cfg, root); check_no_leakage(df)
    alt = Path(tempfile.mkdtemp(prefix="vaw_s3_"))
    for folder in ("CHAIN SNATCHING", "HARASSMENT", "other"): (alt / folder).mkdir(); (alt / folder / "a.mp4").write_bytes(b"0")
    assert sorted(r[2] for r in scan_videos(cfg, alt)) == ["Chain_Snatching", "Harassment"], "folder names must match regardless of case and separator"
    rows = [("extranom", f"{c}_v{i}.mp4", c) for c, n in (("Harassment", 40), ("Stalking", 3)) for i in range(n)] + [("ucf_crime", "u.mp4", "Abuse")]
    h = make_holdout(rows, seed=0)
    assert sum(v.startswith("Harassment") for v in h) == 6 and sum(v.startswith("Stalking") for v in h) == 1 and len(h) == 7 and h == make_holdout(rows[::-1], seed=0), "holdout: 15% per category, independent of file order"
    assert set(MANIFEST_COLS) == set(df.columns) and len(df) == 18
    ex = df[(df.dataset == "extranom") & df.is_positive]
    assert ex.has_onset.all() and (ex.onset_tier == "A").all(), "ExtrAnom Tier A onsets must be read from the CSV"
    truth = {v["video_id"]: v["onset_s"] for v in vids if v["onset_s"] is not None and v["dataset"] == "extranom"}
    assert all(abs(r.onset_s - truth[r.video_id]) < 1e-6 for r in ex.itertuples()), "onset values wrong"
    assert not df[(df.dataset == "ucf_crime")].has_onset.any(), "no UCF annotation file was given"
    # duplicates stay together; Stalking/Harassment never get onsets
    d2 = pd.concat([df, df.iloc[[0]].assign(video_id="dupe_of_0", path=df.iloc[0].path)], ignore_index=True); d2["_fp"] = d2.path.map(_file_fingerprint)
    d2["dup_group"] = build_dup_groups(d2); d2 = assign_splits(d2, cfg, seed=1); check_no_leakage(d2)
    assert d2.dup_group.iloc[0] == d2.dup_group.iloc[-1] and d2.split.iloc[0] == d2.split.iloc[-1]
    cfg2 = copy.deepcopy(cfg); cfg2["NO_HORIZON_CLASSES"] = ["Kidnapping"]; assert not read_onsets(cfg2, root, df), "no-horizon classes must get no onset"
    a = audit_manifest(df, cfg)
    assert a["supported_lead"]["2s"] >= a["supported_lead"]["10s"] >= a["supported_lead"]["60s"]
    assert ucf_category("x/Abuse028_x264.mp4") == "Abuse" and ucf_category("x/Testing_Normal_Videos_Anomaly/Normal_Videos_015_x264.mp4") == "Normal"
    assert res_bucket(300, [240, 480, 720]) == 1 and res_bucket(100, [240, 480, 720]) == 0 and res_bucket(1080, [240, 480, 720]) == 3
    assert label_free_modules_clean("x = read_onsets(cfg)") == ["read_onsets"] and label_free_modules_clean("def f(x): return x") == []
    print("S3 self-test ok: manifest, onset reader, leakage and duplicate checks, audit")

_selftest_s3()

# %% [markdown]
# ## S4. Labels: tiers, onsets, horizon targets (module M3)
#
# **BEFORE RUNNING THIS CELL: NOTHING TO CHANGE. START TIMES COME FROM ONSET_FILES IN S1. TO ADD MORE, PUT ANY CSV / XLSX (video name, start time) IN VAW/VAW_results/phase2_known_onsets/labels/ BEFORE S17.**
# *Why:* the whole task is "will violence begin within h seconds?". That needs an onset time T_e per clip.
# **Tier A** = human or dataset-provided (ExtrAnom colab2 start times, UCF-Crime / XD-Violence test annotations, team sheets): used for evaluation and training, weight 1.
# **Tier B** = pseudo-onsets (a signal change-point checked by a vision-language model; both must agree): training only, weight `W_TIER_B`, never in a test metric.
# Horizon targets follow spec section 4.4: positive if the onset falls inside (t, t+h]; masked once the act has begun; fully masked for violent clips with no onset (O1).

# %%
STATUS_ONSET, STATUS_NEG, STATUS_UNKNOWN = "onset", "negative", "unknown"
ONSET_RANK = {"human": 3, "dataset": 3, "vlm": 2, "signal": 1, "rule": 1}


def step_times(t_end, step_s):
    """Step grid 0, step, 2*step, ... < t_end (the time a memory step is taken)."""
    return np.arange(0.0, t_end - 1e-9, step_s)


def horizon_targets(onset_s, t_end, times, horizons, status=None):
    """y (n,H) in {0,1} and mask (n,H) in {0,1} for one clip.

    onset known     : y=1 if t < T_e <= t+h else 0; mask=0 for t >= T_e (act already running)
    negative (e.g. Normal): y=0 everywhere, mask=1 (the whole clip is known violence-free, spec 4.4)
    unknown (violent clip, no T): mask=0 everywhere (no horizon labels, O1)
    """
    t = np.asarray(times, float)[:, None]; H = np.asarray(horizons, float)[None, :]
    n, nh = t.shape[0], H.shape[1]
    status = status or (STATUS_ONSET if onset_s is not None else STATUS_NEG)
    if status == STATUS_UNKNOWN:
        return np.zeros((n, nh)), np.zeros((n, nh))
    if status == STATUS_NEG or onset_s is None:
        return np.zeros((n, nh)), np.ones((n, nh))
    Te = float(onset_s)
    y = ((t < Te) & (Te <= t + H + 1e-9)).astype(float)
    mask = np.broadcast_to((t < Te).astype(float), y.shape).copy()
    return y, mask


def censor_tail(y, mask, times, horizons, t_end):
    """Optional: mask a horizon where t+h runs past the clip end and no onset has been seen (the future is unobserved)."""
    t = np.asarray(times, float)[:, None]; H = np.asarray(horizons, float)[None, :]
    m = mask.copy(); m[(t + H > t_end + 1e-9) & (y == 0)] = 0
    return m


def pre_window(onset_s, times, max_h):
    """1 for steps inside the labelled pre-violence window [T_e - max_h, T_e) (the attention supervision of RO3)."""
    t = np.asarray(times, float)
    return np.zeros(len(t)) if onset_s is None else ((t >= onset_s - max_h) & (t < onset_s)).astype(float)


def three_state(times, act_s, buildup_s):
    """0 background / 1 buildup / 2 act, ported from src/phase/labels.py (auxiliary head and the window baseline)."""
    tc = np.asarray(times, float); y = np.zeros(len(tc), int)
    if act_s is None:
        return y
    if buildup_s is not None and buildup_s < act_s:
        y[(tc >= buildup_s) & (tc < act_s)] = 1
    y[tc >= act_s] = 2
    return y


# ---- Tier A sources ----
def onset_from_intervals(intervals, fps):
    """Dataset test annotation (frame intervals) -> onset seconds = start of the earliest interval."""
    return None if not intervals else min(a for a, b in intervals) / float(fps)


def read_onset_csv(path, tier="A", source="human"):
    """CSV clip_id,T_e[,confidence] (e.g. the ExtrAnom colab2 start times exported from FYP_data_filter.xlsx)."""
    rows = []
    if Path(path).exists():
        with open(path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if (r.get("T_e") or "").strip() not in ("", "None", "nan"):
                    rows.append(dict(clip_id=r["clip_id"], T_e=float(r["T_e"]), tier=tier, source=source, confidence=float(r.get("confidence") or 1.0), agree_s=None))
    return rows


def parse_seconds(x):
    """3, '3.5', '0:03', '1:02:03', '3 s' -> seconds; None when empty or not a time."""
    if x is None or (isinstance(x, float) and x != x):
        return None
    if hasattr(x, "hour") and hasattr(x, "minute"):                       # a spreadsheet time cell
        return float(x.hour * 3600 + x.minute * 60 + x.second)
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)((?::\d+(?:\.\d+)?){0,2})\s*(?:s|sec|secs|seconds)?\s*", str(x).lower())
    if not m:
        return None
    v = 0.0
    for p in (m.group(1) + m.group(2)).split(":"):
        v = v * 60 + float(p)
    return v


def read_start_times(path):
    """The team's own sheets: csv or xlsx (every sheet), one column with the video name and one with the start time. Returns (Tier A rows, [problem texts])."""
    import pandas as pd
    p = Path(path); probs, rows, seen = [], [], {}
    sheets = pd.read_excel(p, sheet_name=None) if p.suffix.lower() in (".xlsx", ".xls", ".xlsm") else {p.stem: pd.read_csv(p, encoding="utf-8-sig")}
    for sh, df in sheets.items():
        cols = {str(c).strip().lower(): c for c in df.columns}
        nc = next((c for k, c in cols.items() if any(w in k for w in ("clip", "video", "name", "file"))), None)
        tc = next((c for k, c in cols.items() if k == "t_e" or any(w in k for w in ("start", "onset", "time", "second"))), None)
        if nc is None or tc is None or nc == tc:
            probs.append(f"{p.name}/{sh}: no name + start time columns in {list(df.columns)}"); continue
        for nm, t in zip(df[nc], df[tc]):
            if nm is None or nm != nm or not str(nm).strip():
                continue
            nm = str(nm).strip(); stem = Path(nm).stem if Path(nm).suffix.lower() in VIDEO_EXT else nm; cid = canonical_clip_id(stem) or stem; T = parse_seconds(t)
            if T is None:
                probs.append(f"{p.name}: {nm}: start time not understood ({t!r})")
            elif cid in seen:
                if abs(seen[cid] - T) > 1e-6:
                    probs.append(f"{p.name}: {nm}: listed twice ({seen[cid]:g} s and {T:g} s), the first is kept")
            else:
                seen[cid] = T; rows.append(dict(clip_id=cid, T_e=T, tier="A", source="human", confidence=1.0, agree_s=None))
    return rows, probs


def check_onsets(onsets, rows):
    """Drop start times that cannot be right (at 0 s or past the end of the video). Returns (kept, [problem texts])."""
    dur = {r["clip_id"]: r.get("duration_s") for r in rows}; kept, probs = {}, []
    for cid, o in onsets.items():
        d = dur.get(cid)
        if cid not in dur:
            probs.append(f"{cid}: has a start time but no video in this run")
        elif o["T_e"] <= 0 or (d and o["T_e"] > d + 0.05):
            probs.append(f"{cid}: start time {o['T_e']:g} s is outside the video ({d} s), not used")
        else:
            kept[cid] = o
    return kept, probs


def merge_onsets(*sets):
    """One onset per clip: Tier A beats B; inside a tier human/dataset > vlm > signal. Returns {clip_id: row}."""
    out = {}
    for rows in sets:
        for r in rows:
            key = (r["tier"] == "A", ONSET_RANK.get(r["source"], 0), r.get("confidence", 0))
            old = out.get(r["clip_id"])
            if old is None or key > (old["tier"] == "A", ONSET_RANK.get(old["source"], 0), old.get("confidence", 0)):
                out[r["clip_id"]] = r
    return out


def tierA_onsets(manifest_rows, extranom_T_csv=None, team_sheet_csv=None):
    """Collect Tier A onsets from dataset annotations (A2), ExtrAnom human start times (A1), team sheets (A3)."""
    rows = []
    for m in manifest_rows:
        if m.get("frame_intervals") and m["klass"] == "violent":
            fps = m.get("fps") or 30.0
            T = onset_from_intervals(m["frame_intervals"], fps)
            if T is not None:
                rows.append(dict(clip_id=m["clip_id"], T_e=T, tier="A", source="dataset", confidence=1.0, agree_s=None))
    if extranom_T_csv:
        rows += read_onset_csv(extranom_T_csv, "A", "human")
    if team_sheet_csv:
        rows += read_onset_csv(team_sheet_csv, "A", "human")
    return rows


# ---- Tier B ----
def signal_onset(series, times, min_seg=4, min_effect=1.0):
    """Change-point of a 1-D signal (zero-shot violence margin, motion or audio energy): the split maximising the mean shift
    (Welch-like statistic), upward only. Returns (T_e, confidence in [0,1]) or (None, 0)."""
    x = np.asarray(series, float); t = np.asarray(times, float)
    ok = ~np.isnan(x); x, t = x[ok], t[ok]
    n = len(x)
    if n < 2 * min_seg:
        return None, 0.0
    best, bi = 0.0, None
    sd = x.std() + 1e-9
    for i in range(min_seg, n - min_seg + 1):
        a, b = x[:i], x[i:]
        stat = (b.mean() - a.mean()) / (np.sqrt(a.var() / len(a) + b.var() / len(b)) + 1e-9)
        if stat > best:
            best, bi = stat, i
    eff = (x[bi:].mean() - x[:bi].mean()) / sd if bi else 0.0
    if bi is None or eff < min_effect:
        return None, 0.0
    return float(t[bi]), float(min(1.0, best / 10.0))


def parse_vlm_answer(text):
    """VLM text -> act_start_s (number or None), or the string 'unparsed'. Same contract as src/label/vlm_propose.parse_answer."""
    if not text:
        return "unparsed"
    m = re.search(r"\{[^{}]*\}", text, re.S)
    if m:
        try:
            v = json.loads(m.group(0)).get("act_start_s")
            return None if v is None else (float(v) if float(v) >= 0 and np.isfinite(float(v)) else None)
        except Exception:
            pass
    a = re.search(r"act_start_s\W+(null|none|[\d.]+)", text, re.I)
    if a:
        return None if a.group(1).lower() in ("null", "none") else float(a.group(1))
    return "unparsed"


VLM_PROMPT = ("You are given frames of a surveillance or phone video, each preceded by its time in seconds. At what time does physical violence FIRST begin "
              "(hitting, grabbing by force, choking, shooting, stabbing, forced dragging, snatching with force)? Use null if there is none. "
              'Reply with JSON only: {"act_start_s": number or null}')


def tierB_onset(clip_id, sig_series, sig_times, ask_vlm, cfg):
    """Accept a pseudo-onset only if the signal change-point and the VLM answer agree within TIERB_AGREE_S. ask_vlm(t0, t1) -> raw text.
    The VLM is shown a +- window_s window around the signal candidate. Returns an onset row or None."""
    T_sig, conf = signal_onset(sig_series, sig_times)
    if T_sig is None:
        return None
    w = cfg["VLM"]["window_s"]
    T_vlm = parse_vlm_answer(ask_vlm(max(0.0, T_sig - w), T_sig + w))
    if T_vlm is None or T_vlm == "unparsed":
        return None
    gap = abs(T_vlm - T_sig)
    if gap > cfg["TIERB_AGREE_S"]:
        return None
    return dict(clip_id=clip_id, T_e=(T_sig + T_vlm) / 2, tier="B", source="vlm", confidence=float(conf), agree_s=float(gap))


def load_qwen_vl(cfg):
    """GPU only (not unit-tested): returns ask_vlm_factory(video_path) -> ask(t0,t1). Qwen2.5-VL 3B fp16 or 7B 4-bit (T4 memory: verify, O4)."""
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    name = {"Qwen2.5-VL-3B": "Qwen/Qwen2.5-VL-3B-Instruct", "Qwen2.5-VL-7B": "Qwen/Qwen2.5-VL-7B-Instruct"}[cfg["VLM"]["name"]]
    kw = dict(torch_dtype=torch.float16, device_map="auto")
    if cfg["VLM"]["quant"] == "4bit":
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(name, **kw); proc = AutoProcessor.from_pretrained(name)
    def factory(video_path):
        def ask(t0, t1):
            cap = cv2.VideoCapture(str(video_path)); fps = cap.get(cv2.CAP_PROP_FPS) or 30
            ts = np.arange(t0, t1, 1.0 / cfg["VLM"]["fps"])[:24]; content = []
            from PIL import Image
            for t in ts:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps)); ok, fr = cap.read()
                if ok:
                    content += [{"type": "text", "text": f"t={t:.1f}s"}, {"type": "image", "image": Image.fromarray(cv2.cvtColor(cv2.resize(fr, (448, 336)), cv2.COLOR_BGR2RGB))}]
            cap.release()
            msgs = [{"role": "user", "content": content + [{"type": "text", "text": VLM_PROMPT}]}]
            text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            imgs = [c["image"] for c in content if c["type"] == "image"]
            inp = proc(text=[text], images=imgs, return_tensors="pt").to(model.device)
            out = model.generate(**inp, max_new_tokens=40)
            return proc.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        return ask
    return factory


# ---- matched negatives (style-matched Normal subset, I3) ----
def match_negatives(pos, neg, per_pos=1):
    """For each positive clip pick the nearest Normal clips in style (log height, fps, same dataset first), without reuse.
    pos / neg: manifest rows. Returns list of clip_ids."""
    used, chosen = set(), []
    def d(a, b):
        return abs(math.log((a["height"] or 1) / (b["height"] or 1))) + abs(math.log((a["fps"] or 1) / (b["fps"] or 1))) + (0 if a["dataset"] == b["dataset"] else 1.0)
    for p in sorted(pos, key=lambda r: r["clip_id"]):
        cand = sorted((n for n in neg if n["clip_id"] not in used), key=lambda n: (d(p, n), n["clip_id"]))[:per_pos]
        for n in cand:
            used.add(n["clip_id"]); chosen.append(n["clip_id"])
    return chosen


def build_label_table(manifest_rows, onsets, cfg):
    """Per clip: status, onset, tier, weight. Violent clips without onset -> unknown (O1); Normal -> negative; other anomalies -> unknown."""
    out = {}
    for m in manifest_rows:
        o = onsets.get(m["clip_id"])
        if m["klass"] == "normal":
            st, T, tier, w = STATUS_NEG, None, "A", 1.0
        elif m["klass"] == "violent" and o is not None and (cfg["TIERS"]["A"] or o["tier"] != "A") and (cfg["TIERS"]["B"] or o["tier"] != "B"):
            st, T, tier, w = STATUS_ONSET, o["T_e"], o["tier"], (1.0 if o["tier"] == "A" else cfg["W_TIER_B"])
        else:
            st, T, tier, w = STATUS_UNKNOWN, None, None, 0.0
        out[m["clip_id"]] = dict(status=st, T_e=T, tier=tier, weight=w, source=(o or {}).get("source"))
    return out


def _selftest_s4():
    H, step = [2, 5, 10], 0.5
    times = step_times(12.0, step)
    y, m = horizon_targets(6.0, 12.0, times, H)
    i = lambda t: int(round(t / step))
    assert list(y[i(3.5)]) == [0, 1, 1], y[i(3.5)]                     # 2.5 s before onset: within 5 and 10, not 2
    assert list(y[i(4.0)]) == [1, 1, 1] and list(y[i(5.5)]) == [1, 1, 1]
    assert list(y[i(0.0)]) == [0, 0, 1], y[i(0.0)]                     # 6 s before onset: only the 10 s horizon
    assert m[:i(6.0)].all() and not m[i(6.0):].any(), "mask must switch off exactly at the onset"
    assert (y[:, 0] <= y[:, 1]).all() and (y[:, 1] <= y[:, 2]).all(), "nested events: y2 <= y5 <= y10"
    yn, mn = horizon_targets(None, 12.0, times, H, STATUS_NEG)
    assert yn.sum() == 0 and mn.all(), "Normal clip: all zero, all supervised"
    yu, mu = horizon_targets(None, 12.0, times, H, STATUS_UNKNOWN)
    assert mu.sum() == 0, "violent clip without T has no horizon labels"
    mc = censor_tail(yn, mn, times, H, 12.0)
    assert mc[i(11.0), 2] == 0 and mc[i(1.0), 2] == 1 and mc[i(11.0), 0] == 0 and mc[i(9.5), 0] == 1, "censoring: horizon extends past clip end"
    pw = pre_window(6.0, times, 5.0); assert pw[i(1.0)] == 1 and pw[i(0.5)] == 0 and pw[i(6.0)] == 0 and pw.sum() == 10
    assert list(three_state([1, 3, 5, 7], 6.0, 2.0)) == [0, 1, 1, 2]
    # tiers
    assert onset_from_intervals([(90, 150), (30, 40)], 30.0) == 1.0
    A = [dict(clip_id="c", T_e=5.0, tier="A", source="human", confidence=1.0)]
    B = [dict(clip_id="c", T_e=7.0, tier="B", source="vlm", confidence=0.9), dict(clip_id="d", T_e=2.0, tier="B", source="vlm", confidence=0.9)]
    mg = merge_onsets(B, A); assert mg["c"]["T_e"] == 5.0 and mg["d"]["T_e"] == 2.0, "Tier A must beat Tier B whatever the order"
    # signal change-point and Tier B agreement
    rng = np.random.RandomState(0); tt = np.arange(0, 20, 0.5); sig = rng.randn(len(tt)) * 0.3; sig[tt >= 12] += 2.0
    Ts, cf = signal_onset(sig, tt); assert Ts is not None and abs(Ts - 12) <= 1.0 and cf > 0.3, (Ts, cf)
    assert signal_onset(rng.randn(40), np.arange(40) * 0.5)[0] is None, "pure noise must not produce an onset"
    ok = tierB_onset("c", sig, tt, lambda a, b: '{"act_start_s": 12.5}', CONFIG)
    assert ok and ok["tier"] == "B" and abs(ok["T_e"] - 12.25) < 1.0 and ok["agree_s"] <= CONFIG["TIERB_AGREE_S"]
    assert tierB_onset("c", sig, tt, lambda a, b: '{"act_start_s": 18.0}', CONFIG) is None, "VLM and signal disagree -> rejected"
    assert tierB_onset("c", sig, tt, lambda a, b: '{"act_start_s": null}', CONFIG) is None
    assert tierB_onset("c", sig, tt, lambda a, b: "I cannot tell", CONFIG) is None
    # label table + weights
    man = [dict(clip_id="n", klass="normal"), dict(clip_id="v1", klass="violent"), dict(clip_id="v2", klass="violent"), dict(clip_id="o", klass="other")]
    lt = build_label_table(man, {"v1": A[0], "v2": B[0]}, CONFIG)
    assert lt["n"]["status"] == STATUS_NEG and lt["v1"]["weight"] == 1.0 and lt["v2"]["weight"] == CONFIG["W_TIER_B"] and lt["o"]["status"] == STATUS_UNKNOWN
    cfgA = copy.deepcopy(CONFIG); cfgA["TIERS"]["B"] = False
    assert build_label_table(man, {"v2": B[0]}, cfgA)["v2"]["status"] == STATUS_UNKNOWN, "TIERS.B off drops pseudo-labels"
    # the team's sheet exactly as it is on the drive, plus bad rows
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "FYP_Annotations.csv"; f.write_text("video name,start time\nAssassination_v4 (1),3\nAssassination_v10,0:02\nCHAIN SNATCHING_v5.mp4,7.5 s\nFighting003_x264.mp4,61\nKidnapping_v5,soon\nAssassination_v10,9\n")
        rw, pr = read_start_times(f)
        assert {r["clip_id"]: r["T_e"] for r in rw} == {"Assassination_v4": 3.0, "Assassination_v10": 2.0, "Chain_Snatching_v5": 7.5, "Fighting003_x264": 61.0} and len(pr) == 2, (rw, pr)
        f.write_text("clip_id,T_e\nStalking_v6,4\n"); assert read_start_times(f)[0][0]["T_e"] == 4.0
    k, pr = check_onsets({"a": dict(T_e=3.0), "b": dict(T_e=30.0), "z": dict(T_e=1.0)}, [dict(clip_id="a", duration_s=10.0), dict(clip_id="b", duration_s=10.0)])
    assert set(k) == {"a"} and len(pr) == 2
    # matched negatives
    pos = [dict(clip_id="p1", height=240, fps=30, dataset="x"), dict(clip_id="p2", height=480, fps=60, dataset="x")]
    neg = [dict(clip_id="n1", height=480, fps=60, dataset="x"), dict(clip_id="n2", height=240, fps=30, dataset="x"), dict(clip_id="n3", height=720, fps=25, dataset="y")]
    assert match_negatives(pos, neg) == ["n2", "n1"]
    return Ts

_Ts = _selftest_s4()
print(f"S4 OK  exact y_h / masks / censoring checked; Tier A beats B; change-point found onset at {_Ts:.1f}s (true 12.0); disagreeing VLM rejected; team start-time sheet read, bad rows reported")

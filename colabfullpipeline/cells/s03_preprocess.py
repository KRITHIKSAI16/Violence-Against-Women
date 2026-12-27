# %% [markdown]
# ## S3. Preprocess (module M2)
#
# **BEFORE RUNNING THIS CELL: NOTHING TO CHANGE.**
# *Why:* different sources have different fps, sizes and codecs (AV1 breaks OpenCV). Everything is re-encoded to 30 fps with the longest side
# at most 640 (aspect kept, even sizes because H.264 needs them), and audio is split to 16 kHz mono for the audio block. Corrupt files are
# recorded, not fatal. Outputs go to `clean/` and are skipped when they already exist (resume safety).

# %%
HAS_FFMPEG = shutil.which("ffmpeg") is not None


def target_size(w, h, max_side):
    """Scale so the longest side is <= max_side (never upscale), keep aspect, force even sizes."""
    s = min(1.0, max_side / max(w, h))
    ev = lambda v: max(2, int(round(v * s / 2.0)) * 2)
    return ev(w), ev(h)


def _reencode_cv2(src, dst, fps_out, size):
    """Fallback without ffmpeg: nearest-in-time frame mapping to fps_out, resize. No audio."""
    cap = cv2.VideoCapture(str(src))
    fps_in = cap.get(cv2.CAP_PROP_FPS) or fps_out
    n_in = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if n_in <= 0:
        raise ValueError("no frames")
    n_out = max(1, int(round(n_in / fps_in * fps_out)))
    wr = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), fps_out, size)
    frames, last, idx = {}, None, -1
    for k in range(n_out):
        want = min(n_in - 1, int(round(k / fps_out * fps_in)))
        while idx < want:
            ok, fr = cap.read()
            if not ok:
                break
            idx += 1; last = fr
        if last is None:
            raise ValueError("first frame could not be decoded")
        wr.write(cv2.resize(last, size, interpolation=cv2.INTER_AREA))
    wr.release(); cap.release()


def reusable_video(path, row):
    """An earlier run's clean clip is usable when it opens and is as long as the source (a cut-off file is not)."""
    p = Path(path)
    if not p.exists() or p.stat().st_size == 0:
        return False
    q = probe_video(p); src = row.get("duration_s")
    return not q["error"] and bool(q["duration_s"]) and (not src or abs(q["duration_s"] - src) <= max(0.5, 0.02 * src))


def preprocess_one(row, out_dir, cfg):
    """Re-encode one clip (+ audio). Returns a result dict with status ok / skipped / failed; never raises."""
    out_dir = Path(out_dir); vid = out_dir / "videos" / row["dataset"] / f"{row['clip_id']}.mp4"
    aud = out_dir / "audio_16k" / row["dataset"] / f"{row['clip_id']}.wav"
    res = dict(clip_id=row["clip_id"], dataset=row["dataset"], clean_path=str(vid), audio_path=None, status="ok", error=None)
    try:
        if row.get("error") and not HAS_FFMPEG:
            raise ValueError(f"unreadable source and no ffmpeg: {row['error']}")
        vid.parent.mkdir(parents=True, exist_ok=True)
        w, h = row.get("width") or 640, row.get("height") or 480
        size = target_size(w, h, cfg["MAX_SIDE"])
        old = row.get("reuse_video")
        if vid.exists() and vid.stat().st_size > 0:
            res["status"] = "skipped"
        elif old and reusable_video(old, row):
            vid = Path(old); res.update(status="reused", clean_path=str(vid))             # read in place from an earlier run's folder, never written
        elif HAS_FFMPEG:
            cmd = ["ffmpeg", "-y", "-v", "error", "-i", row["path"], "-vf", f"fps={cfg['TARGET_FPS']},scale={size[0]}:{size[1]}", "-an",
                   "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", str(vid.with_suffix(".part.mp4"))]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0 or not vid.with_suffix(".part.mp4").exists():
                raise ValueError("ffmpeg: " + r.stderr.strip()[-120:])
            os.replace(vid.with_suffix(".part.mp4"), vid)                                  # a dropped session never leaves a half-written clip under the final name
        else:
            _reencode_cv2(row["path"], vid, cfg["TARGET_FPS"], size)
        if HAS_FFMPEG and row.get("has_audio") is not False and cfg.get("BLOCKS", {}).get("audio", True):
            aud.parent.mkdir(parents=True, exist_ok=True)
            if not aud.exists():
                r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", row["path"], "-vn", "-ac", "1", "-ar", "16000", str(aud)], capture_output=True, text=True)
                if r.returncode == 0 and aud.exists():
                    res["audio_path"] = str(aud)
            else:
                res["audio_path"] = str(aud)
        p = probe_video(vid)
        res.update(fps=p["fps"], width=p["width"], height=p["height"], frame_count=p["frame_count"], duration_s=p["duration_s"])
        if p["error"]:
            raise ValueError("output unreadable: " + p["error"])
    except Exception as e:
        res.update(status="failed", error=str(e)[:160])
    return res


def preprocess_all(rows, out_dir, cfg):
    out = []
    for r in rows:                                  # sequential on purpose: each clip is resumable and the loop prints its own progress
        out.append(preprocess_one(r, out_dir, cfg))
        if len(out) % 25 == 0:
            print(f"  S3 {len(out)}/{len(rows)}", flush=True)
    return out


def _selftest_s3():
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        _write_video(d / "a.mp4", n=30, size=(1280, 720), fps=15, seed=3)           # 2 s at 15 fps
        (d / "bad.mp4").write_bytes(b"not a video at all")
        rows = [dict(clip_id=n, dataset="synthetic", path=str(d / f"{n}.mp4"), **{k: v for k, v in probe_video(d / f"{n}.mp4").items()}) for n in ("a", "bad")]
        cfg = dict(TARGET_FPS=30, MAX_SIDE=640)
        res = {r["clip_id"]: r for r in preprocess_all(rows, d / "clean", cfg)}
        assert res["a"]["status"] == "ok", res["a"]
        a = res["a"]
        assert abs(a["fps"] - 30) < 0.5, a["fps"]
        assert max(a["width"], a["height"]) == 640 and a["width"] % 2 == 0 and a["height"] % 2 == 0, (a["width"], a["height"])
        assert abs(a["frame_count"] - 60) <= 2, a["frame_count"]                      # 2 s * 30 fps
        assert res["bad"]["status"] == "failed" and res["bad"]["error"], res["bad"]   # corrupt file recorded, not raised
        before = Path(a["clean_path"]).read_bytes(); reuse = preprocess_one(dict(rows[0], reuse_video=a["clean_path"]), d / "clean2", cfg)
        assert reuse["status"] == "reused" and reuse["clean_path"] == a["clean_path"] and not list((d / "clean2").rglob("*.mp4")) and Path(a["clean_path"]).read_bytes() == before
        assert preprocess_one(dict(rows[0], reuse_video=str(d / "bad.mp4")), d / "clean3", cfg)["status"] == "ok", "an unreadable old clip is made again, in our own folder"
        assert not reusable_video(a["clean_path"], dict(duration_s=9.0)), "a cut-off old clip must not be reused"
        again = preprocess_one(rows[0], d / "clean", cfg)
        assert again["status"] == "skipped", "second run must reuse the output"
    assert target_size(300, 200, 640) == (300, 200), "never upscale"
    return a

_a = _selftest_s3()
print(f"S3 OK  {_a['width']}x{_a['height']} @ {_a['fps']:.0f} fps, {_a['frame_count']} frames (ffmpeg={'yes' if HAS_FFMPEG else 'no, cv2 fallback'}); corrupt file recorded as failed; rerun skips")

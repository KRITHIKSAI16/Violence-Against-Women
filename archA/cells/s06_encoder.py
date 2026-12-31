# %% [markdown]
# ## 🔴 S6. Frozen encoder and window tokens (global, background, one per person)
#
# **BEFORE RUNNING THE REAL ENCODER (S16): RUNTIME MUST BE A T4 GPU. INTERNVIDEO2-1B NEEDS THE COLAB SECRET HF_TOKEN (GATED CHECKPOINT) AND `einops timm`; THE CHAIN FALLS BACK TO V-JEPA 2, THEN X-CLIP, AND RECORDS WHY. THE LICENCE OF THE WEIGHTS MUST BE CHECKED BEFORE USE (docs/PHASE2_SPEC.md RISKS). NOTHING IN THIS CELL NEEDS A GPU TO SELF-TEST (FAKE ENCODER).**
# *Why:* the video encoder reads a 1.6 s window (8 frames at 224 px, the step stride is 0.8 s) and returns a **grid of patch tokens**. Frozen means run once per video, cached, and everything after trains on stored tokens in minutes.
# From one grid we cut three kinds of token: **global** (mean of all patches), **background** (patches outside every person box: camera and scene style live here so person tokens do not have to carry them) and **one per person** (RoI pooling: box-weighted mean of the patches under the box; a person smaller than one patch gets bilinear weights on the nearest patches).
# `ENCODER.roi_mode="crop"` is the alternative: cut the box with a 20% margin, resize to the encoder size and encode each person separately (one encoder pass per person). The one-day test compares them (S15). The real wrappers are 🔴 GPU code, not unit-tested; the pooling around them is.

# %%
class FakeEncoder:
    """Deterministic stand-in: patch means of colour and of temporal change, randomly projected to `dim`. Same interface as the real wrappers."""
    name = "fake"
    def __init__(self, dim=24, size=64, patch=16, seed=0):
        self.dim, self.size, self.patch = dim, size, patch; self.g = size // patch
        self.P = np.random.RandomState(seed).normal(0, 1 / math.sqrt(6), size=(6, dim)).astype(np.float32)
    def patch_grid(self, frames):
        """frames: [F,H,W,3] uint8 -> [g,g,D] float32 (frames are resized to size x size first)."""
        import cv2
        x = np.stack([cv2.resize(f, (self.size, self.size), interpolation=cv2.INTER_AREA) for f in frames]).astype(np.float32) / 255.0
        d = np.abs(np.diff(x, axis=0)).mean(0) if len(x) > 1 else np.zeros_like(x[0]); m = x.mean(0)
        feat = np.concatenate([m, d], -1).reshape(self.g, self.patch, self.g, self.patch, 6).mean((1, 3))
        return (feat @ self.P).astype(np.float32)

class VideoEncoder:
    """🔴 GPU, not unit-tested. Order from ENCODER.order: InternVideo2-1B (vision tower, official repo code, gated checkpoint) -> V-JEPA 2 ViT-L -> X-CLIP base.
    patch_grid(frames) -> [g,g,D]. The chosen name and every failure reason are kept in `.name` and `.errors`. LoRA adapter: `load_adapter(path)` (S15 trains it)."""
    def __init__(self, cfg, device=DEVICE):
        self.cfg = cfg; self.dev = device; self.name = None; self.errors = {}; self.size = cfg["ENCODER"]["size"]
        for nm in cfg["ENCODER"]["order"]:
            try:
                getattr(self, "_load_" + nm)(); self.name = nm; break
            except Exception as e:
                self.errors[nm] = str(e)[:160]
        if self.name is None: raise RuntimeError(f"no video encoder loadable: {self.errors}")
        if cfg["ENCODER"]["LORA"]["enabled"]: self.load_adapter(cfg["ENCODER"]["LORA"]["path"])

    def _load_internvideo2_1b(self):
        root = Path(os.environ.get("VAW_IV2_DIR", "/content/InternVideo" if IN_COLAB else str(Path.home() / "InternVideo")))
        if not root.exists(): subprocess.run(["git", "clone", "--depth", "1", "https://github.com/OpenGVLab/InternVideo.git", str(root)], check=True)
        mm = str(root / "InternVideo2" / "multi_modality")
        if mm not in sys.path: sys.path.insert(0, mm)
        from models.backbones.internvideo2 import pretrain_internvideo2_1b_patch14_224
        from huggingface_hub import hf_hub_download
        ck = hf_hub_download("OpenGVLab/InternVideo2-Stage2_1B-224p-f4", "InternVideo2-stage2_1b-224p-f4.pt", token=os.environ.get("HF_TOKEN"))
        def ns(d): return types.SimpleNamespace(**{k: ns(v) if isinstance(v, dict) else v for k, v in d.items()})
        ve = dict(name="pretrain_internvideo2_1b_patch14_224", img_size=224, num_frames=4, tubelet_size=1, patch_size=14, d_model=1408, clip_embed_dim=768, clip_teacher_embed_dim=3200,
                  clip_teacher_final_dim=768, clip_norm_type="l2", clip_return_layer=6, clip_student_return_interval=1, pretrained=None, use_checkpoint=False, checkpoint_num=0,
                  use_flash_attn=False, use_fused_rmsnorm=False, use_fused_mlp=False, clip_teacher=None, clip_input_resolution=224, clip_teacher_return_interval=1,
                  video_mask_type="random", video_mask_ratio=0.8, image_mask_type="random", image_mask_ratio=0.5, sep_image_video_pos_embed=True, keep_temporal=False, only_mask=True)
        enc = pretrain_internvideo2_1b_patch14_224(ns(dict(vision_encoder=ve))); sd = torch.load(ck, map_location="cpu"); sd = sd.get("model", sd.get("module", sd))
        msg = enc.load_state_dict({k[len("vision_encoder."):]: v for k, v in sd.items() if k.startswith("vision_encoder.")}, strict=False)
        if len(msg.missing_keys) > 20: raise RuntimeError(f"InternVideo2 weights did not match the architecture ({len(msg.missing_keys)} missing keys)")
        self.m = enc.to(self.dev).eval(); self.model_frames = 4; self.g = 224 // 14; self.fn = "iv2"
        if self.cfg["ENCODER"]["fp16"] and self.dev == "cuda": self.m.half()

    def _load_vjepa2(self):
        from transformers import AutoModel
        self.m = AutoModel.from_pretrained("facebook/vjepa2-vitl-fpc64-256").to(self.dev).eval(); self.fn = "vjepa2"; self.model_frames = 8; self.g = 16; self.size = 256
        if self.cfg["ENCODER"]["fp16"] and self.dev == "cuda": self.m.half()

    def _load_xclip(self):
        from transformers import XCLIPModel
        self.m = XCLIPModel.from_pretrained("microsoft/xclip-base-patch16").to(self.dev).eval(); self.fn = "xclip"; self.model_frames = 8; self.g = 14; self.size = 224

    def load_adapter(self, path):
        """Load a LoRA adapter trained in S18 (the manual wrapper of S16) onto the vision tower; the tokens must then be re-extracted once (S18 says when)."""
        L = self.cfg["ENCODER"]["LORA"]; apply_lora(self.m, L); st = torch.load(path, map_location="cpu"); r = load_adapter_state(self.m, st); self.m.eval()
        if self.cfg["ENCODER"]["fp16"] and self.dev == "cuda":
            for n, p_ in self.m.named_parameters():
                if n.endswith((".A", ".B")): p_.data = p_.data.float()                              # adapters stay fp32 (spec)
        return r

    def _prep(self, frames):
        import cv2
        idx = np.linspace(0, len(frames) - 1, self.model_frames).round().astype(int)
        x = np.stack([cv2.resize(frames[i], (self.size, self.size)) for i in idx]).astype(np.float32) / 255.0
        x = (x - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
        x = torch.from_numpy(x).permute(3, 0, 1, 2)[None].to(self.dev)                     # [1,C,F,H,W]
        return x.half() if (self.dev == "cuda" and self.cfg["ENCODER"]["fp16"]) else x

    def grid_t(self, frames, model=None):
        """Differentiable patch grid [g,g,D] (torch, float32) of `model` (default: the frozen tower). Used by the LoRA student; the frozen path wraps it in no_grad."""
        m = model or self.m; x = self._prep(frames)
        if self.fn == "iv2": tok = m(x, None, False)[0]
        elif self.fn == "vjepa2": tok = m(pixel_values_videos=x.permute(0, 2, 1, 3, 4)).last_hidden_state
        else: tok = m.vision_model(pixel_values=x.permute(0, 2, 1, 3, 4).reshape(-1, 3, self.size, self.size)).last_hidden_state[:, 1:]
        tok = tok[0].float(); gg = self.g * self.g
        if tok.shape[0] % gg == 1: tok = tok[1:]                                            # drop the class token
        t = tok.shape[0] // gg; return tok[: t * gg].reshape(t, self.g, self.g, -1).mean(0)

    @torch.no_grad()
    def patch_grid(self, frames):
        """frames [F,H,W,3] uint8 -> [g,g,D] float32: patch tokens averaged over time. Uses `model_frames` evenly spaced frames."""
        return self.grid_t(frames).cpu().numpy()

def make_encoder(cfg):
    """Fake encoder in smoke mode, else the real chain."""
    e = cfg["ENCODER"]
    if "fake" in e["order"]: return FakeEncoder(e["dim"], e["size"], e["patch"])
    return VideoEncoder(cfg)

def _cell_coverage(box, g):
    """Fraction of each of the g x g grid cells covered by a box given as normalised (cx,cy,w,h). Returns [g,g]."""
    cx, cy, w, h = box; x0, x1, y0, y1 = cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2; edges = np.arange(g + 1) / g
    ox = np.clip(np.minimum(x1, edges[1:]) - np.maximum(x0, edges[:-1]), 0, None) * g; oy = np.clip(np.minimum(y1, edges[1:]) - np.maximum(y0, edges[:-1]), 0, None) * g
    return np.outer(oy, ox)

def roi_pool(grid, box):
    """Mean of the patch tokens under a normalised box (cx,cy,w,h), weighted by overlap. A box covering less than one patch uses bilinear weights on the 4 nearest patch centres."""
    g = grid.shape[0]; cov = _cell_coverage(box, g)
    if cov.sum() >= 1.0: return (grid * cov[..., None]).sum((0, 1)) / cov.sum()
    px, py = np.clip(box[0] * g - 0.5, 0, g - 1), np.clip(box[1] * g - 0.5, 0, g - 1); x0, y0 = int(math.floor(px)), int(math.floor(py)); x1, y1 = min(x0 + 1, g - 1), min(y0 + 1, g - 1); fx, fy = px - x0, py - y0
    return (grid[y0, x0] * (1 - fx) * (1 - fy) + grid[y0, x1] * fx * (1 - fy) + grid[y1, x0] * (1 - fx) * fy + grid[y1, x1] * fx * fy)

def window_tokens(grid, boxes):
    """grid [g,g,D], boxes [n,4] normalised -> global [D], background [D], persons [n,D]. Background = patches outside every box (weight prod(1 - coverage)); falls back to global if no patch is free."""
    g = grid.shape[0]; glob = grid.mean((0, 1)); free = np.ones((g, g), np.float32)
    for b in boxes: free *= (1 - np.clip(_cell_coverage(b, g), 0, 1))
    bg = (grid * free[..., None]).sum((0, 1)) / free.sum() if free.sum() > 0.5 else glob
    return glob, bg, (np.stack([roi_pool(grid, b) for b in boxes]) if len(boxes) else np.zeros((0, grid.shape[2]), np.float32))

def crop_tokens(frames, boxes, enc, margin=0.2):
    """Crop mode: cut each person's box (with margin) from every frame, encode separately, mean over the patch grid -> [n,D]."""
    H, W = frames.shape[1:3]; out = []
    for cx, cy, w, h in boxes:
        x0, x1 = int(max((cx - w / 2 * (1 + margin)) * W, 0)), int(min((cx + w / 2 * (1 + margin)) * W, W)); y0, y1 = int(max((cy - h / 2 * (1 + margin)) * H, 0)), int(min((cy + h / 2 * (1 + margin)) * H, H))
        x1, y1 = max(x1, x0 + 2), max(y1, y0 + 2); out.append(enc.patch_grid(frames[:, y0:y1, x0:x1]).mean((0, 1)))
    return np.stack(out) if out else np.zeros((0, enc.dim if hasattr(enc, "dim") else 0), np.float32)

def read_frames(path, cfg):
    """All frames at FPS_EDGE, longest side EDGE_MAX_SIDE, RGB uint8 [T,H,W,3] (synthetic worlds: stored frames)."""
    if str(path).endswith(".synth.npz"): return load_synth(path)["frames"]
    import cv2
    cap = cv2.VideoCapture(str(path)); fps = cap.get(cv2.CAP_PROP_FPS) or 25.0; stride = max(int(round(fps / cfg["FPS_EDGE"])), 1); out = []; i = 0
    while True:
        ok, fr = cap.read()
        if not ok: break
        if i % stride == 0:
            s = cfg["EDGE_MAX_SIDE"] / max(fr.shape[:2]); fr = cv2.resize(fr, (int(fr.shape[1] * s), int(fr.shape[0] * s)), interpolation=cv2.INTER_AREA) if s < 1 else fr
            out.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
        i += 1
    cap.release(); return np.stack(out)

def extract_token_shard(frames, table, tr, cfg, enc, step_mask=None, pairs=None):
    """Window tokens for every step in `step_mask` (default all). Returns the shard dict: times, glob [S,D], bg [S,D], per [S,N,D], pid, geo, age, pairs [S,M,2], passed, audit, gate (filled later).
    Step s uses frames [f-7, f] with f = table['frame_idx'][s]: nothing after the step time is read."""
    S, N = table["pid"].shape; D = cfg["ENCODER"]["dim"]; W, H = tr["width"], tr["height"]; nf = int(round(cfg["WINDOW_S"] * cfg["FPS_EDGE"]))
    glob = np.zeros((S, D), np.float16); bg = np.zeros((S, D), np.float16); per = np.zeros((S, N, D), np.float16); step_mask = np.ones(S, bool) if step_mask is None else step_mask
    for s in np.where(step_mask)[0]:
        f = int(table["frame_idx"][s]); win = frames[max(f - nf + 1, 0): f + 1]
        if len(win) < nf: win = np.concatenate([np.repeat(win[:1], nf - len(win), 0), win])
        slots = np.where(table["pid"][s] >= 0)[0]; g = table["geo"][s, slots]
        boxes = np.stack([g[:, 0], g[:, 1], g[:, 2] * H / W, g[:, 3]], 1) if len(slots) else np.zeros((0, 4))
        grid = enc.patch_grid(win); gl, b, p = window_tokens(grid, boxes)
        if cfg["ENCODER"]["roi_mode"] == "crop" and len(slots): p = crop_tokens(win, boxes, enc, cfg["ENCODER"]["crop_margin"])
        glob[s], bg[s] = gl, b
        if len(slots): per[s, slots] = p
    if pairs is None: pairs = shortlist_pairs(table["pid"], table["geo"], cfg["PAIRS_KEPT"])
    return dict(times=table["times"].astype(np.float32), glob=glob, bg=bg, per=per, pid=table["pid"], geo=table["geo"].astype(np.float16), age=table["age"], pairs=pairs,
                passed=step_mask.copy(), audit=np.zeros(S, bool), gate=np.zeros(S, np.float32))

def profile_encoder(enc, frames, n=8):
    """Windows per second of the encoder on this machine (set MAX_VIDEOS from it): total windows = (sum of video seconds) / STEP_S x gate pass share."""
    nf = 8; t0 = time.time(); k = 0
    for i in range(n):
        if len(frames) >= nf: enc.patch_grid(frames[i % max(len(frames) - nf, 1): i % max(len(frames) - nf, 1) + nf]); k += 1
    dt = max(time.time() - t0, 1e-6); return k / dt

def _selftest_s6():
    # RoI pooling known answers on a grid whose cell (r,c) holds the value r*10+c
    g = 4; grid = np.zeros((g, g, 2), np.float32)
    for r in range(g):
        for c in range(g): grid[r, c] = [r * 10 + c, 1.0]
    one = roi_pool(grid, (0.375, 0.375, 0.25, 0.25)); assert np.allclose(one, [11, 1]), "box exactly on cell (1,1)"
    four = roi_pool(grid, (0.5, 0.5, 0.5, 0.5)); assert np.allclose(four, [(11 + 12 + 21 + 22) / 4, 1]), "box over the 2x2 centre cells"
    tiny = roi_pool(grid, (0.5, 0.5, 0.02, 0.02)); assert np.allclose(tiny, [(11 + 12 + 21 + 22) / 4, 1], atol=1e-4), "sub-patch person: bilinear on the 4 nearest patches"
    assert np.allclose(roi_pool(grid, (0.125, 0.125, 0.01, 0.01)), grid[0, 0], atol=1e-4)
    glob, bg, per = window_tokens(grid, np.array([[0.375, 0.375, 0.25, 0.25]]))
    assert np.allclose(glob, grid.mean((0, 1))) and np.allclose(bg[0], (grid[..., 0].sum() - 11) / 15), "background excludes the person patch"
    assert window_tokens(grid, np.zeros((0, 4)))[2].shape == (0, 2)
    # extraction on a synthetic world with the fake encoder
    cfg = apply_smoke(CONFIG); w = make_world(2, seed=7)[1]; tr = track_video_fake(w); tab = build_step_table(tr, cfg); enc = make_encoder(cfg); S = len(tab["times"])
    sh = extract_token_shard(w["frames"], tab, tr, cfg, enc); D = cfg["ENCODER"]["dim"]
    assert sh["glob"].shape == (S, D) and sh["per"].shape == (S, cfg["MAX_PEOPLE"], D) and sh["pairs"].shape == (S, cfg["PAIRS_KEPT"], 2)
    n = w["n_people"]; assert np.abs(sh["per"][:, :n].astype(np.float32)).sum() > 0 and np.abs(sh["per"][:, n:].astype(np.float32)).sum() == 0
    assert np.abs(sh["per"][3, 0].astype(np.float32) - sh["bg"][3].astype(np.float32)).sum() > 0.1, "a person token differs from the background token"
    # causality: changing frames after step 5's last frame must not change steps <= 5
    w2 = copy.deepcopy(w); f5 = int(tab["frame_idx"][5]); w2["frames"][f5 + 1:] = 255 - w2["frames"][f5 + 1:]
    sh2 = extract_token_shard(w2["frames"], tab, tr, cfg, enc)
    for k in ("glob", "bg", "per"): assert np.array_equal(sh[k][:6], sh2[k][:6]), f"{k} read future frames"
    assert not np.array_equal(sh["glob"][8:], sh2["glob"][8:]), "later steps must see the changed frames"
    cfg_c = copy.deepcopy(cfg); cfg_c["ENCODER"]["roi_mode"] = "crop"; shc = extract_token_shard(w["frames"], tab, tr, cfg_c, enc)
    assert shc["per"].shape == sh["per"].shape and not np.array_equal(shc["per"], sh["per"]), "crop mode is a different path"
    part = extract_token_shard(w["frames"], tab, tr, cfg, enc, step_mask=np.arange(S) % 2 == 0); assert (np.abs(part["glob"][1::2].astype(np.float32)).sum() == 0) and part["passed"].sum() == (S + 1) // 2
    print("S6 self-test ok: RoI pooling known answers, background, crop mode, causal extraction | fake-encoder windows/s: %.0f" % profile_encoder(enc, w["frames"]))

_selftest_s6()

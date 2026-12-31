# %% [markdown]
# ## S4. Step grid and horizon targets
#
# **BEFORE RUNNING THIS CELL: NOTHING TO CHANGE.**
# *Why:* one time base for every stage. A step ends at `t_k = WINDOW_S + k * STEP_S` (the first full 1.6 s window ends at 1.6 s, windows overlap by 0.8 s); the window of step k covers `[t_k - 1.6, t_k]`, so nothing after `t_k` is ever read (causality).
# Targets for the readout at step k and horizon h (2, 5, 10 s): `y = 1` if the onset falls in `(t_k, t_k + h]`; the step is **masked** once the act has started (`t_k >= T_e`), and masked for positives without an onset (Stalking, Harassment: no horizon labels).
# Normal clips have `y = 0` everywhere. This module only does array arithmetic; reading the label files stays in S3.

# %%
def n_steps(duration_s, cfg):
    """Number of full steps in a clip of this length (0 if shorter than one window)."""
    return max(int(math.floor((duration_s - cfg["WINDOW_S"]) / cfg["STEP_S"] + 1e-9)) + 1, 0)

def step_times(S, cfg):
    """End time of every step in seconds, shape [S]."""
    return cfg["WINDOW_S"] + np.arange(S) * cfg["STEP_S"]

def horizon_targets(times, onset_s, is_positive, has_onset, horizons):
    """y [S,H] float, mask [S,H] float. See the S4 note. `onset_s` may be nan/None when there is none."""
    S, H = len(times), len(horizons); y = np.zeros((S, H), np.float32); m = np.ones((S, H), np.float32)
    if is_positive and not has_onset:
        return y, np.zeros_like(m)
    if has_onset:
        for j, h in enumerate(horizons):
            y[:, j] = ((times < onset_s) & (onset_s <= times + h)).astype(np.float32)
        m[times >= onset_s, :] = 0.0
    return y, m

def pre_onset_steps(times, onset_s, max_lead_s):
    """Boolean [S]: steps inside [T_e - max_lead_s, T_e)."""
    return (times >= onset_s - max_lead_s) & (times < onset_s)

def category_weights(categories, mode="balanced"):
    """Per-row weights so that every category counts equally (small classes as much as large ones). `categories`: list of str."""
    cats = np.array(categories); w = np.ones(len(cats), np.float32)
    if mode == "balanced":
        u, c = np.unique(cats, return_counts=True); inv = {k: len(cats) / (len(u) * n) for k, n in zip(u, c)}
        w = np.array([inv[x] for x in cats], np.float32)
    return w

def _selftest_s4():
    cfg = CONFIG
    assert n_steps(1.5, cfg) == 0 and n_steps(1.6, cfg) == 1 and n_steps(2.4, cfg) == 2 and n_steps(10.0, cfg) == 11
    t = step_times(11, cfg); assert abs(t[0] - 1.6) < 1e-9 and abs(t[-1] - 9.6) < 1e-9
    y, m = horizon_targets(t, 6.0, True, True, [2, 5, 10])
    # step at 4.0 s: onset at 6.0 is exactly 2 s ahead -> inside h=2 (t < T <= t+h) ; step at 3.2: 2.8 s ahead -> only h=5,10
    k40, k32 = int(np.argmin(abs(t - 4.0))), int(np.argmin(abs(t - 3.2)))
    assert y[k40].tolist() == [1, 1, 1] and y[k32].tolist() == [0, 1, 1]
    assert (m[t >= 6.0] == 0).all() and (m[t < 6.0] == 1).all() and (y[t >= 6.0] == 0).all(), "steps after onset must be masked"
    y0, m0 = horizon_targets(t, np.nan, False, False, [2, 5, 10]); assert y0.sum() == 0 and m0.all()
    y1, m1 = horizon_targets(t, np.nan, True, False, [2, 5, 10]); assert m1.sum() == 0, "positives without onset are masked"
    assert (y[:, 0] <= y[:, 1]).all() and (y[:, 1] <= y[:, 2]).all(), "y is monotone in the horizon"
    w = category_weights(["a"] * 8 + ["b"] * 2); assert abs(w[:8].sum() - w[8:].sum()) < 1e-5
    print("S4 self-test ok: step grid, horizon targets, masks, category weights")

_selftest_s4()

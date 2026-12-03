# C4 – DTW alignment to reference – Person C
#
# Dynamic Time Warping lines up two swings that run at different speeds,
# so that backswing is compared with backswing and contact with contact.
#
# Each frame is described by the 2D positions of the joints that matter
# for technique (racket arm, free arm, trunk, legs) in the canonical
# (racket-arm-fixed), hip-centred, torso-scaled frame. Sequences are first
# resampled to a common frame rate so that a warp reflects real timing,
# not camera fps. A Sakoe-Chiba band stops the warp from becoming absurd.

import numpy as np

from analysis.common import J, RACKET, OTHER

TARGET_FPS = 18.0  # most THETIS clips are 17–19 fps
BAND = 0.3         # max warp, as a fraction of the longer sequence

DTW_JOINTS = [
    RACKET["shoulder"], RACKET["elbow"], RACKET["wrist"],
    OTHER["shoulder"], OTHER["elbow"], OTHER["wrist"],
    RACKET["hip"], OTHER["hip"],
    RACKET["knee"], OTHER["knee"], RACKET["ankle"], OTHER["ankle"],
]
DTW_COLS = [J[j] for j in DTW_JOINTS]


def resample_fps(seq, fps, target_fps=TARGET_FPS):
    """Linearly resample a (T, ...) sequence from fps to target_fps."""
    seq = np.asarray(seq, dtype=np.float32)
    if abs(fps - target_fps) < 1e-6 or len(seq) < 2:
        return seq.copy()
    duration = (len(seq) - 1) / fps
    n = max(2, int(round(duration * target_fps)) + 1)
    t_old = np.linspace(0, duration, len(seq))
    t_new = np.linspace(0, duration, n)
    flat = seq.reshape(len(seq), -1)
    out = np.stack([np.interp(t_new, t_old, flat[:, i]) for i in range(flat.shape[1])], 1)
    return out.reshape((n,) + seq.shape[1:]).astype(np.float32)


def frame_features(seq):
    """(T, 23, 3) -> (T, D) per-frame vectors used for DTW."""
    return np.asarray(seq)[:, DTW_COLS, :2].reshape(len(seq), -1)


def dtw(a, b, band=BAND):
    """DTW between (n, D) and (m, D) arrays.

    Returns (mean cost along the path, path) where path is a list of
    (i, j) index pairs from (0, 0) to (n-1, m-1).
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    n, m = len(a), len(b)
    w = max(int(np.ceil(band * max(n, m))), abs(n - m))
    cost = np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1))  # (n, m)

    acc = np.full((n + 1, m + 1), np.inf)
    acc[0, 0] = 0.0
    for i in range(1, n + 1):
        lo, hi = max(1, i - w), min(m, i + w)
        for j in range(lo, hi + 1):
            acc[i, j] = cost[i - 1, j - 1] + min(acc[i - 1, j], acc[i, j - 1], acc[i - 1, j - 1])

    i, j, path = n, m, []
    while i > 0 and j > 0:
        path.append((i - 1, j - 1))
        step = np.argmin([acc[i - 1, j - 1], acc[i - 1, j], acc[i, j - 1]])
        if step == 0:
            i, j = i - 1, j - 1
        elif step == 1:
            i -= 1
        else:
            j -= 1
    path.reverse()
    return float(acc[n, m] / len(path)), path


def align(stroke_feats, reference_feats, band=BAND):
    """Align a stroke to a reference.

    Returns dict with
      distance  – mean per-step DTW cost (lower = closer to reference)
      path      – list of (stroke_frame, reference_frame)
      to_ref    – for each stroke frame, the matching reference frame
      to_stroke – for each reference frame, the matching stroke frame
    """
    distance, path = dtw(stroke_feats, reference_feats, band)
    n, m = len(stroke_feats), len(reference_feats)
    to_ref = np.zeros(n, int)
    to_stroke = np.zeros(m, int)
    for i, j in path:  # last match wins; path is monotonic
        to_ref[i] = j
        to_stroke[j] = i
    return {"distance": distance, "path": path, "to_ref": to_ref, "to_stroke": to_stroke}

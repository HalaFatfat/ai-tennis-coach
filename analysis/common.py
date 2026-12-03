# Part C – shared helpers (Person C)
#
# Everything in Part C works on cleaned A3 sequences of shape (T, 23, 3)
# with joint order JOINT_IDS = [0] + list(range(11, 33)).
#
# Two problems are handled here before any analysis:
#
# 1. Racket arm. The THETIS RGB videos appear mirrored: for 46 of 55
#    players the MediaPipe "left" wrist is the fastest on forehands and
#    serves. Averaging raw left/right joints across players would mix
#    racket-arm and free-arm movement. canonicalize() mirrors a sequence
#    so the racket arm always sits on the RACKET_* landmark slots.
#
# 2. Aspect ratio. A2 stored MediaPipe *normalized* image coordinates
#    (x / width, y / height; z on the x scale). One x unit is therefore
#    640 px but one y unit only 480 px in THETIS, which distorts angles and
#    would make phone videos (16:9, portrait) incomparable. square_units()
#    rescales x and z by width/height and re-normalizes by torso length.
#
# 3. Idle frames. Each THETIS clip is ~4 s but the swing is ~1–2 s.
#    swing_window() cuts a fixed-time window around the peak of the
#    (smoothed) racket wrist+elbow speed so DTW and references compare
#    swings, not standing still.

from pathlib import Path

import numpy as np
import pandas as pd

from config import CLEANED

JOINT_IDS = [0] + list(range(11, 33))
J = {joint: i for i, joint in enumerate(JOINT_IDS)}  # MediaPipe id -> column

# Left/right MediaPipe landmark pairs (ids 11–32)
LR_PAIRS = [(a, a + 1) for a in range(11, 33, 2)]

# Canonical frame: after canonicalize(), the racket arm uses these ids.
# (They are MediaPipe's "left" ids because most THETIS players already
#  appear there; the names below are what matters.)
RACKET = {"shoulder": 11, "elbow": 13, "wrist": 15, "hip": 23, "knee": 25, "ankle": 27}
OTHER = {"shoulder": 12, "elbow": 14, "wrist": 16, "hip": 24, "knee": 26, "ankle": 28}

# THETIS folder name -> stroke label used in metadata.csv
STROKE_FOLDERS = {
    "backhand": "Backhand",
    "backhand2hands": "Backhand with two hands",
    "backhand_slice": "Backhand slice",
    "backhand_volley": "Backhand volley",
    "flat_service": "Service flat",
    "forehand_flat": "Forehand flat",
    "forehand_openstands": "Forehand open stance",
    "forehand_slice": "Forehand slice",
    "forehand_volley": "Forehand volley",
    "kick_service": "Service kick",
    "slice_service": "Service slice",
    "smash": "Smash",
}

OVERHEAD = {"Service flat", "Service kick", "Service slice", "Smash"}

# Seconds kept before / after the peak of the swing
WINDOW_GROUNDSTROKE = (1.0, 0.6)
WINDOW_OVERHEAD = (1.5, 0.6)


def cleaned_dir():
    """Cleaned data folder: config.CLEANED if it exists, else ./cleaned."""
    path = Path(CLEANED)
    return path if path.exists() else Path("cleaned")


def load_index():
    """metadata.csv joined with split and cleaned-file path (usable clips only)."""
    import json

    meta = pd.read_csv("data/metadata.csv")
    meta["npz"] = (
        meta["relative_path"].str.replace("\\", "/", regex=False)
        .str.replace(r"\.avi$", ".npz", regex=True)
    )
    with open("data/splits.json") as f:
        splits = json.load(f)
    split_of = {p: name for name, people in splits.items() for p in people}
    meta["split"] = meta["participant_id"].map(split_of)

    root = cleaned_dir()
    meta["path"] = meta["npz"].apply(lambda p: root / p)
    meta = meta[meta["path"].apply(lambda p: p.exists())].reset_index(drop=True)
    return meta


THETIS_IMAGE_SIZE = (640, 480)  # all 1,980 THETIS RGB videos


def square_units(seq, image_size=THETIS_IMAGE_SIZE):
    """Convert cleaned A3 landmarks to equal x/y/z units, hip-centred, torso = 1.

    seq: (T, 23, 3) cleaned landmarks (hip-centred, scaled by A3's torso length).
    image_size: (width, height) of the source video in pixels.
    """
    width, height = image_size
    out = np.asarray(seq, dtype=np.float32).copy()
    out[..., 0] *= width / height
    out[..., 2] *= width / height
    hips = (out[:, J[23]] + out[:, J[24]]) / 2
    out -= hips[:, None, :]
    shoulders = (out[:, J[11], :2] + out[:, J[12], :2]) / 2
    torso = np.median(np.linalg.norm(shoulders, axis=1))
    return out / max(float(torso), 1e-6)


def load_sequence(path, image_size=THETIS_IMAGE_SIZE):
    """Return (landmarks (T, 23, 3) in square units, fps)."""
    with np.load(path) as d:
        if not np.array_equal(d["joint_ids"], JOINT_IDS):
            raise ValueError(f"Unexpected joint order in {path}")
        return square_units(d["landmarks"], image_size), float(d["fps"])


def mirror(seq):
    """Swap left/right landmarks and flip x (sequence is hip-centred)."""
    out = np.asarray(seq, dtype=np.float32).copy()
    for a, b in LR_PAIRS:
        out[:, [J[a], J[b]]] = out[:, [J[b], J[a]]]
    out[..., 0] *= -1
    return out


def _speed(seq, joint, fps):
    xy = seq[:, J[joint], :2]
    s = np.linalg.norm(np.diff(xy, axis=0), axis=1) * fps
    return np.r_[s[:1], s]


def arm_speed_log_ratio(seq, fps):
    """log(max speed of RACKET-slot arm / max speed of OTHER-slot arm)."""
    r = max(_speed(seq, RACKET["wrist"], fps).max(), 1e-6)
    o = max(_speed(seq, OTHER["wrist"], fps).max(), 1e-6)
    return float(np.log(r / o))


def detect_racket_side(seq, fps):
    """'racket_slot' if the RACKET-slot arm is faster, else 'other_slot'.

    Per-clip guess, used when the player's racket arm is unknown
    (e.g. new videos). For THETIS, use the per-player value instead.
    """
    return "racket_slot" if arm_speed_log_ratio(seq, fps) >= 0 else "other_slot"


def canonicalize(seq, fps, needs_mirror=None):
    """Mirror the sequence if needed so the racket arm is on RACKET slots."""
    if needs_mirror is None:
        needs_mirror = detect_racket_side(seq, fps) == "other_slot"
    return mirror(seq) if needs_mirror else np.asarray(seq, dtype=np.float32)


def smooth(x, k=3):
    if len(x) < k:
        return x
    kernel = np.ones(k) / k
    return np.convolve(np.pad(x, k // 2, mode="edge"), kernel, mode="valid")


def swing_speed(seq, fps):
    """Smoothed racket wrist + elbow speed (torso lengths / s)."""
    s = _speed(seq, RACKET["wrist"], fps) + _speed(seq, RACKET["elbow"], fps)
    return smooth(s, 3)


def peak_frame(seq, fps):
    """Frame of the fastest swing moment (proxy for ball contact)."""
    return int(np.argmax(swing_speed(seq, fps)))


def swing_window(seq, fps, stroke_type):
    """Return (start, peak, end) frame indices of the swing (end exclusive)."""
    pre, post = WINDOW_OVERHEAD if stroke_type in OVERHEAD else WINDOW_GROUNDSTROKE
    peak = peak_frame(seq, fps)
    start = max(0, peak - int(round(pre * fps)))
    end = min(len(seq), peak + int(round(post * fps)) + 1)
    return start, peak, end


def contact_frame(seq, fps, stroke_type, peak=None):
    """Best guess of the ball-contact frame.

    Groundstrokes/volleys: the peak-speed frame.
    Serves/smash: at ~17 fps the fastest frame is the arm coming down after
    contact, so contact = highest racket-wrist point in the 0.5 s up to
    (and including) the peak.
    """
    peak = peak_frame(seq, fps) if peak is None else peak
    if stroke_type not in OVERHEAD:
        return peak
    lo = max(0, peak - int(round(0.5 * fps)))
    height = seq[lo:peak + 1, J[RACKET["shoulder"]], 1] - seq[lo:peak + 1, J[RACKET["wrist"]], 1]
    return lo + int(np.argmax(height))


def detect_racket_side_multi(strokes):
    """Majority vote over several strokes of the SAME player.

    strokes: list of (seq, fps). Returns needs_mirror (bool) to pass to
    canonicalize()/give_feedback(). A single clip is right ~82% of the time
    on THETIS validation; voting over a player's strokes is much safer, so
    the demo should decide once per player/video.
    """
    votes = [arm_speed_log_ratio(s, f) for s, f in strokes]
    return bool(np.median(votes) < 0)

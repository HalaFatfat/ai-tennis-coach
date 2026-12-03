# C1 – per-player averaged features – Person C
#
# For every cleaned THETIS clip:
#   1. put the racket arm on the RACKET slots (per-player decision),
#   2. cut the swing window around peak racket speed,
#   3. compute interpretable technique features (used by C2 and C5).
# Then take the median over each player's repetitions so every player
# counts once per stroke.
#
# Run from the repo root:   python -m analysis.player_features
# Outputs:
#   data/racket_arm.csv              one row per player
#   results/c1_stroke_features.csv   one row per clip (all splits)
#   results/c1_player_features.csv   one row per player x stroke (all splits)

from pathlib import Path

import numpy as np
import pandas as pd

from analysis.common import (
    J, RACKET, OTHER, canonicalize, load_index, load_sequence,
    arm_speed_log_ratio, swing_speed, swing_window, contact_frame,
)

# Strokes where the racket arm is clearly the fastest arm
ARM_STROKES = {
    "Forehand flat", "Forehand open stance", "Forehand slice",
    "Forehand volley", "Service flat", "Service kick", "Service slice", "Smash",
}

FEATURES = {
    # name: (description used in feedback sentences, unit)
    "racket_elbow_at_contact": ("racket-arm elbow angle at contact", "deg"),
    "racket_elbow_min": ("smallest racket-arm elbow angle during the swing", "deg"),
    "racket_elbow_rom": ("range of racket-arm elbow motion", "deg"),
    "racket_shoulder_at_contact": ("racket-arm shoulder angle at contact", "deg"),
    "racket_shoulder_max": ("highest racket-arm shoulder angle", "deg"),
    "contact_height": ("racket-wrist height relative to the shoulder at contact", "torso"),
    "free_wrist_height_max": ("highest point of the free (non-racket) hand", "torso"),
    "knee_at_contact": ("average knee angle at contact", "deg"),
    "knee_min": ("deepest knee bend during the swing", "deg"),
    "stance_width_at_contact": ("distance between the feet at contact", "torso"),
    "shoulder_turn": ("shoulder turn (lower = more rotation)", "ratio"),
    "hip_turn": ("hip turn (lower = more rotation)", "ratio"),
    "trunk_lean_at_contact": ("trunk lean from vertical at contact", "deg"),
    "peak_swing_speed": ("peak racket wrist+elbow speed", "torso/s"),
    "forward_swing_time": ("time of the forward swing up to contact", "s"),
}


def angle(seq, a, b, c):
    """3D angle at joint b (degrees) for every frame.

    Uses MediaPipe's depth (z) too: in 2D an arm pointing at the camera
    looks very short and the angle collapses (~30% of clips showed elbow
    angles < 20°; with 3D it is ~2%).
    """
    v1 = seq[:, J[a]] - seq[:, J[b]]
    v2 = seq[:, J[c]] - seq[:, J[b]]
    cos = np.sum(v1 * v2, 1) / np.maximum(
        np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1), 1e-8)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def width(seq, a, b):
    return np.linalg.norm(seq[:, J[a], :2] - seq[:, J[b], :2], axis=1)


def technique_features(seq, fps, stroke_type, window=None):
    """Features of one canonicalized stroke.

    Returns (features dict, (start, contact, end)). Frame indices refer to
    the full sequence; the window end is exclusive.
    """
    start, peak, end = window or swing_window(seq, fps, stroke_type)
    contact = contact_frame(seq, fps, stroke_type, peak)
    w = seq[start:end]
    k = contact - start   # contact index inside the window
    kp = peak - start     # peak-speed index inside the window
    R, O = RACKET, OTHER

    elbow = angle(w, R["shoulder"], R["elbow"], R["wrist"])
    shoulder = angle(w, R["elbow"], R["shoulder"], R["hip"])
    knees = (angle(w, R["hip"], R["knee"], R["ankle"])
             + angle(w, O["hip"], O["knee"], O["ankle"])) / 2

    # image y points down, so "height above shoulder" = shoulder_y - wrist_y
    contact_height = w[k, J[R["shoulder"]], 1] - w[k, J[R["wrist"]], 1]
    free_height = (w[:, J[O["shoulder"]], 1] - w[:, J[O["wrist"]], 1]).max()

    sh_w = width(w, 11, 12)
    hip_w = width(w, 23, 24)

    hips = (w[:, J[23], :2] + w[:, J[24], :2]) / 2
    shoulders = (w[:, J[11], :2] + w[:, J[12], :2]) / 2
    trunk = shoulders[k] - hips[k]
    lean = np.degrees(np.arctan2(abs(trunk[0]), -trunk[1]))  # 0 = upright

    speed = swing_speed(seq, fps)[start:end]
    above = speed[: kp + 1] >= 0.3 * speed[kp]
    first = kp
    while first > 0 and above[first - 1]:
        first -= 1

    f = {
        "racket_elbow_at_contact": elbow[k],
        "racket_elbow_min": elbow.min(),
        "racket_elbow_rom": np.ptp(elbow),
        "racket_shoulder_at_contact": shoulder[k],
        "racket_shoulder_max": shoulder.max(),
        "contact_height": contact_height,
        "free_wrist_height_max": free_height,
        "knee_at_contact": knees[k],
        "knee_min": knees.min(),
        "stance_width_at_contact": abs(w[k, J[27], 0] - w[k, J[28], 0]),
        "shoulder_turn": sh_w.min() / max(sh_w.max(), 1e-6),
        "hip_turn": hip_w.min() / max(hip_w.max(), 1e-6),
        "trunk_lean_at_contact": lean,
        "peak_swing_speed": speed[kp],
        "forward_swing_time": (kp - first) / fps,
    }
    return {name: float(v) for name, v in f.items()}, (start, contact, end)


def racket_arm_table(index):
    """Decide per player whether their clips need mirroring."""
    rows = []
    for _, r in index[index["stroke_type"].isin(ARM_STROKES)].iterrows():
        seq, fps = load_sequence(r["path"])
        rows.append((r["participant_id"], arm_speed_log_ratio(seq, fps)))
    df = pd.DataFrame(rows, columns=["participant_id", "log_ratio"])
    t = df.groupby("participant_id")["log_ratio"].agg(
        median_log_ratio="median",
        agreement=lambda x: max((x >= 0).mean(), (x < 0).mean()),
        clips="size",
    ).reset_index()
    t["needs_mirror"] = t["median_log_ratio"] < 0
    t["confident"] = (t["median_log_ratio"].abs() >= 0.1) & (t["agreement"] >= 0.65)
    return t


def main():
    index = load_index()

    arms = racket_arm_table(index)
    arms.to_csv("data/racket_arm.csv", index=False)
    mirror_of = dict(zip(arms["participant_id"], arms["needs_mirror"]))
    print("Racket arm: mirrored", int(arms["needs_mirror"].sum()), "of", len(arms),
          "players; low confidence:", arms.loc[~arms["confident"], "participant_id"].tolist())

    rows = []
    for _, r in index.iterrows():
        seq, fps = load_sequence(r["path"])
        seq = canonicalize(seq, fps, needs_mirror=mirror_of[r["participant_id"]])
        feats, (start, contact, end) = technique_features(seq, fps, r["stroke_type"])
        rows.append({
            "video": r["npz"], "participant_id": r["participant_id"],
            "stroke_type": r["stroke_type"], "skill_level": r["skill_level"],
            "split": r["split"], "fps": fps, "frames": len(seq),
            "win_start": start, "contact": contact, "win_end": end, **feats,
        })
    strokes = pd.DataFrame(rows)

    Path("results").mkdir(exist_ok=True)
    strokes.to_csv("results/c1_stroke_features.csv", index=False)

    keys = ["participant_id", "stroke_type", "skill_level", "split"]
    players = strokes.groupby(keys)[list(FEATURES)].median().reset_index()
    players["n_clips"] = strokes.groupby(keys).size().values
    players.to_csv("results/c1_player_features.csv", index=False)

    print("Clips:", len(strokes), "| player x stroke rows:", len(players))
    print("Contact in first/last 2 frames of clip:",
          int(((strokes.contact < 2) | (strokes.contact > strokes.frames - 3)).sum()))
    print("Missing values:", int(strokes[list(FEATURES)].isna().sum().sum()))


if __name__ == "__main__":
    main()

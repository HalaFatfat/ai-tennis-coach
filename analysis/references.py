# C3 – expert references per stroke – Person C
#
# For each stroke, build one "expert reference swing" from TRAINING
# experts only, using DTW Barycenter Averaging (DBA):
#   1. start from the medoid (the expert swing closest to all others),
#   2. align every expert swing to the current reference with DTW,
#   3. replace each reference frame by the mean of the frames aligned to it,
#   4. repeat until the reference stops changing.
# A plain frame-by-frame average would blur swings that run at
# different speeds; DBA averages matching phases instead.
#
# Besides the mean pose we store how much experts vary at every reference
# frame (std), so feedback can ignore differences that are normal among
# experts.
#
# Run from the repo root:   python -m analysis.references
# Output: references/<stroke>.npz (+ references/index.json)
#   (.npz files are git-ignored; rerun this script or share via Drive)

import json
from pathlib import Path

import numpy as np
import pandas as pd

from config import REFERENCES
from analysis.common import canonicalize, load_index, load_sequence, swing_window, contact_frame
from analysis.dtw_align import TARGET_FPS, align, dtw, frame_features, resample_fps

DBA_ITERATIONS = 15
MIN_FPS = 15  # skip the few very low-fps clips when building references


def references_dir():
    path = Path(REFERENCES)
    return path if path.exists() else Path("references")


def slug(stroke_type):
    return stroke_type.lower().replace(" ", "_")


def prepare_swing(seq, fps, stroke_type, needs_mirror=None):
    """Canonicalize, cut the swing window and resample to TARGET_FPS.

    Returns (swing (T, 23, 3), contact index inside swing, window in original frames).
    """
    seq = canonicalize(seq, fps, needs_mirror)
    start, peak, end = swing_window(seq, fps, stroke_type)
    contact = contact_frame(seq, fps, stroke_type, peak)
    swing = resample_fps(seq[start:end], fps)
    k = int(round((contact - start) * TARGET_FPS / fps))
    return swing, min(k, len(swing) - 1), (start, contact, end)


def dba(poses, n_iter=DBA_ITERATIONS):
    """DBA over a list of (T_k, 23, 3) swings. Returns (mean_pose, std_pose, alignments)."""
    feats = [frame_features(p) for p in poses]

    # medoid initialisation
    n = len(feats)
    dist = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            dist[i, j] = dist[j, i] = dtw(feats[i], feats[j])[0]
    ref_pose = poses[int(np.argmin(dist.sum(1)))].copy()

    for _ in range(n_iter):
        ref_feats = frame_features(ref_pose)
        sums = np.zeros_like(ref_pose, dtype=float)
        counts = np.zeros(len(ref_pose))
        alignments = []
        for p, f in zip(poses, feats):
            a = align(f, ref_feats)
            alignments.append(a)
            for i, j in a["path"]:
                sums[j] += p[i]
                counts[j] += 1
        new_pose = (sums / counts[:, None, None]).astype(np.float32)
        change = float(np.abs(new_pose - ref_pose).mean())
        ref_pose = new_pose
        if change < 1e-4:
            break

    # spread across experts: each expert's mean pose per reference frame
    per_expert = np.zeros((len(poses),) + ref_pose.shape)
    for e, (p, a) in enumerate(zip(poses, alignments)):
        s = np.zeros_like(ref_pose, dtype=float)
        c = np.zeros(len(ref_pose))
        for i, j in a["path"]:
            s[j] += p[i]
            c[j] += 1
        per_expert[e] = s / c[:, None, None]
    return ref_pose, per_expert.std(0).astype(np.float32), alignments


def build_reference(rows, arms, stroke_type):
    poses, contacts, players = [], [], []
    for _, r in rows.iterrows():
        seq, fps = load_sequence(r["path"])
        if fps < MIN_FPS:
            continue
        swing, k, _ = prepare_swing(seq, fps, stroke_type, arms[r["participant_id"]])
        poses.append(swing)
        contacts.append(k)
        players.append(r["participant_id"])

    mean_pose, std_pose, alignments = dba(poses)
    ref_contacts = [int(a["to_ref"][k]) for a, k in zip(alignments, contacts)]
    return {
        "stroke_type": stroke_type,
        "mean_pose": mean_pose,
        "std_pose": std_pose,
        "contact": int(np.median(ref_contacts)),
        "contact_spread": float(np.std(ref_contacts)),
        "expert_distances": np.array([a["distance"] for a in alignments], np.float32),
        "n_clips": len(poses),
        "n_players": len(set(players)),
        "fps": TARGET_FPS,
    }


def load_reference(stroke_type, folder=None):
    folder = Path(folder) if folder else references_dir()
    with np.load(folder / f"{slug(stroke_type)}.npz", allow_pickle=False) as d:
        return {k: (d[k].item() if d[k].ndim == 0 else d[k]) for k in d.files}


def main():
    index = load_index()
    arms = pd.read_csv("data/racket_arm.csv").set_index("participant_id")["needs_mirror"].to_dict()
    experts = index[(index["split"] == "train") & (index["skill_level"] == "expert")]

    out = references_dir()
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for stroke, rows in experts.groupby("stroke_type"):
        ref = build_reference(rows, arms, stroke)
        np.savez_compressed(out / f"{slug(stroke)}.npz", **ref)
        summary[stroke] = {
            "file": f"{slug(stroke)}.npz", "frames": int(len(ref["mean_pose"])),
            "contact": ref["contact"], "contact_spread_frames": round(ref["contact_spread"], 2),
            "n_clips": ref["n_clips"], "n_players": ref["n_players"],
            "expert_distance_median": round(float(np.median(ref["expert_distances"])), 4),
        }
        print(f"{stroke:<24} frames={summary[stroke]['frames']:>2} contact={ref['contact']:>2} "
              f"(spread {ref['contact_spread']:.1f}) clips={ref['n_clips']} players={ref['n_players']}")
    with open(out / "index.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("Saved to", out)


if __name__ == "__main__":
    main()

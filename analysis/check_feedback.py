# C6 – checking feedback outputs – Person C
#
# Runs give_feedback() on every clip of a held-out split and checks that it
# behaves sensibly. Experts are not perfect, so they can get feedback too,
# but on average beginners should
#   - get flagged more often,
#   - get larger deviations (|z|),
#   - be further from the expert reference (DTW percentile).
# Also writes every sentence to a CSV so a human (or a coach) can compare
# them with the videos.
#
# Run from the repo root:
#   python -m analysis.check_feedback              # validation players (use while developing)
#   python -m analysis.check_feedback --split test # original method (already run)
#   python -m analysis.check_feedback --split test --deployed
#       the FINAL version the demo runs (single spread, low-evidence strokes
#       withheld), chosen by CV on the 47 non-test players; run ONCE.
#       Summaries cover strokes that get technique feedback; withheld clips are
#       counted separately. Writes *_final files.
# Outputs: results/c6_feedback_<split>.csv, results/c6_summary_<split>.json
#
# --spread player (default) = the original method that C6 evaluated; files keep
# their original names. --spread single writes *_single files. Existing files
# are never overwritten unless --overwrite is given. Every stroke is evaluated
# (allow_low_evidence=True), so results stay comparable with the original C6.

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

import analysis.feedback as fb
from analysis.common import load_index
from analysis.player_features import FEATURES  # noqa: F401  (documents dependency)

THRESHOLDS = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]


def run(split, spread="player", deployed=False):
    index = load_index()
    arms = pd.read_csv("data/racket_arm.csv").set_index("participant_id")["needs_mirror"].to_dict()
    rows = []
    for _, r in index[index["split"] == split].iterrows():
        with np.load(r["path"]) as d:  # raw cleaned file, exactly what teammates would pass
            seq, fps = d["landmarks"], float(d["fps"])
        # min_window_coverage=0: the saved C6 results predate the short-clip rule
        # (see fb.WINDOW_FEATURES); 0 keeps them reproducible.
        kw = {"spread": spread, "allow_low_evidence": not deployed, "min_window_coverage": 0.0}
        out = fb.give_feedback(seq, r["stroke_type"], fps, needs_mirror=arms[r["participant_id"]], **kw)
        auto = fb.give_feedback(seq, r["stroke_type"], fps, **kw)  # racket arm detected per clip
        rows.append({
            "video": r["npz"], "participant_id": r["participant_id"],
            "stroke_type": r["stroke_type"], "skill_level": r["skill_level"],
            "status": out["status"], "n_flags": len(out["feedback"]),
            "max_abs_z": max([abs(x["z"]) for x in out["feedback"]], default=0.0),
            "main_feature": out["feedback"][0]["feature"] if out["feedback"] else "",
            "sentence": out["sentence"],
            "dtw_percentile": out["expert_distance_percentile"],
            "frame": out["frame"], "reference_frame": out["reference_frame"],
            "auto_mirror_correct": auto["mirrored"] == bool(arms[r["participant_id"]]),
            "max_abs_z_all": _max_z_any(seq, r["stroke_type"], fps, arms[r["participant_id"]], spread),
        })
    return pd.DataFrame(rows)


def _max_z_any(seq, stroke_type, fps, needs_mirror, spread="player"):
    """Largest beginner-direction |z| with threshold 0 (to sweep thresholds)."""
    old = fb.Z_THRESHOLD
    fb.Z_THRESHOLD = 0.0
    try:
        out = fb.give_feedback(seq, stroke_type, fps, needs_mirror=needs_mirror,
                               spread=spread, allow_low_evidence=True, min_window_coverage=0.0)
    finally:
        fb.Z_THRESHOLD = old
    return max([abs(x["z"]) for x in out["feedback"]], default=0.0)


def summarize(df, deployed=False):
    withheld = int((df["status"] == "insufficient_evidence").sum())
    if deployed:
        df = df[df["status"] != "insufficient_evidence"]
    players = df.groupby(["participant_id", "skill_level"]).agg(
        flagged=("status", lambda s: (s == "ok").mean()),
        max_abs_z=("max_abs_z_all", "median"),
        dtw_percentile=("dtw_percentile", "median"),
    ).reset_index()
    e = players[players["skill_level"] == "expert"]
    b = players[players["skill_level"] == "beginner"]
    summary = {
        "clips": len(df), "players": {"expert": len(e), "beginner": len(b)},
        "flag_rate": {"expert": float(e["flagged"].mean()), "beginner": float(b["flagged"].mean())},
        "median_max_abs_z": {"expert": float(e["max_abs_z"].median()), "beginner": float(b["max_abs_z"].median())},
        "median_dtw_percentile": {"expert": float(e["dtw_percentile"].median()), "beginner": float(b["dtw_percentile"].median())},
        "p_max_abs_z_beginner_gt_expert": float(mannwhitneyu(b["max_abs_z"], e["max_abs_z"], alternative="greater").pvalue),
        "p_dtw_beginner_gt_expert": float(mannwhitneyu(b["dtw_percentile"], e["dtw_percentile"], alternative="greater").pvalue),
        "auto_racket_arm_accuracy": float(df["auto_mirror_correct"].mean()),
        "withheld_clips": withheld,
        "threshold_sweep": {},
    }
    for t in THRESHOLDS:
        fe = (df[df.skill_level == "expert"]["max_abs_z_all"] >= t).mean()
        fbg = (df[df.skill_level == "beginner"]["max_abs_z_all"] >= t).mean()
        summary["threshold_sweep"][str(t)] = {"expert_flag_rate": float(fe), "beginner_flag_rate": float(fbg),
                                             "gap": float(fbg - fe)}
    summary["by_stroke_flag_rate"] = (
        df.assign(flag=df["status"] == "ok").groupby(["stroke_type", "skill_level"])["flag"].mean()
        .unstack().round(2).to_dict()
    )
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--spread", default="player", choices=list(fb.SPREADS))
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--deployed", action="store_true",
                        help="final demo version: --spread single, low-evidence strokes withheld")
    args = parser.parse_args()
    if args.deployed:
        args.spread = "single"
    split = args.split
    suffix = "_final" if args.deployed else ("" if args.spread == "player" else f"_{args.spread}")
    csv_path = Path(f"results/c6_feedback_{split}{suffix}.csv")
    json_path = Path(f"results/c6_summary_{split}{suffix}.json")
    if not args.overwrite and (csv_path.exists() or json_path.exists()):
        raise SystemExit(f"{csv_path} / {json_path} already exist; use --overwrite to replace them.")

    df = run(split, args.spread, args.deployed)
    df.drop(columns=["max_abs_z_all"]).to_csv(csv_path, index=False)
    s = summarize(df, args.deployed)
    s["spread"] = args.spread
    s["deployed"] = bool(args.deployed)
    if args.deployed:
        s["low_evidence_strokes"] = list(fb.LOW_EVIDENCE_STROKES)
    with open(json_path, "w") as f:
        json.dump(s, f, indent=2)

    print(f"Split: {split} | clips {s['clips']} | players {s['players']}")
    print(f"Flagged (threshold {fb.Z_THRESHOLD}): expert {s['flag_rate']['expert']:.0%}, beginner {s['flag_rate']['beginner']:.0%}")
    print(f"Median largest |z|: expert {s['median_max_abs_z']['expert']:.2f}, beginner "
          f"{s['median_max_abs_z']['beginner']:.2f} (p={s['p_max_abs_z_beginner_gt_expert']:.3f})")
    print(f"Median DTW percentile: expert {s['median_dtw_percentile']['expert']:.0f}, beginner "
          f"{s['median_dtw_percentile']['beginner']:.0f} (p={s['p_dtw_beginner_gt_expert']:.3f})")
    print(f"Racket arm: single-clip guess agrees with the per-player vote in {s['auto_racket_arm_accuracy']:.0%} of clips (consistency, not true handedness)")
    print("Threshold sweep (clip flag rate expert / beginner):")
    for t, v in s["threshold_sweep"].items():
        print(f"  z>={t:<5} {v['expert_flag_rate']:.0%} / {v['beginner_flag_rate']:.0%}  gap {v['gap']:+.0%}")


if __name__ == "__main__":
    main()

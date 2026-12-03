# C6 on our own videos – checking feedback on the A8 generalization clips – Person C
#
# Runs give_feedback() on the 111 accepted A8 clips (own_videos/cleaned/) and
# checks the same things as check_feedback.py does on THETIS: beginners should
# get flagged more often and with larger deviations than experts. Nothing is
# tuned here: Z_THRESHOLD, the selected features, LOW_EVIDENCE_STROKES and the
# short-clip rule were all fixed on THETIS before these clips were looked at.
#
# Which expert reference? A8 labels each clip with a stroke FAMILY only
# (forehand, backhand, serve, forehand_volley, backhand_volley, smash), but the
# references are per class (e.g. Service kick). Two modes are evaluated:
#   main  – the family is the true label; within it, the class with the highest
#           probability from Part B's final model (results/b6/predictions/
#           streams.csv, frozen B6 run). Volleys and smash have one class, so
#           only forehand/backhand/serve depend on B's prediction.
#   demo  – what the demo does: feedback_from_prediction() on B's probabilities
#           (confidence checked per family, reference = best class of the
#           predicted family). The reference may be the wrong stroke when B is
#           wrong; demo_family_correct records that. demo12_* is the older
#           variant (B's top-1 class and its 12-class probability).
# Racket arm: one vote per player over that player's clips
# (detect_racket_side_multi), as recommended for the demo.
#
# Run from the repo root (needs only numpy/scipy/pandas; no torch, no models):
#   python -m analysis.check_feedback_own
#   python -m analysis.check_feedback_own --own-dir /path/to/own_videos
# --own-dir: folder with cleaned/*.npz and labels.csv (default ./own_videos,
# else $TENNIS_DATA_ROOT/own_videos).
# Outputs (never overwritten unless --overwrite):
#   results/c6_own_feedback.csv   one row per clip, both modes, every sentence
#   results/c6_own_summary.json   flag rates, |z|, by family / clip length
#   results/c6_own_spotcheck.csv  12 clips to watch next to their sentence
#                                 (fill in the empty columns by hand)

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

import analysis.feedback as fb
from analysis.check_feedback import THRESHOLDS
from analysis.common import JOINT_IDS, detect_racket_side_multi, square_units
from analysis.feedback import FAMILY_CLASSES, FAMILY_OF_CLASS, STROKES, feedback_from_prediction
from config import OWN_VIDEOS

PREDICTIONS = Path("results/b6/predictions/streams.csv")
SHORT_S = 2.0  # THETIS clips are 2-8 s; A8 reports most own clips are shorter
OUT_CSV = Path("results/c6_own_feedback.csv")
OUT_JSON = Path("results/c6_own_summary.json")
OUT_SPOT = Path("results/c6_own_spotcheck.csv")


def prob_col(name):
    return "p_" + name.lower().replace(" ", "_")


def stroke_in_family(pred_row, family):
    """Class of `family` with the highest Part B probability."""
    return max(FAMILY_CLASSES[family], key=lambda c: pred_row[prob_col(c)])


def default_own_dir():
    local = Path("own_videos")
    return local if (local / "labels.csv").exists() else Path(OWN_VIDEOS)


def load_clips(own_dir):
    labels = pd.read_csv(own_dir / "labels.csv")
    acc = labels[labels["accepted"].astype(bool)].sort_values("file_name").reset_index(drop=True)
    on_disk = sorted(p.stem for p in (own_dir / "cleaned").glob("*.npz"))
    if on_disk != list(acc["file_name"]):
        raise SystemExit(f"cleaned/*.npz ({len(on_disk)}) do not match the accepted rows of labels.csv ({len(acc)})")
    unknown = set(acc["stroke"]) - set(FAMILY_CLASSES)
    if unknown:
        raise SystemExit(f"labels.csv has strokes that are not families: {sorted(unknown)}")
    clips = []
    for _, r in acc.iterrows():
        with np.load(own_dir / "cleaned" / f"{r['file_name']}.npz") as d:
            if d["joint_ids"].tolist() != list(JOINT_IDS):
                raise SystemExit(f"{r['file_name']}: unexpected joint order")
            clips.append((r, d["landmarks"].astype(np.float32), float(d["fps"])))
    return clips


def player_arms(clips):
    """needs_mirror per player: majority vote over all of that player's clips."""
    by_player = {}
    for r, seq, fps in clips:
        by_player.setdefault(r["participant_id"], []).append((square_units(seq), fps))
    return {p: detect_racket_side_multi(s) for p, s in by_player.items()}


def max_z_any(seq, stroke, fps, needs_mirror):
    """Largest beginner-direction |z| with threshold 0 (for the threshold sweep)."""
    old = fb.Z_THRESHOLD
    fb.Z_THRESHOLD = 0.0
    try:
        out = fb.give_feedback(seq, stroke, fps, needs_mirror=needs_mirror)
    finally:
        fb.Z_THRESHOLD = old
    return max([abs(x["z"]) for x in out["feedback"]], default=0.0)


def run(own_dir, predictions=PREDICTIONS):
    clips = load_clips(own_dir)
    preds = pd.read_csv(predictions).set_index("clip")
    missing = [r["file_name"] for r, _, _ in clips if r["file_name"] not in preds.index]
    if missing:
        raise SystemExit(f"{len(missing)} clips have no Part B prediction, e.g. {missing[:3]}")
    arms = player_arms(clips)
    rows = []
    for r, seq, fps in clips:
        p = preds.loc[r["file_name"]]
        arm = arms[r["participant_id"]]
        stroke = stroke_in_family(p, r["stroke"])
        out = fb.give_feedback(seq, stroke, fps, needs_mirror=arm)
        no_rule = fb.give_feedback(seq, stroke, fps, needs_mirror=arm, min_window_coverage=0.0)
        pred = {"probabilities": {c: float(p[prob_col(c)]) for c in STROKES}}
        demo = feedback_from_prediction(seq, fps, pred, needs_mirror=arm)
        demo12 = fb.give_feedback(seq, p["pred_class"], fps, confidence=float(p["pred_class_prob"]),
                                  needs_mirror=arm)
        rows.append({
            "clip": r["file_name"], "participant_id": r["participant_id"], "skill_level": r["level"],
            "family": r["stroke"], "stroke_used": stroke,
            "stroke_source": "label" if len(FAMILY_CLASSES[r["stroke"]]) == 1 else "label_family+partB",
            "duration_s": len(seq) / fps, "fps": fps, "short": len(seq) / fps < SHORT_S,
            "window_coverage": out["window_coverage"],
            "skipped_features": ";".join(out["skipped_features"]),
            "status": out["status"], "n_flags": len(out["feedback"]),
            "max_abs_z": max([abs(x["z"]) for x in out["feedback"]], default=0.0),
            "main_feature": out["feedback"][0]["feature"] if out["feedback"] else "",
            "sentence": out["sentence"],
            "dtw_percentile": out["expert_distance_percentile"],
            "frame": out["frame"], "contact_frame": out["contact_frame"],
            "mirrored": out["mirrored"],
            "status_without_short_clip_rule": no_rule["status"],
            "main_feature_without_short_clip_rule": no_rule["feedback"][0]["feature"] if no_rule["feedback"] else "",
            "demo_family": demo["family"], "demo_stroke": demo["stroke_type"],
            "demo_confidence": demo["family_confidence"],
            "demo_family_correct": demo["family"] == r["stroke"],
            "demo_status": demo["status"], "demo_sentence": demo["sentence"],
            "demo12_stroke": p["pred_class"], "demo12_confidence": float(p["pred_class_prob"]),
            "demo12_family_correct": FAMILY_OF_CLASS[p["pred_class"]] == r["stroke"],
            "demo12_status": demo12["status"],
            "max_abs_z_all": max_z_any(seq, stroke, fps, arm),
        })
    return pd.DataFrame(rows)


def _rates(df, status_col="status"):
    """Player-level flag rate (each player counts once), excluding withheld clips."""
    d = df[df[status_col] != "insufficient_evidence"]
    pl = d.assign(flag=d[status_col] == "ok").groupby(["participant_id", "skill_level"])["flag"].mean()
    pl = pl.reset_index()
    clip = d.assign(flag=d[status_col] == "ok").groupby("skill_level")["flag"].agg(["mean", "size"])
    return {
        "player_flag_rate": pl.groupby("skill_level")["flag"].mean().round(3).to_dict(),
        "players": pl["skill_level"].value_counts().to_dict(),
        "clip_flag_rate": clip["mean"].round(3).to_dict(),
        "clips": clip["size"].astype(int).to_dict(),
    }


def summarize(df):
    gradable = df[df["status"] != "insufficient_evidence"]
    players = gradable.groupby(["participant_id", "skill_level"]).agg(
        max_abs_z=("max_abs_z_all", "median"), dtw=("dtw_percentile", "median")).reset_index()
    e = players[players["skill_level"] == "expert"]
    b = players[players["skill_level"] == "beginner"]
    s = {
        "clips": len(df), "withheld_clips": int((df["status"] == "insufficient_evidence").sum()),
        "z_threshold": fb.Z_THRESHOLD, "min_window_coverage": fb.MIN_WINDOW_COVERAGE,
        "main": _rates(df),
        "without_short_clip_rule": _rates(df, "status_without_short_clip_rule"),
        "median_max_abs_z": {"expert": float(e["max_abs_z"].median()), "beginner": float(b["max_abs_z"].median())},
        "p_max_abs_z_beginner_gt_expert": float(mannwhitneyu(b["max_abs_z"], e["max_abs_z"], alternative="greater").pvalue),
        "median_dtw_percentile": {"expert": float(e["dtw"].median()), "beginner": float(b["dtw"].median())},
        "p_dtw_beginner_gt_expert": float(mannwhitneyu(b["dtw"], e["dtw"], alternative="greater").pvalue),
        "full_window_clips": int((df["window_coverage"] >= fb.MIN_WINDOW_COVERAGE).sum()),
        "clips_with_skipped_features": int((df["skipped_features"] != "").sum()),
        "short_clips": int(df["short"].sum()),
        "by_length": {("short" if k else "long"): _rates(g) for k, g in df.groupby("short")},
        "by_family_clip_flag_rate": (
            gradable.assign(flag=gradable["status"] == "ok").groupby(["family", "skill_level"])["flag"].mean()
            .unstack().round(2).to_dict()),
        "main_feature_counts": (
            df[df["status"] == "ok"].groupby(["skill_level", "main_feature"]).size()
            .unstack(0).fillna(0).astype(int).to_dict()),
        "stroke_used_counts": df.groupby(["family", "stroke_used"]).size().rename(lambda x: x).to_dict(),
        "demo": {  # family-level confidence (feedback_from_prediction)
            "family_correct": float(df["demo_family_correct"].mean()),
            "status_counts": df["demo_status"].value_counts().to_dict(),
            "passed_confidence": int((df["demo_status"] != "uncertain_stroke").sum()),
            "family_correct_when_passed": float(df.loc[df["demo_status"] != "uncertain_stroke", "demo_family_correct"].mean()),
            "feedback_on_wrong_family_clips": int(((df["demo_status"] == "ok") & ~df["demo_family_correct"]).sum()),
        },
        "demo12": {  # older variant: B's top-1 class and its 12-class probability
            "family_correct": float(df["demo12_family_correct"].mean()),
            "status_counts": df["demo12_status"].value_counts().to_dict(),
            "passed_confidence": int((df["demo12_status"] != "uncertain_stroke").sum()),
            "family_correct_when_passed": float(df.loc[df["demo12_status"] != "uncertain_stroke", "demo12_family_correct"].mean()),
        },
        "threshold_sweep": {},
    }
    s["stroke_used_counts"] = {f"{k[0]} -> {k[1]}": int(v) for k, v in s["stroke_used_counts"].items()}
    for t in THRESHOLDS:
        fe = (gradable[gradable.skill_level == "expert"]["max_abs_z_all"] >= t).mean()
        fbg = (gradable[gradable.skill_level == "beginner"]["max_abs_z_all"] >= t).mean()
        s["threshold_sweep"][str(t)] = {"expert_flag_rate": float(fe), "beginner_flag_rate": float(fbg),
                                       "gap": float(fbg - fe)}
    return s


def spotcheck(df, n=12, seed=0):
    """Clips to watch: one flagged clip per family x level, then clips without feedback."""
    rng = np.random.default_rng(seed)
    picks = []
    for (fam, lvl), g in df.groupby(["family", "skill_level"]):
        g = g[g["status"] != "insufficient_evidence"]
        if len(g):
            ok = g[g["status"] == "ok"]
            pool = ok if len(ok) else g
            picks.append(pool.iloc[int(rng.integers(len(pool)))]["clip"])
    # fill up with clips that got NO feedback (is "close to the experts" believable?)
    quiet = df[(df["status"] == "no_major_difference") & ~df["clip"].isin(picks)]
    for lvl in ("beginner", "expert", "beginner", "expert"):
        g = quiet[(quiet["skill_level"] == lvl) & ~quiet["clip"].isin(picks)]
        if len(picks) < n and len(g):
            picks.append(g.iloc[int(rng.integers(len(g)))]["clip"])
    picks = picks[:n]
    out = df[df["clip"].isin(picks)][[
        "clip", "skill_level", "family", "stroke_used", "duration_s", "status", "sentence",
        "frame", "contact_frame"]].copy()
    out["video"] = "cropped/" + out["clip"] + ".mp4"
    out["contact_looks_right"] = ""     # yes / no / roughly
    out["feedback_makes_sense"] = ""    # yes / no / can't tell
    out["notes"] = ""
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--own-dir", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    own_dir = args.own_dir or default_own_dir()
    outs = [OUT_CSV, OUT_JSON, OUT_SPOT]
    if not args.overwrite and any(p.exists() for p in outs):
        raise SystemExit("results/c6_own_* already exist; use --overwrite to replace them.")

    df = run(own_dir)
    s = summarize(df)
    df.drop(columns=["max_abs_z_all"]).to_csv(OUT_CSV, index=False)
    with open(OUT_JSON, "w") as f:
        json.dump(s, f, indent=2, default=str)
    spotcheck(df).to_csv(OUT_SPOT, index=False)

    m, w = s["main"], s["without_short_clip_rule"]
    print(f"Own clips: {s['clips']} ({s['withheld_clips']} withheld: low-evidence strokes) | "
          f"players {m['players']}")
    print(f"Clips with the whole swing window: {s['full_window_clips']} | short (<{SHORT_S:g} s): {s['short_clips']}")
    print(f"Flagged, player level: expert {m['player_flag_rate'].get('expert', 0):.0%}, "
          f"beginner {m['player_flag_rate'].get('beginner', 0):.0%}  "
          f"(without short-clip rule: expert {w['player_flag_rate'].get('expert', 0):.0%}, "
          f"beginner {w['player_flag_rate'].get('beginner', 0):.0%})")
    print(f"Median largest |z|: expert {s['median_max_abs_z']['expert']:.2f}, "
          f"beginner {s['median_max_abs_z']['beginner']:.2f} (p={s['p_max_abs_z_beginner_gt_expert']:.3f})")
    print(f"Median DTW percentile: expert {s['median_dtw_percentile']['expert']:.0f}, "
          f"beginner {s['median_dtw_percentile']['beginner']:.0f}")
    d, d12 = s["demo"], s["demo12"]
    print(f"Demo mode (family confidence): {d['passed_confidence']} clips pass the check, right family on "
          f"{d['family_correct_when_passed']:.0%} of them (12-class check: {d12['passed_confidence']}, "
          f"{d12['family_correct_when_passed']:.0%}); {d['feedback_on_wrong_family_clips']} clips get feedback "
          f"against the wrong family")
    print(f"Spot-check list: {OUT_SPOT}")


if __name__ == "__main__":
    main()

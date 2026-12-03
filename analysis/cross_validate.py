# Part C – 5-fold leave-players-out cross-validation
#
# Purpose: evaluate the feedback on many unseen players instead of only 8, and
# make the design choices (spread, low-evidence strokes) on that evidence.
# By default the 8 TEST players are excluded (47 players: train + val), so the
# CV choices never see them and the test split can check the final version
# once (python -m analysis.check_feedback --split test --deployed).
# --include-test reproduces the earlier 55-player run (do not use it to choose
# anything). This script writes only to results/cv/ (or $CV_OUT).
#
# For each fold (players stratified by skill, fixed seed):
#   - fold-train players = the other 4 folds (≈44 players)
#   - C2 is re-run on fold-train players only -> selected features per stroke
#   - expert statistics (median, spread, beginner median) from fold-train only
#   - expert references (DBA) rebuilt from fold-train experts only
#   - give_feedback() is run on every held-out clip with those fold models
#     (the cached model functions in analysis.feedback are swapped for this
#      script only; feedback.py itself is not edited)
# Held-out players never contribute to selection, statistics or references.
#
# Two variants, identical except for the spread used in the robust z:
#   BASELINE  spread from training experts' per-player medians (as in C5)
#   SINGLE    spread from training experts' single strokes (centre, direction
#             and selected features unchanged), because feedback is given on a
#             single stroke, which varies more than a player's median
# Threshold fixed at |z| >= 2.0 (towards the beginner median) for both.
#
# Everything is reported per PLAYER (each player's share of flagged strokes,
# median largest z, median DTW percentile), never per stroke.
#
# Run from the repo root:  python -m analysis.cross_validate
# Outputs (new files only): results/cv/*.csv, results/cv/cv_summary.json

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

import analysis.feedback as fb
from analysis.common import load_index
from analysis.player_features import FEATURES
from analysis.references import build_reference
from analysis.stats_tests import cliffs_delta, run_tests, select_features

N_FOLDS = 5
SEED = 364
THRESHOLD = 2.0
OUT = Path(os.environ.get("CV_OUT", "results/cv"))


def make_folds(players):
    """players: DataFrame participant_id, skill_level -> dict pid -> fold."""
    rng = np.random.default_rng(SEED)
    fold = {}
    for _, g in players.groupby("skill_level"):
        ids = g["participant_id"].to_numpy().copy()
        rng.shuffle(ids)
        for i, p in enumerate(ids):
            fold[p] = i % N_FOLDS
    return fold


def robust_scale(values):
    e = np.asarray(values, float)
    med = float(np.median(e))
    mad = float(np.median(np.abs(e - med))) * 1.4826
    iqr = float(np.subtract(*np.percentile(e, [75, 25]))) / 1.349
    return med, max(mad, iqr, 1e-6)


def fold_models(train_players, train_strokes, index, arms):
    """Everything give_feedback needs, from fold-train players only."""
    stats_df = run_tests(train_players)
    selected_full = select_features(stats_df)
    selected = {k: [x["feature"] for x in v["features"]] for k, v in selected_full.items()}

    stats, single_scale = {}, {}
    for stroke, g in train_players.groupby("stroke_type"):
        exp, beg = g[g["skill_level"] == "expert"], g[g["skill_level"] == "beginner"]
        exp_clips = train_strokes[(train_strokes["stroke_type"] == stroke)
                                  & (train_strokes["skill_level"] == "expert")]
        stats[stroke], single_scale[stroke] = {}, {}
        for f in FEATURES:
            med, scale = robust_scale(exp[f])
            stats[stroke][f] = {
                "expert_median": med, "scale": scale,
                "expert_q25": float(np.percentile(exp[f], 25)),
                "expert_q75": float(np.percentile(exp[f], 75)),
                "beginner_median": float(np.median(beg[f])),
            }
            single_scale[stroke][f] = robust_scale(exp_clips[f])[1]

    train_ids = set(train_players["participant_id"])
    experts = index[index["participant_id"].isin(train_ids) & (index["skill_level"] == "expert")]
    refs = {s: build_reference(rows, arms, s) for s, rows in experts.groupby("stroke_type")}
    return stats_df, selected_full, selected, stats, single_scale, refs


def evaluate_fold(held, models, arms):
    _, _, selected, stats, single_scale, refs = models
    # swap the cached model functions for this fold (script-local, not saved)
    fb._expert_stats = lambda: stats
    fb._selected = lambda: selected
    fb._sources = lambda: {k: v["source"] for k, v in models[1].items()}
    fb._reference = lambda s: refs[s]
    fb.Z_THRESHOLD, fb.MAX_ITEMS = 0.0, 99  # return every beginner-direction z

    rows = []
    for _, r in held.iterrows():
        with np.load(r["path"]) as d:
            seq, fps = d["landmarks"], float(d["fps"])
        # spread="player": z on the original spread; the "single" variant is computed
        # below from the same output. allow_low_evidence: evaluate every stroke.
        out = fb.give_feedback(seq, r["stroke_type"], fps, needs_mirror=arms[r["participant_id"]],
                               spread="player", allow_low_evidence=True,
                               min_window_coverage=0.0)  # saved CV results predate the short-clip rule
        zb = {x["feature"]: abs(x["z"]) for x in out["feedback"]}
        zs = {x["feature"]: abs(x["player_value"] - x["expert_median"]) / single_scale[r["stroke_type"]][x["feature"]]
              for x in out["feedback"]}
        rows.append({
            "video": r["npz"], "participant_id": r["participant_id"],
            "stroke_type": r["stroke_type"], "skill_level": r["skill_level"],
            "max_z_baseline": max(zb.values(), default=0.0),
            "max_z_single": max(zs.values(), default=0.0),
            "main_baseline": max(zb, key=zb.get) if zb and max(zb.values()) >= THRESHOLD else "",
            "main_single": max(zs, key=zs.get) if zs and max(zs.values()) >= THRESHOLD else "",
            "dtw_percentile": out["expert_distance_percentile"],
        })
    df = pd.DataFrame(rows)
    df["flag_baseline"] = df["max_z_baseline"] >= THRESHOLD
    df["flag_single"] = df["max_z_single"] >= THRESHOLD
    return df


def player_table(clips):
    return clips.groupby(["fold", "participant_id", "skill_level"]).agg(
        clips=("video", "size"),
        flag_rate_baseline=("flag_baseline", "mean"),
        flag_rate_single=("flag_single", "mean"),
        median_max_z_baseline=("max_z_baseline", "median"),
        median_max_z_single=("max_z_single", "median"),
        median_dtw_percentile=("dtw_percentile", "median"),
    ).reset_index()


def compare(players, col, rng=None, n_boot=2000):
    """Beginners vs experts on one player-level measure."""
    e = players.loc[players["skill_level"] == "expert", col].to_numpy()
    b = players.loc[players["skill_level"] == "beginner", col].to_numpy()
    res = {
        "n_expert": len(e), "n_beginner": len(b),
        "expert_median": float(np.median(e)), "beginner_median": float(np.median(b)),
        "expert_mean": float(np.mean(e)), "beginner_mean": float(np.mean(b)),
        "cliffs_delta_beginner_vs_expert": cliffs_delta(b, e),
        "p_one_sided": float(mannwhitneyu(b, e, alternative="greater").pvalue),
    }
    if rng is not None:
        boots = [cliffs_delta(rng.choice(b, len(b)), rng.choice(e, len(e))) for _ in range(n_boot)]
        res["delta_ci95"] = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--include-test", action="store_true",
                        help="also use the 8 test players (earlier 55-player run; not for choosing)")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    index = load_index()
    if not args.include_test:
        index = index[index["split"] != "test"].copy()
    arms = pd.read_csv("data/racket_arm.csv").set_index("participant_id")["needs_mirror"].to_dict()
    player_rows = pd.read_csv("results/c1_player_features.csv")     # per-clip features are label-free
    stroke_rows = pd.read_csv("results/c1_stroke_features.csv")     # and computed clip by clip
    kept = set(index["participant_id"])
    player_rows = player_rows[player_rows["participant_id"].isin(kept)]
    stroke_rows = stroke_rows[stroke_rows["participant_id"].isin(kept)]

    people = index.drop_duplicates("participant_id")[["participant_id", "skill_level"]]
    fold_of = make_folds(people)
    index["fold"] = index["participant_id"].map(fold_of)

    all_clips, stability, fold_info = [], [], []
    for k in range(N_FOLDS):
        held_ids = {p for p, f in fold_of.items() if f == k}
        train_players = player_rows[~player_rows["participant_id"].isin(held_ids)]
        train_strokes = stroke_rows[~stroke_rows["participant_id"].isin(held_ids)]
        assert not set(train_players["participant_id"]) & held_ids  # no leakage
        models = fold_models(train_players, train_strokes, index, arms)
        stats_df, selected_full = models[0], models[1]
        clips = evaluate_fold(index[index["fold"] == k], models, arms)
        clips["fold"] = k
        all_clips.append(clips)
        for stroke, v in selected_full.items():
            for x in v["features"]:
                stability.append({"fold": k, "stroke_type": stroke, "feature": x["feature"], "source": v["source"]})
        fold_info.append({
            "fold": k, "held_out_players": sorted(held_ids, key=lambda p: int(p[1:])),
            "n_expert": int(people[people.participant_id.isin(held_ids)].skill_level.eq("expert").sum()),
            "n_beginner": int(people[people.participant_id.isin(held_ids)].skill_level.eq("beginner").sum()),
            "n_selected": int(stats_df["selected"].sum()),
            "strict_strokes": sum(v["source"] == "fdr" for v in selected_full.values()),
        })
        print(f"fold {k}: held out {fold_info[-1]['n_expert']} experts + {fold_info[-1]['n_beginner']} beginners, "
              f"{fold_info[-1]['n_selected']} features selected, {fold_info[-1]['strict_strokes']} strict strokes")

    clips = pd.concat(all_clips, ignore_index=True)
    players = player_table(clips)
    clips.to_csv(OUT / "cv_clips.csv", index=False)
    players.to_csv(OUT / "cv_players.csv", index=False)

    stab = pd.DataFrame(stability)
    stab_summary = (stab.groupby(["stroke_type", "feature"]).size().rename("folds_selected")
                    .reset_index().sort_values(["stroke_type", "folds_selected"], ascending=[True, False]))
    stab_summary.to_csv(OUT / "cv_feature_stability.csv", index=False)

    rng = np.random.default_rng(SEED)
    measures = ["flag_rate_baseline", "flag_rate_single", "median_max_z_baseline",
                "median_max_z_single", "median_dtw_percentile"]
    overall = {m: compare(players, m, rng) for m in measures}

    per_fold = []
    for k in range(N_FOLDS):
        pf = players[players["fold"] == k]
        row = {"fold": k}
        for m in ["flag_rate_baseline", "flag_rate_single", "median_dtw_percentile"]:
            c = compare(pf, m)
            row[f"{m}_expert_mean"] = round(c["expert_mean"], 3)
            row[f"{m}_beginner_mean"] = round(c["beginner_mean"], 3)
            row[f"{m}_delta"] = round(c["cliffs_delta_beginner_vs_expert"], 3)
            row[f"{m}_p"] = round(c["p_one_sided"], 4)
        per_fold.append(row)
    pd.DataFrame(per_fold).to_csv(OUT / "cv_folds.csv", index=False)

    # per stroke, still player level: each player's flag share on that stroke
    by_stroke = []
    for (stroke), g in clips.groupby("stroke_type"):
        pl = g.groupby(["participant_id", "skill_level"])[["flag_baseline", "flag_single"]].mean().reset_index()
        row = {"stroke_type": stroke}
        for v in ["baseline", "single"]:
            c = compare(pl, f"flag_{v}")
            row[f"{v}_expert_rate"] = round(c["expert_mean"], 3)
            row[f"{v}_beginner_rate"] = round(c["beginner_mean"], 3)
            row[f"{v}_delta"] = round(c["cliffs_delta_beginner_vs_expert"], 3)
        by_stroke.append(row)
    pd.DataFrame(by_stroke).to_csv(OUT / "cv_by_stroke.csv", index=False)

    agree = (clips["main_baseline"] == clips["main_single"]).mean()
    summary = {
        "design": {"folds": N_FOLDS, "seed": SEED, "threshold": THRESHOLD, "unit": "player",
                   "test_players_included": bool(args.include_test),
                   "players": int(len(players)), "clips": int(len(clips))},
        "folds": fold_info, "overall": overall,
        "main_sentence_feature_agreement_between_variants": float(agree),
    }
    with open(OUT / "cv_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nHeld-out players: {len(players)} ({(players.skill_level=='expert').sum()} experts, "
          f"{(players.skill_level=='beginner').sum()} beginners), clips {len(clips)}")
    for m in measures:
        o = overall[m]
        print(f"{m:<24} expert mean {o['expert_mean']:.2f} | beginner mean {o['beginner_mean']:.2f} | "
              f"delta {o['cliffs_delta_beginner_vs_expert']:+.2f} CI95 [{o['delta_ci95'][0]:+.2f}, "
              f"{o['delta_ci95'][1]:+.2f}] | p {o['p_one_sided']:.1e}")
    print(f"main sentence feature identical in both variants: {agree:.0%}")


if __name__ == "__main__":
    main()

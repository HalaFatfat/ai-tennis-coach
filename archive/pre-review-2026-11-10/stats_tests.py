# C2 – Mann-Whitney, effect sizes, Benjamini-Hochberg – Person C
#
# For each stroke separately, compare experts vs beginners on the C1
# per-player features (TRAINING participants only, one value per player).
#   - Mann-Whitney U (two-sided)
#   - Cliff's delta effect size (+ = experts higher)
#   - Benjamini-Hochberg FDR correction across the features of that stroke
#
# A feature is SELECTED for feedback on a stroke if q < ALPHA and
# |delta| >= MIN_DELTA (at least a "medium" effect). If a stroke has no
# selected feature, the FALLBACK_K largest effects with uncorrected
# p < ALPHA are used instead and marked as fallback.
#
# Run from the repo root:   python -m analysis.stats_tests
# Outputs:
#   results/c2_stats.csv               every stroke x feature test
#   results/c2_selected_features.json  features to use for feedback

import json

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from analysis.player_features import FEATURES

ALPHA = 0.05
MIN_DELTA = 0.33  # Romano et al. thresholds: 0.147 small, 0.33 medium, 0.474 large
FALLBACK_K = 3


def cliffs_delta(x, y):
    """P(x > y) - P(x < y) for independent samples x, y."""
    x = np.asarray(x)[:, None]
    y = np.asarray(y)[None, :]
    return float(((x > y).sum() - (x < y).sum()) / (x.size * y.size))


def magnitude(d):
    d = abs(d)
    if d < 0.147:
        return "negligible"
    if d < 0.33:
        return "small"
    if d < 0.474:
        return "medium"
    return "large"


def benjamini_hochberg(p):
    """BH-adjusted q-values (same order as p)."""
    p = np.asarray(p, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(q, 1.0)
    return out


def run_tests(players):
    rows = []
    for stroke, group in players.groupby("stroke_type"):
        exp = group[group["skill_level"] == "expert"]
        beg = group[group["skill_level"] == "beginner"]
        stroke_rows = []
        for feat in FEATURES:
            e, b = exp[feat].values, beg[feat].values
            _, p = mannwhitneyu(e, b, alternative="two-sided")
            d = cliffs_delta(e, b)
            stroke_rows.append({
                "stroke_type": stroke, "feature": feat,
                "n_expert": len(e), "n_beginner": len(b),
                "median_expert": float(np.median(e)),
                "median_beginner": float(np.median(b)),
                "p": float(p), "cliffs_delta": d, "magnitude": magnitude(d),
            })
        q = benjamini_hochberg([r["p"] for r in stroke_rows])
        for r, qv in zip(stroke_rows, q):
            r["q"] = float(qv)
            r["selected"] = bool(qv < ALPHA and abs(r["cliffs_delta"]) >= MIN_DELTA)
        rows.extend(stroke_rows)
    return pd.DataFrame(rows)


def select_features(stats):
    selected = {}
    for stroke, g in stats.groupby("stroke_type"):
        chosen = g[g["selected"]]
        source = "fdr"
        if chosen.empty:
            chosen = g[g["p"] < ALPHA]
            source = "fallback"
        chosen = chosen.reindex(
            chosen["cliffs_delta"].abs().sort_values(ascending=False).index)
        if source == "fallback":
            chosen = chosen.head(FALLBACK_K)
        selected[stroke] = {
            "source": source if not chosen.empty else "none",
            "features": [
                {
                    "feature": r.feature,
                    "expert_median": round(r.median_expert, 3),
                    "beginner_median": round(r.median_beginner, 3),
                    "cliffs_delta": round(r.cliffs_delta, 3),
                    "q": round(r.q, 4),
                }
                for r in chosen.itertuples()
            ],
        }
    return selected


def main():
    players = pd.read_csv("results/c1_player_features.csv")
    train = players[players["split"] == "train"]

    stats = run_tests(train)
    stats.to_csv("results/c2_stats.csv", index=False)

    selected = select_features(stats)
    with open("results/c2_selected_features.json", "w") as f:
        json.dump(selected, f, indent=2)

    print(f"Training players: {train['participant_id'].nunique()}")
    print(f"Tests: {len(stats)} | selected (q<{ALPHA}, |delta|>={MIN_DELTA}):",
          int(stats["selected"].sum()))
    for stroke, s in selected.items():
        names = ", ".join(f"{x['feature']} ({x['cliffs_delta']:+.2f})" for x in s["features"])
        print(f"  {stroke:<24} [{s['source']}] {names or '-'}")


if __name__ == "__main__":
    main()

"""B6 - descriptive breakdowns of the cnn and streams results (read-only; does not change the verdict).

    conda run -n tennis python -B evaluation/b6_breakdowns.py

Reads only the saved results/b6/predictions/{cnn,streams}.csv (written by b6_metrics.py)
and writes results/b6/breakdowns.csv. Groups:
  mirrored / not mirrored (per-clip handedness rule; same for both models)
  participants whose clips were all / never / partly mirrored
  short (< 2 s) / long (>= 2 s) clips
Per group: n clips, n participants, families present, n per family, and family accuracy
and macro-F1 (all 6 families, zero_division=0, as in b6_metrics.py) for each model.
Small groups and groups with a family missing give unstable macro-F1; family mix
differs between groups. Descriptive only.
"""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import pandas as pd  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

from models.families import FAMILIES  # noqa: E402

OUT = REPO / "results" / "b6"
MODELS = ("cnn", "streams")
SHORT_S = 2.0


def main():
    target = OUT / "breakdowns.csv"
    if target.exists():
        sys.exit(f"STOP: refusing to overwrite {target}")
    preds = {m: pd.read_csv(OUT / "predictions" / f"{m}.csv") for m in MODELS}
    ref = preds[MODELS[0]]
    for m in MODELS[1:]:
        for col in ("clip", "participant", "level", "true_family", "duration_s", "mirrored"):
            if not preds[m][col].equals(ref[col]):
                sys.exit(f"STOP: {m}: column {col} differs from {MODELS[0]}")
    if len(ref) != 111:
        sys.exit(f"STOP: expected 111 clips, got {len(ref)}")

    mirrored = ref["mirrored"].astype(bool)
    share = mirrored.groupby(ref["participant"]).transform("mean")
    short = ref["duration_s"] < SHORT_S
    groups = [
        ("mirroring", "mirrored", mirrored),
        ("mirroring", "not mirrored", ~mirrored),
        ("participant", "all clips mirrored", share == 1),
        ("participant", "no clip mirrored", share == 0),
        ("participant", "mixed", (share > 0) & (share < 1)),
        ("duration", f"short (< {SHORT_S:g} s)", short),
        ("duration", f"long (>= {SHORT_S:g} s)", ~short),
    ]

    rows = []
    for kind, name, sel in groups:
        d = ref[sel]
        row = {"breakdown": kind, "group": name, "n_clips": int(sel.sum()),
               "n_participants": int(d["participant"].nunique()),
               "n_families_present": int(d["true_family"].nunique()),
               "families_missing": ";".join(f for f in FAMILIES if f not in set(d["true_family"])),
               **{f"n_{f}": int((d["true_family"] == f).sum()) for f in FAMILIES}}
        for m in MODELS:
            p = preds[m][sel]
            row[f"{m}_accuracy"] = float((p["true_family"] == p["pred_family"]).mean())
            row[f"{m}_macro_f1"] = float(f1_score(p["true_family"], p["pred_family"], labels=list(FAMILIES),
                                                  average="macro", zero_division=0))
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(target, index=False)
    pd.set_option("display.width", 200)
    print(out.round(3).to_string(index=False))
    print(f"-> {target}")


if __name__ == "__main__":
    main()

"""B6 - 6-family confusion matrices for the reference data (read-only; no model is run).

    conda run -n tennis python -B evaluation/b6_reference_confusion.py

Family rule A (models.families: highest summed family probability), as in b6_metrics.py.
  THETIS test : results/b5/predictions.npz (saved B5 test predictions): cnn, stgcn, rf
  CV          : saved fold-model validation outputs, 3-seed ensemble per fold (for streams
                all 6 models), pooled over the 5 folds: cnn, stgcn, streams
The CV loading, checks and averaging are imported from evaluation/b6_metrics.py, so they
are the same code. As a cross-check, accuracy and macro-F1 from each matrix must equal
results/b6/thetis_family.csv and the pooled columns of results/b6/cv_family.csv.

Writes results/b6/confusion_reference/{thetis,cv}__<model>.csv (counts, rows = true,
columns = predicted) and prints the largest off-diagonal confusions next to the ones on
the 111 generalization clips (results/b6/confusion/<model>__all.csv).
"""

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import confusion_matrix, f1_score  # noqa: E402

from evaluation.b6_metrics import (CLASS_FAM_IDX, CV_ROWS, CV_SEEDS, align,  # noqa: E402
                                   class12_to_family_pred, load_cv_run)
from models.dataset import CLASS_NAMES  # noqa: E402
from models.families import FAMILIES  # noqa: E402

B6 = REPO / "results" / "b6"
OUT = B6 / "confusion_reference"
LABELS = list(range(len(FAMILIES)))
TOP = 6


def stop(msg):
    sys.exit(f"STOP: {msg}")


def to_frame(cm):
    return pd.DataFrame(cm, index=[f"true_{f}" for f in FAMILIES], columns=[f"pred_{f}" for f in FAMILIES])


def check(y, p, acc, f1, what):
    got_acc = float(np.mean(y == p))
    got_f1 = float(f1_score(y, p, labels=LABELS, average="macro", zero_division=0))
    if abs(got_acc - acc) > 1e-12 or abs(got_f1 - f1) > 1e-12:
        stop(f"{what}: accuracy/macro-F1 {got_acc}, {got_f1} differ from saved {acc}, {f1}")


def thetis():
    z = np.load(REPO / "results" / "b5" / "predictions.npz", allow_pickle=False)
    if list(z["class_names"]) != list(CLASS_NAMES):
        stop("B5 predictions class order differs from CLASS_NAMES")
    saved = pd.read_csv(B6 / "thetis_family.csv").set_index("model")
    y = CLASS_FAM_IDX[z["labels"]]
    out = {}
    for name, model in (("cnn1d_ensemble5", "cnn"), ("stgcn_ensemble5", "stgcn"), ("random_forest", "rf")):
        p = class12_to_family_pred(z[f"probs__{name}"].astype(np.float64))
        check(y, p, saved.loc[model, "family_accuracy"], saved.loc[model, "family_macro_f1"], f"THETIS {model}")
        out[model] = confusion_matrix(y, p, labels=LABELS)
    return out


def cv():
    folds = json.loads((REPO / "results" / "b4" / "folds.json").read_text())["folds"]
    test_players = set(json.loads((REPO / "data" / "splits.json").read_text())["test"])
    saved = pd.read_csv(B6 / "cv_family.csv").set_index("row")
    members = sorted({mv for parts in CV_ROWS.values() for mv in parts})
    outs = {(m, v, f, s): load_cv_run(m, v, f, s, folds[f], test_players)
            for (m, v) in members for f in range(len(folds)) for s in CV_SEEDS}
    res = {}
    for row, parts in CV_ROWS.items():
        ys, ps = [], []
        for f in range(len(folds)):
            ref = outs["cnn1d", "J", f, CV_SEEDS[0]]
            seed_probs = [np.mean([align(ref, outs[m, v, f, s]) for (m, v) in parts], axis=0) for s in CV_SEEDS]
            ys.append(CLASS_FAM_IDX[ref["labels"]])
            ps.append(class12_to_family_pred(np.mean(seed_probs, axis=0)))
        y, p = np.concatenate(ys), np.concatenate(ps)
        check(y, p, saved.loc[row, "family_accuracy_3seed_ensemble_pooled"],
              saved.loc[row, "family_macro_f1_3seed_ensemble_pooled"], f"CV {row}")
        res[row.split(" ")[0]] = confusion_matrix(y, p, labels=LABELS)
    return res


def top_confusions(cm):
    """Largest off-diagonal cells as 'true->pred n/row_total (share)'."""
    cells = [(cm[i, j], i, j) for i in LABELS for j in LABELS if i != j and cm[i, j] > 0]
    cells.sort(key=lambda c: (-c[0] / cm[c[1]].sum(), -c[0]))
    return [f"{FAMILIES[i]}->{FAMILIES[j]} {n}/{cm[i].sum()} ({n / cm[i].sum():.0%})" for n, i, j in cells[:TOP]]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    mats = {("thetis", m): cm for m, cm in thetis().items()}
    mats.update({("cv", m): cm for m, cm in cv().items()})
    targets = {k: OUT / f"{k[0]}__{k[1]}.csv" for k in mats}
    clash = [str(t) for t in targets.values() if t.exists()]
    if clash:
        stop(f"refusing to overwrite {clash}")
    for k, cm in mats.items():
        to_frame(cm).to_csv(targets[k])

    for m in ("cnn", "stgcn", "rf", "streams"):
        print(f"=== {m}: largest confusions (share of the true family's clips)")
        gen = pd.read_csv(B6 / "confusion" / f"{m}__all.csv", index_col=0).to_numpy()
        for src, cm in (("111 clips", gen), ("THETIS test", mats.get(("thetis", m))),
                        ("CV pooled", mats.get(("cv", m)))):
            if cm is None:
                print(f"  {src:12s}: n/a")
                continue
            print(f"  {src:12s} (n={cm.sum()}): " + "; ".join(top_confusions(cm)))
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()

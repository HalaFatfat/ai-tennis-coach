"""Stroke-family analysis of saved predictions (git-ignored helper; tracked code stays at dac4ca6).

    python -B runs/families/family_analysis.py

No model is run. Reads: saved CV validation outputs (B4 stage 3 J runs, runs/streams/ runs) and the
existing B5 test predictions file results/b5/predictions.npz (read only; no new evaluation).
Writes results/families/.
"""

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import confusion_matrix  # noqa: E402

from models.dataset import CLASS_NAMES, NUM_CLASSES  # noqa: E402
from models.streams_cv import (N_FOLDS, SEEDS, VARIANTS, align, assert_no_test_players,  # noqa: E402
                               fold_files, is_done, load_outputs, macro_f1, run_dir, test_players)

OUT = REPO / "results" / "families"
STREAMS_COMMIT = "dac4ca6f988a1604eea55e1ff3f9b3077741a6bd"
B4_COMMIT = "a3dcbed9f6d13035ace7d9cb814f20620cd1c962"
B5_PRED = REPO / "results" / "b5" / "predictions.npz"
B5_KEY = "cnn1d_ensemble5"
FAMILY_ORDER = ["forehand", "backhand", "serve", "volley", "smash"]
FAMILY = {"Forehand flat": "forehand", "Forehand open stance": "forehand", "Forehand slice": "forehand",
          "Backhand": "backhand", "Backhand with two hands": "backhand", "Backhand slice": "backhand",
          "Service flat": "serve", "Service kick": "serve", "Service slice": "serve",
          "Forehand volley": "volley", "Backhand volley": "volley",
          "Smash": "smash"}
N_CV_CLIPS = 1631


def accuracy(labels, pred):
    return float(np.mean(pred == labels))


def load_run(model, variant, fold, seed, fold_players):
    d = run_dir(model, variant, fold, seed)
    assert is_done(d), d
    c = json.loads((d / "config.json").read_text())
    assert c["git_dirty"] is False and c["git_commit"] == (B4_COMMIT if variant == "J" else STREAMS_COMMIT), d
    assert c["data"].get("streams", ["joint"]) == list(VARIANTS.get(variant, ("joint",))), d
    assert c["class_names"] == list(CLASS_NAMES), f"class order differs: {d}"
    assert_no_test_players(c["data"]["participants"]["train"] + c["data"]["participants"]["val"], str(d))
    o = load_outputs(d)
    assert len(set(o["paths"])) == len(o["paths"]) and set(o["pids"]) == set(fold_players), d
    assert_no_test_players(o["pids"], str(d))
    return o


def cv_set(parts, folds, earlier_csv, earlier_row_col, earlier_row):
    """Per-fold 3-seed (x members) ensemble, pooled over folds; checks fold scores against earlier CSV."""
    earlier = pd.read_csv(earlier_csv)
    earlier = earlier[earlier[earlier_row_col] == earlier_row].set_index("fold")
    paths, labels, probs, pids, checks = [], [], [], [], []
    for f in range(N_FOLDS):
        ref = load_run("cnn1d", "J", f, SEEDS[0], folds[f])  # path order of the earlier steps
        # same arithmetic as the earlier steps: per seed, mean over members; then mean over the 3 seeds
        ens = np.mean([np.mean([align(ref, load_run(m, v, f, s, folds[f])) for (m, v) in parts], axis=0)
                       for s in SEEDS], axis=0)
        f1, acc = macro_f1(ref["labels"], ens), accuracy(ref["labels"], ens.argmax(1))
        e_f1, e_acc = earlier.loc[f, "ensemble_f1"], earlier.loc[f, "ensemble_accuracy"]
        checks.append({"fold": f, "f1": f1, "earlier_f1": e_f1, "acc": acc, "earlier_acc": e_acc,
                       "match": f1 == e_f1 and acc == e_acc})
        paths += ref["paths"]; labels.append(ref["labels"]); probs.append(ens); pids += ref["pids"]
    assert len(paths) == len(set(paths)) == N_CV_CLIPS, (len(paths), len(set(paths)))
    assert_no_test_players(pids, "pooled CV set")
    return {"paths": paths, "labels": np.concatenate(labels), "pred": np.concatenate(probs).argmax(1),
            "checks": checks}


def test_set():
    z = np.load(B5_PRED, allow_pickle=False)
    assert list(z["class_names"]) == list(CLASS_NAMES), "B5 class order differs"
    sel = json.loads((REPO / "results" / "b5" / "selection.json").read_text())
    assert sel["selected_classifier"] == "cnn1d" and B5_KEY in sel["headline_result"]["cnn1d"], sel["headline_result"]
    paths = [str(p) for p in z["video_paths"]]
    assert len(paths) == len(set(paths)) == 272
    assert set(map(str, z["participant_ids"])) <= test_players(), "B5 predictions contain non-test players"
    pred = z[f"pred__{B5_KEY}"]
    assert np.array_equal(pred, z[f"probs__{B5_KEY}"].argmax(1)), "saved pred != argmax of saved probs"
    summ = pd.read_csv(REPO / "results" / "b5" / "metrics.csv")
    return {"paths": paths, "labels": z["labels"], "pred": pred, "probs": z[f"probs__{B5_KEY}"], "metrics": summ}


def family_analysis(name, s):
    y, p = s["labels"], s["pred"]
    fam = np.array([FAMILY_ORDER.index(FAMILY[c]) for c in CLASS_NAMES])
    fy, fp = fam[y], fam[p]
    cm12 = confusion_matrix(y, p, labels=list(range(NUM_CLASSES)))
    cm5 = confusion_matrix(fy, fp, labels=list(range(len(FAMILY_ORDER))))
    err = y != p
    within = int(np.sum(err & (fy == fp)))
    across = int(np.sum(err & (fy != fp)))
    pairs = [(int(cm12[i, j]), CLASS_NAMES[i], CLASS_NAMES[j],
              "within" if fam[i] == fam[j] else "across")
             for i in range(NUM_CLASSES) for j in range(NUM_CLASSES) if i != j and cm12[i, j] > 0]
    pairs.sort(key=lambda t: (-t[0], t[1], t[2]))
    return {"set": name, "n": int(len(y)), "acc12": accuracy(y, p), "f1_12": macro_f1(y, np.eye(NUM_CLASSES)[p]),
            "family_acc": float(np.mean(fy == fp)), "cm5": cm5, "cm12": cm12,
            "n_errors": int(err.sum()), "within": within, "across": across, "top10": pairs[:10]}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    assert set(FAMILY) == set(CLASS_NAMES) and len(FAMILY) == NUM_CLASSES
    L = ["STROKE-FAMILY ANALYSIS (saved predictions only; no model run; no new test evaluation)", "",
         "family mapping (exact class_names):"]
    L += [f"  {i:2d} {c!r:28s} -> {FAMILY[c]}" for i, c in enumerate(CLASS_NAMES)]

    _, folds = fold_files()
    sets = {
        "CV CNN J (3-seed ensemble per fold, pooled)":
            cv_set([("cnn1d", "J")], folds, REPO / "results/streams/cnn1d_cv_per_fold.csv", "variant", "J"),
        "CV primary ensemble CNN JBM + ST-GCN JM (6-model average per fold, pooled)":
            cv_set([("cnn1d", "JBM"), ("stgcn", "JM")], folds, REPO / "results/ensemble/cv_per_fold.csv",
                   "row", "ens_CNN-JBM_STGCN-JM"),
        f"THETIS test, B5 model ({B5_KEY}, saved predictions)": test_set(),
    }

    rows, pair_rows, cm_rows = [], [], []
    for name, s in sets.items():
        r = family_analysis(name, s)
        L += ["", "=" * 100, name, "=" * 100]
        if "checks" in s:
            L.append("check: per-fold 3-seed ensemble scores recomputed vs the earlier fold-level results")
            for c in s["checks"]:
                L.append(f"  fold {c['fold']}: F1 {c['f1']:.6f} (earlier {c['earlier_f1']:.6f})  "
                         f"acc {c['acc']:.6f} (earlier {c['earlier_acc']:.6f})  "
                         f"{'exact match' if c['match'] else 'MISMATCH'}")
            if not all(c["match"] for c in s["checks"]):
                print("\n".join(L)); sys.exit("STOP: fold scores do not match the earlier results")
            L.append(f"POOLED over {r['n']} out-of-fold clips (not expected to equal the fold-averaged numbers): "
                     f"12-class accuracy {r['acc12']:.4f}, macro-F1 {r['f1_12']:.4f}")
        else:
            m = s["metrics"].set_index("model").loc[B5_KEY]
            ok = abs(r["acc12"] - m["accuracy"]) < 1e-9 and abs(r["f1_12"] - m["macro_f1"]) < 1e-9
            L.append(f"file: {B5_PRED.relative_to(REPO)} (key {B5_KEY}); recomputed accuracy {r['acc12']:.6f}, "
                     f"macro-F1 {r['f1_12']:.6f}; results/b5/metrics.csv: {m['accuracy']:.6f}, {m['macro_f1']:.6f} "
                     f"-> {'match' if ok else 'MISMATCH'}")
            if not ok:
                print("\n".join(L)); sys.exit("STOP: B5 test scores do not match")
        L.append(f"family accuracy: {r['family_acc']:.4f}")
        L.append("family confusion (rows = true, columns = predicted):")
        L.append(f"  {'':10s}" + "".join(f"{f:>10s}" for f in FAMILY_ORDER) + f"{'total':>8s}")
        for i, f in enumerate(FAMILY_ORDER):
            L.append(f"  {f:10s}" + "".join(f"{v:10d}" for v in r["cm5"][i]) + f"{r['cm5'][i].sum():8d}")
            cm_rows += [{"set": name, "true_family": f, "pred_family": g, "count": int(r["cm5"][i, j])}
                        for j, g in enumerate(FAMILY_ORDER)]
        ne = r["n_errors"]
        L.append(f"errors: {ne} of {r['n']}; within the correct family {r['within']} ({r['within'] / ne:.1%}), "
                 f"across families {r['across']} ({r['across'] / ne:.1%})")
        L.append("10 most frequent confusions (true -> predicted):")
        for k, (cnt, t, pr, kind) in enumerate(r["top10"], 1):
            L.append(f"  {k:2d}. {cnt:3d}  {t} -> {pr}  [{kind}]")
            pair_rows.append({"set": name, "rank": k, "count": cnt, "true": t, "predicted": pr, "family": kind})
        rows.append({"set": name, "n_clips": r["n"], "accuracy_12": r["acc12"], "macro_f1_12": r["f1_12"],
                     "family_accuracy": r["family_acc"], "n_errors": ne, "errors_within_family": r["within"],
                     "errors_across_families": r["across"], "share_within": r["within"] / ne})

    pd.DataFrame(rows).to_csv(OUT / "summary.csv", index=False)
    pd.DataFrame(cm_rows).to_csv(OUT / "family_confusion.csv", index=False)
    pd.DataFrame(pair_rows).to_csv(OUT / "top_confusions.csv", index=False)
    (OUT / "family_mapping.json").write_text(json.dumps({c: FAMILY[c] for c in CLASS_NAMES}, indent=2) + "\n")
    text = "\n".join(L)
    (OUT / "report.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()

"""CNN + ST-GCN ensemble from saved CV validation outputs (git-ignored helper; tracked code stays at dac4ca6).

    python -B runs/ensemble/ensemble_cv.py

No training, no test data: only val_outputs.npz of the B4 stage 3 J runs and the runs/streams/ runs
are read. Rule: results/ensemble/decision_rule.json (written before this script was run).
Writes results/ensemble/{cv_per_fold,cv_summary,per_class_f1}.csv, decision.json, report.txt.
"""

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from models.dataset import CLASS_NAMES, NUM_CLASSES  # noqa: E402
from models.streams_cv import (N_FOLDS, SEEDS, SERVES, SLICE_VOLLEY, VARIANTS, align,  # noqa: E402
                               assert_no_test_players, fold_files, is_done, load_outputs,
                               macro_f1, per_class_f1, run_dir)

OUT = REPO / "results" / "ensemble"
RULE = json.loads((OUT / "decision_rule.json").read_text())
STREAMS_COMMIT = "dac4ca6f988a1604eea55e1ff3f9b3077741a6bd"
B4_COMMIT = "a3dcbed9f6d13035ace7d9cb814f20620cd1c962"
LABEL = {("cnn1d", "J"): "CNN J", ("stgcn", "J"): "ST-GCN J",
         ("cnn1d", "JBM"): "CNN JBM", ("stgcn", "JM"): "ST-GCN JM"}
PRIMARY = RULE["primary_ensemble"]["name"]
REFERENCE = RULE["reference_ensemble"]["name"]
ROWS = {"CNN J": [("cnn1d", "J")], "ST-GCN J": [("stgcn", "J")],
        "CNN JBM": [("cnn1d", "JBM")], "ST-GCN JM": [("stgcn", "JM")],
        REFERENCE: [(m["model"], m["variant"]) for m in RULE["reference_ensemble"]["members"]],
        PRIMARY: [(m["model"], m["variant"]) for m in RULE["primary_ensemble"]["members"]]}


def accuracy(labels, probs):
    return float(np.mean(probs.argmax(1) == labels))


def load_run(model, variant, fold, seed, fold_players):
    d = run_dir(model, variant, fold, seed)
    assert is_done(d), f"run not finished: {d}"
    c = json.loads((d / "config.json").read_text())
    assert c["git_dirty"] is False, d
    assert c["git_commit"] == (B4_COMMIT if variant == "J" else STREAMS_COMMIT), (d, c["git_commit"])
    assert c["data"].get("streams", ["joint"]) == list(VARIANTS.get(variant, ("joint",))), d
    assert c["class_names"] == list(CLASS_NAMES), f"12-class order differs: {d}"
    assert_no_test_players(c["data"]["participants"]["train"] + c["data"]["participants"]["val"], str(d))
    o = load_outputs(d)
    assert o["probs"].shape == (len(o["paths"]), NUM_CLASSES), d
    assert len(set(o["paths"])) == len(o["paths"]), f"duplicate video paths: {d}"
    assert set(o["pids"]) == set(fold_players), f"val players != fold {fold}: {d}"
    assert_no_test_players(o["pids"], str(d))
    h = json.loads((d / "history.json").read_text())
    assert abs(macro_f1(o["labels"], o["probs"]) - h["best"]["val_macro_f1"]) < 1e-12, d
    return o


def main():
    assert RULE["no_other_combinations_or_weights"] is True
    for e in ("primary_ensemble", "reference_ensemble"):
        assert [m["weight"] for m in RULE[e]["members"]] == [0.5, 0.5], e
    _, folds = fold_files()
    members = sorted({mv for parts in ROWS.values() for mv in parts})
    outs = {(m, v, f, s): load_run(m, v, f, s, folds[f])
            for (m, v) in members for f in range(N_FOLDS) for s in SEEDS}

    # Same clip set (by video path) for every run of a fold, both models; labels agree per path.
    for f in range(N_FOLDS):
        ref = outs["cnn1d", "J", f, SEEDS[0]]
        for (m, v) in members:
            for s in SEEDS:
                o = outs[m, v, f, s]
                if set(o["paths"]) != set(ref["paths"]):
                    sys.exit(f"STOP: fold {f}: clip set of {m} {v} seed {s} differs from cnn1d J seed {SEEDS[0]}")
                align(ref, o)  # asserts same paths and same label per path

    stats, per_fold_rows, class_rows = {}, [], []
    for name, parts in ROWS.items():
        f1_folds, acc_folds, ens_f1, ens_acc, class_f1s = [], [], [], [], []
        for f in range(N_FOLDS):
            ref = outs["cnn1d", "J", f, SEEDS[0]]
            labels = ref["labels"]
            seed_probs, f1s, accs = [], [], []
            for s in SEEDS:  # seeds paired across models
                probs = np.mean([align(ref, outs[m, v, f, s]) for (m, v) in parts], axis=0)
                seed_probs.append(probs)
                f1s.append(macro_f1(labels, probs))
                accs.append(accuracy(labels, probs))
                class_f1s.append(per_class_f1(labels, probs))
            ens = np.mean(seed_probs, axis=0)  # all 3 seeds x all members
            f1_folds.append(float(np.mean(f1s)))
            acc_folds.append(float(np.mean(accs)))
            ens_f1.append(macro_f1(labels, ens))
            ens_acc.append(accuracy(labels, ens))
            per_fold_rows.append({"row": name, "fold": f, "n_clips": len(labels),
                                  **{f"f1_seed{s}": x for s, x in zip(SEEDS, f1s)},
                                  **{f"acc_seed{s}": x for s, x in zip(SEEDS, accs)},
                                  "fold_mean_f1": f1_folds[-1], "fold_mean_accuracy": acc_folds[-1],
                                  "ensemble_f1": ens_f1[-1], "ensemble_accuracy": ens_acc[-1]})
        stats[name] = {"cv_mean_f1": float(np.mean(f1_folds)), "cv_std_f1": float(np.std(f1_folds, ddof=1)),
                       "cv_mean_accuracy": float(np.mean(acc_folds)),
                       "cv_std_accuracy": float(np.std(acc_folds, ddof=1)),
                       "ensemble_cv_mean_f1": float(np.mean(ens_f1)),
                       "ensemble_cv_mean_accuracy": float(np.mean(ens_acc)),
                       "fold_f1": f1_folds, "fold_ens_f1": ens_f1,
                       "class_f1": np.mean(class_f1s, axis=0)}

    base, prim = stats["CNN JBM"], stats[PRIMARY]
    threshold = base["cv_mean_f1"] + base["cv_std_f1"]
    adopted = prim["cv_mean_f1"] > threshold
    dec = {"rule": RULE["adoption_rule"], "cnn_jbm_cv_f1": base["cv_mean_f1"], "cnn_jbm_fold_std": base["cv_std_f1"],
           "threshold": threshold, "primary_cv_f1": prim["cv_mean_f1"],
           "margin_vs_threshold": prim["cv_mean_f1"] - threshold,
           "adopted": PRIMARY if adopted else "CNN JBM",
           "result": f"adopt {PRIMARY}" if adopted else "CNN JBM stays"}

    focus = [*SERVES, *SLICE_VOLLEY]
    L = ["CNN + ST-GCN ENSEMBLE (5-fold CV by player, 47 players, seeds paired 42/43/44; "
         "saved validation outputs only, no training, test set never used)",
         f"rule: results/ensemble/decision_rule.json; primary = {PRIMARY} (50/50), "
         f"reference = {REFERENCE} (50/50, report only)", "",
         f"{'row':22s} {'CV macro-F1':16s} {'CV accuracy':16s} {'ens F1':>7s} {'ens acc':>7s}  fold F1"]
    for name, st in stats.items():
        L.append(f"{name:22s} {st['cv_mean_f1']:.4f} ± {st['cv_std_f1']:.4f}  "
                 f"{st['cv_mean_accuracy']:.4f} ± {st['cv_std_accuracy']:.4f}  "
                 f"{st['ensemble_cv_mean_f1']:7.4f} {st['ensemble_cv_mean_accuracy']:7.4f}  "
                 f"{[round(x, 4) for x in st['fold_f1']]}")
    L += ["", f"decision: threshold = CNN JBM {base['cv_mean_f1']:.4f} + fold std {base['cv_std_f1']:.4f} "
              f"= {threshold:.4f}; primary {prim['cv_mean_f1']:.4f} (margin {dec['margin_vs_threshold']:+.4f}) "
              f"-> {dec['result']}"]
    for kind, key in (("3-seed average", "fold_f1"), ("3-seed ensemble", "fold_ens_f1")):
        a, b = base[key], prim[key]
        L += ["", f"per-fold macro-F1, {kind}",
              f"{'fold':>4s} {'CNN JBM':>9s} {'primary':>9s} {'diff':>9s}"]
        L += [f"{f:4d} {a[f]:9.4f} {b[f]:9.4f} {b[f] - a[f]:+9.4f}" for f in range(N_FOLDS)]
        L.append(f"{'mean':>4s} {np.mean(a):9.4f} {np.mean(b):9.4f} {np.mean(b) - np.mean(a):+9.4f}")
        L.append(f"folds the ensemble wins: {sum(y > x for x, y in zip(a, b))}/{N_FOLDS} "
                 f"(ties {sum(y == x for x, y in zip(a, b))})")
    L += ["", "mean per-class F1 (mean over the 15 fold-seed pairs); change of the primary ensemble vs CNN JBM",
          f"{'':22s} " + " ".join(f"{c:>16s}" for c in focus)]
    for name in ("CNN JBM", PRIMARY):
        L.append(f"{name:22s} " + " ".join(f"{stats[name]['class_f1'][CLASS_NAMES.index(c)]:16.4f}" for c in focus))
    L.append(f"{'change':22s} " + " ".join(
        f"{prim['class_f1'][CLASS_NAMES.index(c)] - base['class_f1'][CLASS_NAMES.index(c)]:+16.4f}" for c in focus))
    for name, st in stats.items():
        for ci, cname in enumerate(CLASS_NAMES):
            class_rows.append({"row": name, "class": cname, "mean_f1": float(st["class_f1"][ci]),
                               "delta_vs_cnn_jbm": float(st["class_f1"][ci] - base["class_f1"][ci])})

    pd.DataFrame(per_fold_rows).to_csv(OUT / "cv_per_fold.csv", index=False)
    pd.DataFrame([{"row": n, **{k: x for k, x in st.items() if k not in ("class_f1", "fold_f1", "fold_ens_f1")},
                   "fold_f1": json.dumps([round(x, 6) for x in st["fold_f1"]]),
                   "fold_ensemble_f1": json.dumps([round(x, 6) for x in st["fold_ens_f1"]])}
                  for n, st in stats.items()]).to_csv(OUT / "cv_summary.csv", index=False)
    pd.DataFrame(class_rows).to_csv(OUT / "per_class_f1.csv", index=False)
    (OUT / "decision.json").write_text(json.dumps(dec, indent=2) + "\n")
    text = "\n".join(L)
    (OUT / "report.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()

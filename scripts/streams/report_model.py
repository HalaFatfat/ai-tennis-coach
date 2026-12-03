"""Per-model report for the streams experiment (git-ignored helper; tracked code stays at dac4ca6).

    python runs/streams/report_model.py stgcn      # or cnn1d

Same as report_cnn.py for any model, plus a per-fold section (J, the rule's pick, late_JBM).
Reuses models.streams_cv (unchanged) and adds CV accuracy. Reads only the B4 stage 3 J runs
(runs/b4/stage3) and the stream runs (runs/streams/runs). Validation outputs only: no test
data is loaded. Writes results/streams/<model>_{cv_per_fold,cv_summary,per_class_f1}.csv,
<model>_decision.json and <model>_report.txt.
"""

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from models.dataset import CLASS_NAMES  # noqa: E402
from models.streams_cv import (DECISION_RULE, LATE, N_FOLDS, REPORT_ONLY, RESULTS, SEEDS,  # noqa: E402
                               SERVES, SLICE_VOLLEY, VARIANTS, align, apply_rule,
                               assert_no_test_players, final_configs, fold_files, is_done,
                               load_outputs, macro_f1, per_class_f1, run_dir, run_name, wall_of)

MODEL = sys.argv[1] if len(sys.argv) > 1 else "cnn1d"
assert MODEL in ("cnn1d", "stgcn"), MODEL
TITLE = {"cnn1d": "CNN", "stgcn": "ST-GCN"}[MODEL]
EXPECTED_COMMIT = "dac4ca6f988a1604eea55e1ff3f9b3077741a6bd"
B4_COMMIT = "a3dcbed9f6d13035ace7d9cb814f20620cd1c962"


def accuracy(labels, probs):
    return float(np.mean(probs.argmax(1) == labels))


def main():
    _, folds = fold_files()
    cfg = final_configs()[MODEL]
    components = ["J", *VARIANTS]
    all_variants = ["J", *VARIANTS, *LATE]
    missing = [run_name(MODEL, v, f, s) for v in components for f in range(N_FOLDS) for s in SEEDS
               if not is_done(run_dir(MODEL, v, f, s))]
    assert not missing, f"{len(missing)} CNN runs not finished, e.g. {missing[:3]}"

    outs, meta, commits = {}, {}, set()
    for v in components:
        for f in range(N_FOLDS):
            for s in SEEDS:
                d = run_dir(MODEL, v, f, s)
                o = load_outputs(d)
                assert set(o["pids"]) == set(folds[f]), (d, "val players != fold")
                assert_no_test_players(o["pids"], str(d))
                h = json.loads((d / "history.json").read_text())
                c = json.loads((d / "config.json").read_text())
                assert c["git_dirty"] is False, d
                assert c["git_commit"] == (B4_COMMIT if v == "J" else EXPECTED_COMMIT), (d, c["git_commit"])
                assert c["data"].get("streams", ["joint"]) == list(VARIANTS.get(v, ("joint",))), d
                assert_no_test_players(c["data"]["participants"]["train"] + c["data"]["participants"]["val"], str(d))
                assert abs(macro_f1(o["labels"], o["probs"]) - h["best"]["val_macro_f1"]) < 1e-12, d
                assert abs(accuracy(o["labels"], o["probs"]) - h["best"]["val_accuracy"]) < 1e-12, d
                assert wall_of(d) is not None, d
                commits.add((v == "J", c["git_commit"][:7], c["git_dirty"]))
                outs[v, f, s] = o
                meta[v, f, s] = {"params": c["num_parameters"], "wall": wall_of(d),
                                 "best_epoch": h["best"]["epoch"], "epochs_run": len(h["history"])}

    stats, per_fold_rows, class_rows = {}, [], []
    for v in all_variants:
        parts = LATE.get(v, (v,))
        f1_folds, acc_folds, ens_f1, ens_acc, class_f1s = [], [], [], [], []
        for f in range(N_FOLDS):
            ref = outs["J", f, SEEDS[0]]
            seed_probs, f1s, accs = [], [], []
            for s in SEEDS:
                probs = np.mean([align(ref, outs[p, f, s]) for p in parts], axis=0)
                seed_probs.append(probs)
                f1s.append(macro_f1(ref["labels"], probs))
                accs.append(accuracy(ref["labels"], probs))
                class_f1s.append(per_class_f1(ref["labels"], probs))
            ens = np.mean(seed_probs, axis=0)
            f1_folds.append(float(np.mean(f1s)))
            acc_folds.append(float(np.mean(accs)))
            ens_f1.append(macro_f1(ref["labels"], ens))
            ens_acc.append(accuracy(ref["labels"], ens))
            per_fold_rows.append({"model": MODEL, "variant": v, "fold": f,
                                  **{f"f1_seed{s}": x for s, x in zip(SEEDS, f1s)},
                                  **{f"acc_seed{s}": x for s, x in zip(SEEDS, accs)},
                                  "fold_mean_f1": f1_folds[-1], "fold_mean_accuracy": acc_folds[-1],
                                  "ensemble_f1": ens_f1[-1], "ensemble_accuracy": ens_acc[-1]})
        ms = [meta[p, f, s] for p in parts for f in range(N_FOLDS) for s in SEEDS]
        walls = [x["wall"] for x in ms]
        stats[v] = {"cv_mean_f1": float(np.mean(f1_folds)), "cv_std_f1": float(np.std(f1_folds, ddof=1)),
                    "cv_mean_accuracy": float(np.mean(acc_folds)),
                    "cv_std_accuracy": float(np.std(acc_folds, ddof=1)),
                    "ensemble_cv_mean_f1": float(np.mean(ens_f1)),
                    "ensemble_cv_std_f1": float(np.std(ens_f1, ddof=1)),
                    "ensemble_cv_mean_accuracy": float(np.mean(ens_acc)),
                    "num_parameters": sum(meta[p, 0, SEEDS[0]]["params"] for p in parts),
                    "train_minutes_total": float(np.sum(walls)) / 60,
                    "train_seconds_per_model": float(np.mean(walls)),
                    "best_epoch_mean": float(np.mean([x["best_epoch"] for x in ms])),
                    "fold_scores": [round(x, 4) for x in f1_folds],
                    "class_f1": np.mean(class_f1s, axis=0)}

    dec = apply_rule(stats)
    focus = [*SERVES, *SLICE_VOLLEY]
    lines = [f"STREAMS EXPERIMENT – {TITLE} #{cfg['config_id']} (5-fold CV by player, 47 players, seeds 42/43/44; "
             "validation folds only, test set never used)",
             "* = picked under results/streams/decision_rule.json, ~ = within noise; B and M are report-only",
             f"runs checked: (is_J, commit, dirty) = {sorted(commits)}",
             "",
             f"{'variant':9s} {'CV macro-F1':16s} {'CV accuracy':16s} {'ens F1':>7s} {'ens acc':>7s} "
             f"{'params':>8s} {'train min':>9s} {'s/model':>7s} {'best ep':>7s}  fold F1"]
    for v in all_variants:
        st = stats[v]
        tag = "*" if v == dec["picked"] else ("~" if v in dec["within_noise"] else " ")
        if v in REPORT_ONLY:
            tag += " (report only)"
        lines.append(f"{v:9s} {st['cv_mean_f1']:.4f} ± {st['cv_std_f1']:.4f}  "
                     f"{st['cv_mean_accuracy']:.4f} ± {st['cv_std_accuracy']:.4f}  "
                     f"{st['ensemble_cv_mean_f1']:7.4f} {st['ensemble_cv_mean_accuracy']:7.4f} "
                     f"{st['num_parameters']:8,d} {st['train_minutes_total']:9.1f} "
                     f"{st['train_seconds_per_model']:7.1f} {st['best_epoch_mean']:7.1f}  {st['fold_scores']} {tag}")
    b = stats[dec["best"]]
    lines += ["",
              f"decision: best = {dec['best']} ({b['cv_mean_f1']:.4f} ± {b['cv_std_f1']:.4f}); "
              f"noise threshold {dec['threshold']:.4f}; within noise {dec['within_noise']}",
              f"          picked {dec['picked']} -> {dec['result']}",
              "",
              "mean per-class F1 change vs J (mean over the 15 fold-seed models; J's own F1 in the first row)",
              f"{'variant':9s} " + " ".join(f"{c:>16s}" for c in focus)]
    lines.append(f"{'J (F1)':9s} " + " ".join(f"{stats['J']['class_f1'][CLASS_NAMES.index(c)]:16.4f}" for c in focus))
    for v in all_variants[1:]:
        lines.append(f"{v:9s} " + " ".join(
            f"{stats[v]['class_f1'][CLASS_NAMES.index(c)] - stats['J']['class_f1'][CLASS_NAMES.index(c)]:+16.4f}"
            for c in focus))
    # Per-fold comparison: J vs the rule's pick vs late_JBM
    pf = pd.DataFrame(per_fold_rows)
    show = list(dict.fromkeys(["J", dec["picked"], "late_JBM"]))
    for col, label in (("fold_mean_f1", "3-seed average"), ("ensemble_f1", "3-seed ensemble")):
        t = pf[pf.variant.isin(show)].pivot(index="fold", columns="variant", values=col)[show]
        others = [v for v in show if v != "J"]
        lines += ["", f"per-fold macro-F1, {label} (pick = {dec['picked']})",
                  "fold " + " ".join(f"{v:>9s}" for v in show) + " " + " ".join(f"{v + '-J':>13s}" for v in others)]
        for f, r in t.iterrows():
            lines.append(f"{f:4d} " + " ".join(f"{r[v]:9.4f}" for v in show) + " "
                         + " ".join(f"{r[v] - r['J']:+13.4f}" for v in others))
        lines.append("mean " + " ".join(f"{t[v].mean():9.4f}" for v in show) + " "
                     + " ".join(f"{(t[v] - t['J']).mean():+13.4f}" for v in others))
        lines.append("folds beating J: " + "; ".join(
            f"{v} {int((t[v] > t['J']).sum())}/5 (ties {int((t[v] == t['J']).sum())})" for v in others))
    for v in all_variants:
        for ci, cname in enumerate(CLASS_NAMES):
            class_rows.append({"model": MODEL, "variant": v, "class": cname,
                               "mean_f1": float(stats[v]["class_f1"][ci]),
                               "delta_vs_J": float(stats[v]["class_f1"][ci] - stats["J"]["class_f1"][ci])})

    RESULTS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(per_fold_rows).to_csv(RESULTS / f"{MODEL}_cv_per_fold.csv", index=False)
    pd.DataFrame([{"model": MODEL, "variant": v, **{k: x for k, x in st.items() if k != "class_f1"},
                   "fold_scores": json.dumps(st["fold_scores"]),
                   "candidate": v in DECISION_RULE["candidates"],
                   "within_noise": v in dec["within_noise"], "picked": v == dec["picked"]}
                  for v, st in stats.items()]).to_csv(RESULTS / f"{MODEL}_cv_summary.csv", index=False)
    pd.DataFrame(class_rows).to_csv(RESULTS / f"{MODEL}_per_class_f1.csv", index=False)
    (RESULTS / f"{MODEL}_decision.json").write_text(json.dumps(dec, indent=2) + "\n")
    text = "\n".join(lines)
    (RESULTS / f"{MODEL}_report.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()

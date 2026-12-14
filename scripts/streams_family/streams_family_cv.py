"""Family-level (6 stroke families) CV scores for the Part B streams experiment.

    conda run -n tennis python -B scripts/streams_family/streams_family_cv.py

Read-only analysis of saved held-out-fold outputs (val_outputs.npz): no training, no THETIS
test set, nothing in runs/ or in other results/ folders is written. Runs read:
    J variant:          runs/b4/stage3/<model>_c<id>_f<k>_s<seed>/
    JB, JM, JBM, B, M:  runs/streams/runs/<model>_c<id>_<variant>_f<k>_s<seed>/
Late fusion (late_JB = J+B, late_JBM = J+B+M) and the ensemble ens_CNN-JBM_STGCN-JM
(results/ensemble/decision_rule.json) = equal-weight mean of the members' softmax
probabilities per fold and seed (seeds paired 42-42, 43-43, 44-44), clips matched by video path.

Families: models/families.py (6 families; volleys separate). Family probability = sum of its
classes' probabilities; predicted family = argmax (models.families.predict_family rule).

Scores per row:
  a) seed-averaged: per fold and seed family macro-F1 (6 fixed labels, zero_division=0) and
     accuracy; mean of the 3 seeds per fold; mean and sample std (ddof=1) over the 5 folds.
  b) 3-seed ensemble: per fold mean of the 3 seeds' probabilities, then family macro-F1 and
     accuracy; mean and std over folds.

Sanity checks (all must pass before anything is written):
  - 12-class seed-averaged macro-F1 matches results/streams/{cnn1d,stgcn}_cv_summary.csv
    (cv_mean_f1) and results/ensemble/cv_summary.csv (0.7153) to 4 decimals.
  - Family numbers for CNN J, ST-GCN J and the ensemble match results/b6/cv_family.csv to 4 decimals.
  - 1631 clips in total over the 5 folds; same clip set (by video path) for every run of a fold.
Writes results/streams_family/{family_cv_summary.csv, family_cv_per_fold.csv, report.txt}.
"""

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

from models.dataset import CLASS_NAMES  # noqa: E402
from models.families import CLASS_TO_FAMILY_MATRIX, FAMILIES, FAMILY_OF_CLASS, family_probs  # noqa: E402

OUT = REPO / "results" / "streams_family"
B4_STAGE3 = REPO / "runs" / "b4" / "stage3"
STREAMS_RUNS = REPO / "runs" / "streams" / "runs"
SEEDS = (42, 43, 44)
N_FOLDS = 5
N_CLIPS_TOTAL = 1631
CONFIG_IDS = {"cnn1d": 51, "stgcn": 42}
TITLE = {"cnn1d": "CNN", "stgcn": "ST-GCN"}
TRAINED = ("J", "JB", "JM", "JBM", "B", "M")
LATE = {"late_JB": ("J", "B"), "late_JBM": ("J", "B", "M")}
VARIANTS = ("J", "JB", "JM", "JBM", "B", "M", "late_JB", "late_JBM")
REPORT_ONLY = ("B", "M")
SELECTED = {("cnn1d", "JBM"), ("stgcn", "JM")}
ENS_RULE = json.loads((REPO / "results" / "ensemble" / "decision_rule.json").read_text())["primary_ensemble"]
ENS_NAME = ENS_RULE["name"]
ENS_MEMBERS = tuple((m["model"], m["variant"]) for m in ENS_RULE["members"])
assert [m["weight"] for m in ENS_RULE["members"]] == [0.5, 0.5]
TOL = 5e-5  # "to 4 decimals"

CLASS_FAM_IDX = np.array([FAMILIES.index(FAMILY_OF_CLASS[c]) for c in CLASS_NAMES])


def stop(msg):
    sys.exit(f"STOP: {msg}")


def run_dir(model, variant, fold, seed):
    cid = CONFIG_IDS[model]
    if variant == "J":
        return B4_STAGE3 / f"{model}_c{cid:02d}_f{fold}_s{seed}"
    return STREAMS_RUNS / f"{model}_c{cid:02d}_{variant}_f{fold}_s{seed}"


def load_run(model, variant, fold, seed, fold_players, test_players):
    d = run_dir(model, variant, fold, seed)
    npz = d / "val_outputs.npz"
    if not npz.exists():
        stop(f"missing {npz.relative_to(REPO)}")
    o = np.load(npz)
    out = {"probs": o["probs"].astype(np.float64), "labels": o["labels"],
           "paths": [str(p) for p in o["video_paths"]], "pids": [str(p) for p in o["participant_ids"]]}
    if out["probs"].shape != (len(out["paths"]), len(CLASS_NAMES)):
        stop(f"{d}: probs shape {out['probs'].shape}")
    if len(set(out["paths"])) != len(out["paths"]):
        stop(f"{d}: duplicate video paths")
    if set(out["pids"]) != set(fold_players) or set(out["pids"]) & test_players:
        stop(f"{d}: validation players differ from fold {fold} or include test players")
    cfg = json.loads((d / "config.json").read_text())
    if cfg["class_names"] != list(CLASS_NAMES):
        stop(f"{d}: 12-class order differs")
    hist = json.loads((d / "history.json").read_text())
    if abs(macro_f1_12(out["labels"], out["probs"]) - hist["best"]["val_macro_f1"]) > 1e-12:
        stop(f"{d}: recomputed val macro-F1 differs from history.json")
    return out


def align(ref, other):
    """other's probabilities reordered to ref's video-path order (never by row order)."""
    pos = {p: i for i, p in enumerate(other["paths"])}
    if set(pos) != set(ref["paths"]) or len(pos) != len(other["paths"]):
        stop("video paths differ between runs of the same fold")
    idx = np.array([pos[p] for p in ref["paths"]])
    if not np.array_equal(other["labels"][idx], ref["labels"]):
        stop("labels differ for the same video")
    return other["probs"][idx]


def macro_f1_12(y, probs):
    return float(f1_score(y, probs.argmax(1), labels=list(range(len(CLASS_NAMES))), average="macro",
                          zero_division=0))


def family_scores(y12, probs):
    yf = CLASS_FAM_IDX[y12]
    pf = np.argmax(family_probs(probs), axis=1)  # same rule as models.families.predict_family
    f1 = float(f1_score(yf, pf, labels=list(range(len(FAMILIES))), average="macro", zero_division=0))
    return f1, float(np.mean(yf == pf))


def main():
    # mapping sanity: the matrix in models/families.py agrees with CLASS_FAM_IDX
    assert np.array_equal(CLASS_TO_FAMILY_MATRIX.argmax(1), CLASS_FAM_IDX)
    assert len(FAMILIES) == 6

    folds = json.loads((REPO / "results" / "b4" / "folds.json").read_text())["folds"]
    assert len(folds) == N_FOLDS
    test_players = set(json.loads((REPO / "data" / "splits.json").read_text())["test"])

    # Load everything first; stop with the full list if anything is missing.
    needed = [(m, v, f, s) for m in CONFIG_IDS for v in TRAINED for f in range(N_FOLDS) for s in SEEDS]
    missing = [str(run_dir(*k).relative_to(REPO) / "val_outputs.npz") for k in needed
               if not (run_dir(*k) / "val_outputs.npz").exists()]
    if missing:
        stop(f"{len(missing)} val_outputs.npz missing:\n  " + "\n  ".join(missing))
    outs = {k: load_run(*k, folds[k[2]], test_players) for k in needed}

    # Rows: (label, model, variant, members)
    rows = [(f"{TITLE[m]} {v}", m, v, [(m, p) for p in LATE.get(v, (v,))]) for m in CONFIG_IDS for v in VARIANTS]
    rows.append((ENS_NAME, "ensemble", ENS_NAME, list(ENS_MEMBERS)))

    # Clip-set check: every run of a fold has the same video-path set as cnn1d J seed 42.
    clip_total = 0
    for f in range(N_FOLDS):
        ref = outs["cnn1d", "J", f, SEEDS[0]]
        clip_total += len(ref["paths"])
        for k, o in outs.items():
            if k[2] == f:
                align(ref, o)
    if clip_total != N_CLIPS_TOTAL:
        stop(f"total clips over folds = {clip_total}, expected {N_CLIPS_TOTAL}")

    summary, per_fold = [], []
    for label, model, variant, members in rows:
        acc12, fam = [], {k: [] for k in ("seed_f1", "seed_acc", "ens_f1", "ens_acc", "seed12", "ens12")}
        n_total = 0
        for f in range(N_FOLDS):
            ref = outs["cnn1d", "J", f, SEEDS[0]]
            y = ref["labels"]
            n_total += len(y)
            seed_probs, s12, sf1, sacc = [], [], [], []
            for s in SEEDS:  # seeds paired across members
                probs = np.mean([align(ref, outs[m, v, f, s]) for (m, v) in members], axis=0)
                seed_probs.append(probs)
                s12.append(macro_f1_12(y, probs))
                a, b = family_scores(y, probs)
                sf1.append(a)
                sacc.append(b)
            ens = np.mean(seed_probs, axis=0)
            ef1, eacc = family_scores(y, ens)
            fam["seed12"].append(float(np.mean(s12)))
            fam["ens12"].append(macro_f1_12(y, ens))
            fam["seed_f1"].append(float(np.mean(sf1)))
            fam["seed_acc"].append(float(np.mean(sacc)))
            fam["ens_f1"].append(ef1)
            fam["ens_acc"].append(eacc)
            per_fold.append({"row": label, "model": model, "variant": variant, "fold": f, "n_clips": len(y),
                             **{f"family_macro_f1_seed{s}": x for s, x in zip(SEEDS, sf1)},
                             **{f"family_accuracy_seed{s}": x for s, x in zip(SEEDS, sacc)},
                             "macro_f1_12class_seed_avg": fam["seed12"][-1],
                             "family_macro_f1_seed_avg": fam["seed_f1"][-1],
                             "family_accuracy_seed_avg": fam["seed_acc"][-1],
                             "family_macro_f1_3seed_ensemble": ef1,
                             "family_accuracy_3seed_ensemble": eacc})
        mean = lambda k: float(np.mean(fam[k]))  # noqa: E731
        std = lambda k: float(np.std(fam[k], ddof=1))  # noqa: E731
        summary.append({
            "row": label, "model": model, "variant": variant,
            "members": "+".join(f"{m}:{v}" for m, v in members),
            "selected": (model, variant) in SELECTED or model == "ensemble",
            "report_only": variant in REPORT_ONLY,
            "n_clips_total": n_total,
            "macro_f1_12class_seed_avg_mean": mean("seed12"),
            "macro_f1_12class_3seed_ensemble_mean": mean("ens12"),
            "family_macro_f1_seed_avg_mean": mean("seed_f1"), "family_macro_f1_seed_avg_std": std("seed_f1"),
            "family_accuracy_seed_avg_mean": mean("seed_acc"), "family_accuracy_seed_avg_std": std("seed_acc"),
            "family_macro_f1_3seed_ensemble_mean": mean("ens_f1"),
            "family_macro_f1_3seed_ensemble_std": std("ens_f1"),
            "family_accuracy_3seed_ensemble_mean": mean("ens_acc"),
            "family_accuracy_3seed_ensemble_std": std("ens_acc"),
            "family_macro_f1_seed_avg_folds": json.dumps([round(x, 6) for x in fam["seed_f1"]]),
            "family_macro_f1_3seed_ensemble_folds": json.dumps([round(x, 6) for x in fam["ens_f1"]])})
    df = pd.DataFrame(summary).set_index("row", drop=False)

    # ---- Sanity checks (stop before writing anything if one fails) ----
    checks, fails = [], []

    def check(name, got, exp):
        ok = abs(got - exp) <= TOL
        checks.append(f"{'OK  ' if ok else 'FAIL'} {name}: got {got:.6f}, expected {exp:.6f}")
        if not ok:
            fails.append(checks[-1])

    for m in CONFIG_IDS:
        ref = pd.read_csv(REPO / "results" / "streams" / f"{m}_cv_summary.csv").set_index("variant")
        for v in VARIANTS:
            check(f"12-class {TITLE[m]} {v} vs results/streams/{m}_cv_summary.csv",
                  df.loc[f"{TITLE[m]} {v}", "macro_f1_12class_seed_avg_mean"], ref.loc[v, "cv_mean_f1"])
    ens_ref = pd.read_csv(REPO / "results" / "ensemble" / "cv_summary.csv").set_index("row")
    check(f"12-class {ENS_NAME} vs results/ensemble/cv_summary.csv",
          df.loc[ENS_NAME, "macro_f1_12class_seed_avg_mean"], ens_ref.loc[ENS_NAME, "cv_mean_f1"])
    b6 = pd.read_csv(REPO / "results" / "b6" / "cv_family.csv").set_index("row")
    b6_rows = {"CNN J": "cnn (CNN J, c51)", "ST-GCN J": "stgcn (ST-GCN J, c42)",
               ENS_NAME: "streams (CNN JBM + ST-GCN JM, 50/50)"}
    for ours, theirs in b6_rows.items():
        for col in ("family_macro_f1_seed_avg_mean", "family_accuracy_seed_avg_mean",
                    "family_macro_f1_3seed_ensemble_mean", "family_accuracy_3seed_ensemble_mean"):
            check(f"{ours} {col} vs results/b6/cv_family.csv", df.loc[ours, col], b6.loc[theirs, col])
    for label in df.index:
        if df.loc[label, "n_clips_total"] != N_CLIPS_TOTAL:
            fails.append(f"FAIL {label}: {df.loc[label, 'n_clips_total']} clips")
    checks.append(f"OK   clips: {N_CLIPS_TOTAL} over 5 folds; every run of a fold has the same video-path set "
                  f"and labels ({len(outs)} runs loaded)")
    print("\n".join(checks))
    if fails:
        stop("sanity check(s) failed; nothing written:\n" + "\n".join(fails))

    # ---- Report ----
    fmt = lambda r, k: f"{r[k + '_mean']:.4f} ± {r[k + '_std']:.4f}"  # noqa: E731
    L = ["FAMILY-LEVEL CV SCORES, PART B STREAMS EXPERIMENT (6 families, models/families.py)",
         "5-fold CV by player (results/b4/folds.json, 47 players, 1631 clips), seeds 42/43/44; saved held-out-fold "
         "outputs only, no training, THETIS test set never used.",
         "Family probability = sum of class probabilities; predicted family = argmax. Late fusion and the ensemble: "
         "equal-weight mean of softmax probabilities per fold and seed, matched by video path.",
         "a) seed-avg: per-fold mean of the 3 seeds' scores; b) 3-seed ens: per-fold scores of the mean of the 3 "
         "seeds' probabilities. mean ± sample std (ddof=1) over 5 folds.",
         "* = selected variant (CNN JBM, ST-GCN JM); B and M are report-only single-stream models.", "",
         f"{'row':22s} {'12-cls F1 a':>11s}  {'fam F1 a':17s} {'fam acc a':17s} {'fam F1 b':17s} {'fam acc b':17s}"]
    for _, r in df.iterrows():
        tag = " *" if r["selected"] else (" (report only)" if r["report_only"] else "")
        L.append(f"{r['row']:22s} {r['macro_f1_12class_seed_avg_mean']:11.4f}  "
                 f"{fmt(r, 'family_macro_f1_seed_avg'):17s} {fmt(r, 'family_accuracy_seed_avg'):17s} "
                 f"{fmt(r, 'family_macro_f1_3seed_ensemble'):17s} {fmt(r, 'family_accuracy_3seed_ensemble'):17s}{tag}")
    L += ["", "sanity checks (tolerance 5e-5):", *checks]

    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "family_cv_summary.csv", index=False)
    pd.DataFrame(per_fold).to_csv(OUT / "family_cv_per_fold.csv", index=False)
    (OUT / "report.txt").write_text("\n".join(L) + "\n")
    print("\n" + "\n".join(L[:len(L) - len(checks) - 2]))


if __name__ == "__main__":
    main()

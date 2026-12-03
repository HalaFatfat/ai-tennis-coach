"""B6 - metrics on the 111 generalization clips, paired participant bootstrap, THETIS and CV references.

    conda run -n tennis python -B evaluation/b6_metrics.py

Always runs on halas-task code. Runs no model: reads only
  results/b6/predictions/raw/<model>.csv      (evaluation/b6_predict.py)
  results/b6/comparison_rule.json             (fixed before any B6 model was run)
  results/b5/predictions.npz                  (saved B5 THETIS test predictions)
  runs/b4/stage3/*/val_outputs.npz            (CV fold models, CNN J and ST-GCN J)
  runs/streams/runs/*/val_outputs.npz         (CV fold models, CNN JBM and ST-GCN JM)
Family columns use models.families (rule A: highest summed family probability).
Writes everything under results/b6/ (refuses to overwrite).
"""

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import confusion_matrix, f1_score, recall_score  # noqa: E402

from models.dataset import CLASS_NAMES  # noqa: E402
from models.families import FAMILIES, FAMILY_OF_CLASS, family_probs  # noqa: E402

OUT = REPO / "results" / "b6"
RAW = OUT / "predictions" / "raw"
RULE = json.loads((OUT / "comparison_rule.json").read_text())
PRIMARY_MODELS = ("cnn", "stgcn", "rf", "streams")
SECONDARY_MODELS = ("streams_cnn_half", "streams_stgcn_half")
SUBSETS = ("all", "beginner", "expert")
FAM_IDX = {f: i for i, f in enumerate(FAMILIES)}
CLASS_FAM_IDX = np.array([FAM_IDX[FAMILY_OF_CLASS[c]] for c in CLASS_NAMES])

# CV: fold-model outputs, same naming as hala-trial models/streams_cv.py
B4_STAGE3 = REPO / "runs" / "b4" / "stage3"
STREAMS_RUNS = REPO / "runs" / "streams" / "runs"
B4_COMMIT = "a3dcbed9f6d13035ace7d9cb814f20620cd1c962"
STREAMS_COMMIT = "dac4ca6f988a1604eea55e1ff3f9b3077741a6bd"
CV_SEEDS = (42, 43, 44)
CV_CONFIG = {"cnn1d": 51, "stgcn": 42}
CV_STREAMS = {"J": ["joint"], "JBM": ["joint", "bone", "motion"], "JM": ["joint", "motion"]}
CV_ROWS = {  # row -> members (model, variant), averaged with equal weight per seed
    "cnn (CNN J, c51)": [("cnn1d", "J")],
    "stgcn (ST-GCN J, c42)": [("stgcn", "J")],
    "streams (CNN JBM + ST-GCN JM, 50/50)": [("cnn1d", "JBM"), ("stgcn", "JM")],
}
# hala-trial results/ensemble/cv_summary.csv (12-class): (cv_mean_f1, ensemble_cv_mean_f1)
CV_EXPECTED_12 = {
    "cnn (CNN J, c51)": (0.6936800713612321, 0.7061556651140737),
    "stgcn (ST-GCN J, c42)": (0.6804367769312911, 0.6914116920370076),
    "streams (CNN JBM + ST-GCN JM, 50/50)": (0.7153281398733407, 0.7414911009901947),
}
B5_EXPECTED_12_F1 = {"cnn1d_ensemble5": 0.6690809612180435, "stgcn_ensemble5": 0.6139439185163008,
                     "random_forest": 0.415673435846657}


def stop(msg):
    sys.exit(f"STOP: {msg}")


def prob_col(name):
    return "p_" + name.lower().replace(" ", "_")


P_COLS = [prob_col(c) for c in CLASS_NAMES]


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------

def fam_macro_f1(y, p):
    return float(f1_score(y, p, labels=list(range(len(FAMILIES))), average="macro", zero_division=0))


def fam_metrics(y, p):
    rec = recall_score(y, p, labels=list(range(len(FAMILIES))), average=None, zero_division=0)
    f1 = f1_score(y, p, labels=list(range(len(FAMILIES))), average=None, zero_division=0)
    out = {"n": int(len(y)), "accuracy": float(np.mean(y == p)), "macro_f1": fam_macro_f1(y, p)}
    out.update({f"recall_{f}": float(r) for f, r in zip(FAMILIES, rec)})
    out.update({f"f1_{f}": float(x) for f, x in zip(FAMILIES, f1)})
    out.update({f"n_true_{f}": int(np.sum(y == i)) for i, f in enumerate(FAMILIES)})
    return out


def class12_to_family_pred(probs12):
    """Rule A on 12-class probabilities -> family index."""
    return family_probs(probs12).argmax(1)


# ----------------------------------------------------------------------------
# 1. Prediction CSVs -> family columns
# ----------------------------------------------------------------------------

def check_cnn_sanity():
    """The official CNN run (halas-task code) must equal the hala-trial-code CNN run exactly."""
    official = pd.read_csv(RAW / "cnn.csv")
    sanity_path = OUT / "sanity" / "hala-trial" / "cnn.csv"
    if not sanity_path.is_file():
        stop(f"missing {sanity_path}")
    sanity = pd.read_csv(sanity_path)
    if list(official["clip"]) != list(sanity["clip"]):
        stop("sanity CNN: clip order differs")
    a, b = official[P_COLS].to_numpy(np.float64), sanity[P_COLS].to_numpy(np.float64)
    if not np.array_equal(a, b):
        stop(f"sanity CNN: probabilities differ between branches, max abs diff {np.abs(a - b).max():.3e}")
    return {"cnn_halas_task_equals_hala_trial": True, "n_clips": int(len(a))}


def load_predictions():
    preds, ref = {}, None
    for m in PRIMARY_MODELS + SECONDARY_MODELS:
        path = RAW / f"{m}.csv"
        if not path.is_file():
            stop(f"missing {path}")
        df = pd.read_csv(path)
        if len(df) != 111 or df["clip"].duplicated().any():
            stop(f"{m}: expected 111 unique clips, got {len(df)}")
        info = df[["clip", "participant", "level", "true_family"]]
        if ref is None:
            ref = info
        elif not info.equals(ref):
            stop(f"{m}: clip / participant / level / label columns differ from {PRIMARY_MODELS[0]}")
        if set(df["true_family"]) - set(FAMILIES):
            stop(f"unknown family labels {set(df['true_family']) - set(FAMILIES)}")
        probs = df[P_COLS].to_numpy(dtype=np.float64)
        pf = family_probs(probs)
        for i, f in enumerate(FAMILIES):
            df[f"pf_{f}"] = pf[:, i]
        df["pred_family"] = [FAMILIES[k] for k in pf.argmax(1)]                    # rule A (used)
        df["family_of_pred_class"] = [FAMILY_OF_CLASS[c] for c in df["pred_class"]]  # rule B (info)
        if list(df["pred_class"]) != [CLASS_NAMES[k] for k in probs.argmax(1)]:
            stop(f"{m}: pred_class does not match argmax of the saved probabilities")
        preds[m] = df
    return preds


# ----------------------------------------------------------------------------
# 2. Paired participant bootstrap
# ----------------------------------------------------------------------------

def bootstrap(preds):
    b = RULE["bootstrap"]
    ref = preds["cnn"]
    y = ref["true_family"].map(FAM_IDX).to_numpy()
    pids = ref["participant"].to_numpy()
    participants = np.array(sorted(set(pids)))
    rows_of = {p: np.flatnonzero(pids == p) for p in participants}
    models = PRIMARY_MODELS + SECONDARY_MODELS
    yhat = {m: preds[m]["pred_family"].map(FAM_IDX).to_numpy() for m in models}
    rng = np.random.default_rng(b["seed"])
    rows, n_missing = [], 0
    for _ in range(b["n_resamples"]):
        pick = rng.choice(participants, size=len(participants), replace=True)
        idx = np.concatenate([rows_of[p] for p in pick])
        if len(set(y[idx])) < len(FAMILIES):
            n_missing += 1
        rows.append({m: fam_macro_f1(y[idx], yhat[m][idx]) for m in models})
    res = pd.DataFrame(rows)
    a, c = RULE["primary_comparison"]["model_a"], RULE["primary_comparison"]["model_b"]
    res["diff_streams_minus_cnn"] = res[a] - res[c]
    lo, hi = np.percentile(res["diff_streams_minus_cnn"], [2.5, 97.5])
    observed = fam_macro_f1(y, yhat[a]) - fam_macro_f1(y, yhat[c])
    if lo > 0:
        verdict = "streams is better"
    elif hi < 0:
        verdict = "CNN is better"
    else:
        verdict = "no clear difference"
    if verdict not in RULE["decision"]:
        stop(f"verdict {verdict!r} is not one of the rule's outcomes {list(RULE['decision'])}")
    per_model = {m: {"observed": fam_macro_f1(y, yhat[m]),
                     "ci_low": float(np.percentile(res[m], 2.5)), "ci_high": float(np.percentile(res[m], 97.5))}
                 for m in models}
    summary = {"n_participants": int(len(participants)), "n_resamples": b["n_resamples"], "seed": b["seed"],
               "resamples_missing_a_family": n_missing,
               "difference": "streams minus cnn, family macro-F1",
               "observed_difference": observed, "ci95_low": float(lo), "ci95_high": float(hi),
               "verdict": verdict, "per_model_macro_f1_ci95_descriptive": per_model}
    return summary, res


# ----------------------------------------------------------------------------
# 3. THETIS test (saved B5 predictions, family level)
# ----------------------------------------------------------------------------

def thetis_family():
    z = np.load(REPO / "results" / "b5" / "predictions.npz", allow_pickle=False)
    if list(z["class_names"]) != list(CLASS_NAMES):
        stop("B5 predictions class order differs from CLASS_NAMES")
    labels = z["labels"]
    rows = []
    for name, model in (("cnn1d_ensemble5", "cnn"), ("stgcn_ensemble5", "stgcn"), ("random_forest", "rf")):
        probs = z[f"probs__{name}"].astype(np.float64)
        f1_12 = float(f1_score(labels, z[f"pred__{name}"], labels=list(range(12)), average="macro", zero_division=0))
        if abs(f1_12 - B5_EXPECTED_12_F1[name]) > 1e-12:
            stop(f"B5 {name}: 12-class macro-F1 {f1_12} != saved {B5_EXPECTED_12_F1[name]}")
        y = CLASS_FAM_IDX[labels]
        p = class12_to_family_pred(probs)
        m = fam_metrics(y, p)
        rows.append({"model": model, "source": f"THETIS test, B5 {name} (saved predictions)",
                     "n": m["n"], "family_accuracy": m["accuracy"], "family_macro_f1": m["macro_f1"],
                     "macro_f1_12class": f1_12})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# 4. CV, fold models (saved val outputs)
# ----------------------------------------------------------------------------

def run_dir(model, variant, fold, seed):
    c = CV_CONFIG[model]
    if variant == "J":
        return B4_STAGE3 / f"{model}_c{c}_f{fold}_s{seed}"
    return STREAMS_RUNS / f"{model}_c{c}_{variant}_f{fold}_s{seed}"


def load_cv_run(model, variant, fold, seed, fold_players, test_players):
    d = run_dir(model, variant, fold, seed)
    cfg = json.loads((d / "config.json").read_text())
    if cfg["git_dirty"] is not False or cfg["git_commit"] != (B4_COMMIT if variant == "J" else STREAMS_COMMIT):
        stop(f"{d}: unexpected commit / dirty state")
    if cfg["data"].get("streams", ["joint"]) != CV_STREAMS[variant] or cfg["class_names"] != list(CLASS_NAMES):
        stop(f"{d}: streams or class order differ")
    o = np.load(d / "val_outputs.npz", allow_pickle=False)
    out = {"probs": o["probs"].astype(np.float64), "labels": o["labels"],
           "paths": [str(p) for p in o["video_paths"]], "pids": [str(p) for p in o["participant_ids"]]}
    if set(out["pids"]) != set(fold_players) or set(out["pids"]) & test_players:
        stop(f"{d}: validation players differ from fold {fold} or include test players")
    hist = json.loads((d / "history.json").read_text())
    f1 = float(f1_score(out["labels"], out["probs"].argmax(1), labels=list(range(12)), average="macro",
                        zero_division=0))
    if abs(f1 - hist["best"]["val_macro_f1"]) > 1e-12:
        stop(f"{d}: recomputed val macro-F1 {f1} != history {hist['best']['val_macro_f1']}")
    return out


def align(ref, other):
    pos = {p: i for i, p in enumerate(other["paths"])}
    if len(pos) != len(other["paths"]) or set(pos) != set(ref["paths"]):
        stop("CV: video paths differ between runs of the same fold")
    idx = np.array([pos[p] for p in ref["paths"]])
    if not np.array_equal(other["labels"][idx], ref["labels"]):
        stop("CV: labels differ for the same video")
    return other["probs"][idx]


def cv_family():
    folds = json.loads((REPO / "results" / "b4" / "folds.json").read_text())["folds"]
    test_players = set(json.loads((REPO / "data" / "splits.json").read_text())["test"])
    members = sorted({mv for parts in CV_ROWS.values() for mv in parts})
    outs = {(m, v, f, s): load_cv_run(m, v, f, s, folds[f], test_players)
            for (m, v) in members for f in range(len(folds)) for s in CV_SEEDS}
    rows, fold_rows = [], []
    for name, parts in CV_ROWS.items():
        seed_f1_12, ens_f1_12 = [], []
        fam = {k: [] for k in ("seed_f1", "seed_acc", "ens_f1", "ens_acc")}
        pooled_y, pooled_p = [], []
        for f in range(len(folds)):
            ref = outs["cnn1d", "J", f, CV_SEEDS[0]]
            y12 = ref["labels"]
            yf = CLASS_FAM_IDX[y12]
            seed_probs = []
            s12, sf1, sacc = [], [], []
            for s in CV_SEEDS:   # seeds paired across members, as in hala-trial ensemble_cv.py
                probs = np.mean([align(ref, outs[m, v, f, s]) for (m, v) in parts], axis=0)
                seed_probs.append(probs)
                s12.append(float(f1_score(y12, probs.argmax(1), labels=list(range(12)), average="macro",
                                          zero_division=0)))
                pf = class12_to_family_pred(probs)
                sf1.append(fam_macro_f1(yf, pf))
                sacc.append(float(np.mean(yf == pf)))
            ens = np.mean(seed_probs, axis=0)
            pe = class12_to_family_pred(ens)
            seed_f1_12.append(np.mean(s12))
            ens_f1_12.append(float(f1_score(y12, ens.argmax(1), labels=list(range(12)), average="macro",
                                            zero_division=0)))
            fam["seed_f1"].append(np.mean(sf1))
            fam["seed_acc"].append(np.mean(sacc))
            fam["ens_f1"].append(fam_macro_f1(yf, pe))
            fam["ens_acc"].append(float(np.mean(yf == pe)))
            pooled_y.append(yf)
            pooled_p.append(pe)
            fold_rows.append({"row": name, "fold": f, "n_clips": len(yf),
                              "family_macro_f1_seed_avg": fam["seed_f1"][-1],
                              "family_accuracy_seed_avg": fam["seed_acc"][-1],
                              "family_macro_f1_3seed_ensemble": fam["ens_f1"][-1],
                              "family_accuracy_3seed_ensemble": fam["ens_acc"][-1]})
        exp_seed, exp_ens = CV_EXPECTED_12[name]
        got_seed, got_ens = float(np.mean(seed_f1_12)), float(np.mean(ens_f1_12))
        if abs(got_seed - exp_seed) > 1e-12 or abs(got_ens - exp_ens) > 1e-12:
            stop(f"CV {name}: 12-class reproduction failed: got {got_seed}, {got_ens}; "
                 f"expected {exp_seed}, {exp_ens}")
        py, pp = np.concatenate(pooled_y), np.concatenate(pooled_p)
        rows.append({
            "row": name, "source": "CV, fold models (5 folds by player, 47 players, 3 seeds per fold)",
            "macro_f1_12class_seed_avg": got_seed, "macro_f1_12class_3seed_ensemble": got_ens,
            "family_macro_f1_seed_avg_mean": float(np.mean(fam["seed_f1"])),
            "family_macro_f1_seed_avg_std": float(np.std(fam["seed_f1"], ddof=1)),
            "family_accuracy_seed_avg_mean": float(np.mean(fam["seed_acc"])),
            "family_macro_f1_3seed_ensemble_mean": float(np.mean(fam["ens_f1"])),
            "family_macro_f1_3seed_ensemble_std": float(np.std(fam["ens_f1"], ddof=1)),
            "family_accuracy_3seed_ensemble_mean": float(np.mean(fam["ens_acc"])),
            "family_accuracy_3seed_ensemble_std": float(np.std(fam["ens_acc"], ddof=1)),
            "family_macro_f1_3seed_ensemble_pooled": fam_macro_f1(py, pp),
            "family_accuracy_3seed_ensemble_pooled": float(np.mean(py == pp)),
            "n_clips_pooled": int(len(py))})
    return pd.DataFrame(rows), pd.DataFrame(fold_rows)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def main():
    targets = [OUT / n for n in ("metrics.csv", "bootstrap.json", "bootstrap_resamples.csv", "thetis_family.csv",
                                 "cv_family.csv", "cv_family_per_fold.csv", "summary.csv", "report.txt")]
    targets += [OUT / "predictions" / f"{m}.csv" for m in PRIMARY_MODELS + SECONDARY_MODELS]
    clash = [str(t) for t in targets if t.exists()]
    if clash:
        stop(f"refusing to overwrite {clash}")

    sanity = check_cnn_sanity()
    print(f"sanity: CNN probabilities identical across branches on {sanity['n_clips']} clips")
    preds = load_predictions()
    for m, df in preds.items():
        df.to_csv(OUT / "predictions" / f"{m}.csv", index=False, float_format="%.17g")

    # Per model x subset metrics and confusion matrices
    (OUT / "confusion").mkdir(exist_ok=True)
    metric_rows = []
    for m, df in preds.items():
        kind = "primary" if m in PRIMARY_MODELS else "secondary"
        for sub in SUBSETS:
            d = df if sub == "all" else df[df["level"] == sub]
            y = d["true_family"].map(FAM_IDX).to_numpy()
            p = d["pred_family"].map(FAM_IDX).to_numpy()
            metric_rows.append({"model": m, "kind": kind, "subset": sub, **fam_metrics(y, p)})
            cm = confusion_matrix(y, p, labels=list(range(len(FAMILIES))))
            pd.DataFrame(cm, index=[f"true_{f}" for f in FAMILIES],
                         columns=[f"pred_{f}" for f in FAMILIES]).to_csv(OUT / "confusion" / f"{m}__{sub}.csv")
    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(OUT / "metrics.csv", index=False)

    boot, resamples = bootstrap(preds)
    (OUT / "bootstrap.json").write_text(json.dumps(boot, indent=2) + "\n")
    resamples.to_csv(OUT / "bootstrap_resamples.csv", index_label="resample")

    thetis = thetis_family()
    thetis.to_csv(OUT / "thetis_family.csv", index=False)
    cv, cv_folds = cv_family()
    cv.to_csv(OUT / "cv_family.csv", index=False)
    cv_folds.to_csv(OUT / "cv_family_per_fold.csv", index=False)

    # Summary table: generalization (all / beginner / expert) next to the reference score
    cv_by_model = {r["row"].split(" ")[0]: r for _, r in cv.iterrows()}
    summary = []
    for m in PRIMARY_MODELS + SECONDARY_MODELS:
        row = {"model": m, "kind": "primary" if m in PRIMARY_MODELS else "secondary"}
        for sub in SUBSETS:
            r = metrics[(metrics.model == m) & (metrics.subset == sub)].iloc[0]
            row[f"gen_{sub}_accuracy"] = r["accuracy"]
            row[f"gen_{sub}_macro_f1"] = r["macro_f1"]
        t = thetis[thetis.model == m]
        row["thetis_test_family_accuracy"] = float(t["family_accuracy"].iloc[0]) if len(t) else np.nan
        row["thetis_test_family_macro_f1"] = float(t["family_macro_f1"].iloc[0]) if len(t) else np.nan
        c = cv_by_model.get(m)
        row["cv_fold_models_family_macro_f1"] = c["family_macro_f1_3seed_ensemble_mean"] if c is not None else np.nan
        row["cv_fold_models_family_accuracy"] = c["family_accuracy_3seed_ensemble_mean"] if c is not None else np.nan
        summary.append(row)
    summary = pd.DataFrame(summary)
    summary.to_csv(OUT / "summary.csv", index=False)

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 50)
    lines = ["B6 GENERALIZATION (111 clips, 56 participants; family level, rule A)", "",
             f"rule: results/b6/comparison_rule.json", "",
             "primary comparison: family macro-F1, streams minus cnn, paired participant bootstrap",
             f"  observed {boot['observed_difference']:+.4f}, 95% CI [{boot['ci95_low']:+.4f}, {boot['ci95_high']:+.4f}]"
             f" ({boot['n_resamples']} resamples, seed {boot['seed']}, "
             f"{boot['resamples_missing_a_family']} resamples missing a family)",
             f"  verdict: {boot['verdict']}", "",
             "summary (gen = this set; THETIS = saved B5 test predictions; CV = fold models, 3-seed ensemble "
             "per fold, mean over 5 folds; streams has no THETIS test score)",
             summary.round(4).to_string(index=False), "",
             "per-family recall", metrics[["model", "subset"] + [f"recall_{f}" for f in FAMILIES]]
             .round(3).to_string(index=False), "", "CV, fold models", cv.round(4).T.to_string(), "",
             "THETIS test (saved B5 predictions)", thetis.round(4).to_string(index=False)]
    text = "\n".join(lines)
    (OUT / "report.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()

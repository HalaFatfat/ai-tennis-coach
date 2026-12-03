# B5–B6 – THETIS test and generalization test – Person B
"""
Evaluation of trained stroke classifiers (deep models and the Random Forest).

Deep checkpoints (final.pt / best.pt) are reloaded with default torch.load and
run with their saved preprocessing (use_z, handedness; augmentation is never
applied outside the train role). An ensemble averages the members' softmax
probabilities. The Random Forest checkpoint (dict with "model" and
"feature_columns") is scored from data/features.csv.

All macro metrics (F1, precision, recall) use the fixed set of 12 class labels
(CLASS_NAMES order) with zero_division=0 everywhere, including inside the
player-level bootstrap.

    # development / checks on a non-test split (refuses "test"):
    python -m models.evaluate split --split val --group cnn=runs/b2/a/best.pt,runs/b2/b/best.pt --rf --out DIR

    # B5: the one-time test evaluation (refuses to run twice, needs results/b5/selection.json):
    python -m models.evaluate b5-test
"""

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from models.dataset import (CLASS_NAMES, CLASS_TO_IDX, METADATA_CSV, NUM_CLASSES, REPO_ROOT,
                            RF_CHECKPOINT, SPLITS_JSON, TennisStrokeDataset)
from models.train import load_checkpoint, pick_device

LABELS = list(range(NUM_CLASSES))
FEATURES_CSV = REPO_ROOT / "data" / "features.csv"
RF_NON_FEATURES = ["video", "participant_id", "stroke_type", "skill_level"]

# B5 settings (predeclared in results/b5/selection.json before the test pass)
RUNS_B5 = REPO_ROOT / "runs" / "b5"
RESULTS_B5 = REPO_ROOT / "results" / "b5"
SELECTION_JSON = RESULTS_B5 / "selection.json"
TEST_MARKER = RESULTS_B5 / "TEST_EVALUATED"
FINAL_CONFIGS = REPO_ROOT / "results" / "b4" / "final_configs.json"
B5_SEEDS = (42, 43, 44, 45, 46)
B5_MODELS = ("cnn1d", "stgcn")
BOOTSTRAP_N = 1000
BOOTSTRAP_SEED = 364
OPPOSITE_HANDED_TEST = ("p8", "p19", "p46")
RF_EXPECTED_TEST = {"accuracy": 0.4191, "macro_f1": 0.4157}
RF_CONFUSION_CSV = REPO_ROOT / "results" / "rf_confusion_matrix.csv"


# ----------------------------------------------------------------------------
# Metrics (fixed 12 labels, zero_division=0)
# ----------------------------------------------------------------------------

def confusion(y_true, y_pred):
    """12x12 confusion matrix, rows = true class, columns = predicted (CLASS_NAMES order)."""
    return np.bincount(np.asarray(y_true) * NUM_CLASSES + np.asarray(y_pred),
                       minlength=NUM_CLASSES ** 2).reshape(NUM_CLASSES, NUM_CLASSES)


def _safe_div(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return np.divide(a, b, out=np.zeros_like(a), where=b > 0)


def metrics_from_confusion(cm):
    """Accuracy, macro P/R/F1 over all 12 labels and per-class values, zero_division=0."""
    tp = np.diag(cm).astype(float)
    pred_count, true_count = cm.sum(0), cm.sum(1)
    precision = _safe_div(tp, pred_count)
    recall = _safe_div(tp, true_count)
    f1 = _safe_div(2 * tp, pred_count + true_count)      # = 2tp / (2tp + fp + fn)
    return {"accuracy": float(tp.sum() / cm.sum()),
            "macro_f1": float(f1.mean()), "macro_precision": float(precision.mean()),
            "macro_recall": float(recall.mean()),
            "per_class": {"precision": precision, "recall": recall, "f1": f1, "support": true_count}}


def check_against_sklearn(y_true, y_pred, m):
    """The fast confusion-matrix metrics must equal sklearn's (labels=12 fixed, zero_division=0)."""
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=LABELS, zero_division=0)
    ref = {"accuracy": accuracy_score(y_true, y_pred),
           "macro_f1": f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0),
           "macro_precision": p.mean(), "macro_recall": r.mean()}
    for k, v in ref.items():
        assert abs(m[k] - v) < 1e-12, f"{k}: {m[k]} vs sklearn {v}"
    for k, v in (("precision", p), ("recall", r), ("f1", f), ("support", s)):
        assert np.allclose(m["per_class"][k], v, rtol=0, atol=1e-12), f"per-class {k} differs from sklearn"
    assert (confusion(y_true, y_pred) == confusion_matrix(y_true, y_pred, labels=LABELS)).all()


# ----------------------------------------------------------------------------
# Predictions
# ----------------------------------------------------------------------------

_DATASETS = {}


def split_dataset(split, use_z, handedness):
    """Evaluation Dataset for a split with the given preprocessing (no augmentation)."""
    key = (split, use_z, handedness)
    if key not in _DATASETS:
        _DATASETS[key] = TennisStrokeDataset(split, use_z=use_z, handedness=handedness)
    return _DATASETS[key]


@torch.no_grad()
def predict_checkpoint(path, split, device):
    """Softmax probabilities of one checkpoint on a split, with its saved preprocessing."""
    model, ckpt = load_checkpoint(path, device)
    cfg = ckpt["config"]
    ds = split_dataset(split, cfg["data"]["use_z"], cfg["data"]["handedness"])
    loader = torch.utils.data.DataLoader(ds, batch_size=256, shuffle=False)
    model.eval()
    probs = [torch.softmax(model(x.to(device)), dim=1).cpu() for x, _ in loader]
    probs = torch.cat(probs).numpy().astype(np.float64)
    return probs, ds, cfg


def load_rf(checkpoint=RF_CHECKPOINT):
    """RF checkpoint with checks: feature columns and class order."""
    import joblib
    obj = joblib.load(checkpoint)
    rf, cols = obj["model"], list(obj["feature_columns"])
    header = list(pd.read_csv(FEATURES_CSV, nrows=0).columns)
    expected_cols = [c for c in header if c not in RF_NON_FEATURES]
    assert cols == expected_cols, "RF feature_columns differ from data/features.csv feature columns"
    assert len(cols) == 59, f"expected 59 RF features, got {len(cols)}"
    assert list(getattr(rf, "feature_names_in_", cols)) == cols, "RF fitted feature names differ"
    rf_classes = [str(c) for c in rf.classes_]
    assert rf_classes == list(CLASS_NAMES), f"RF class order {rf_classes} != {list(CLASS_NAMES)}"
    return rf, cols


def predict_rf(rf, cols, split_players, video_order):
    """RF predictions (class indices) and probabilities, reordered to the deep models' clip order."""
    df = pd.read_csv(FEATURES_CSV)
    df = df[df["participant_id"].isin(split_players)]
    assert set(df["video"]) == set(video_order) and len(df) == len(video_order), (
        "RF feature rows and the deep-model clips are not the same videos")
    df = df.set_index("video").loc[list(video_order)]
    pred = np.array([CLASS_TO_IDX[str(c)] for c in rf.predict(df[cols])])
    probs = rf.predict_proba(df[cols]).astype(np.float64)
    labels = np.array([CLASS_TO_IDX[s] for s in df["stroke_type"]])
    return pred, probs, labels


# ----------------------------------------------------------------------------
# Bootstrap and breakdowns
# ----------------------------------------------------------------------------

def player_bootstrap(y, preds, participant_ids, pairs, n=BOOTSTRAP_N, seed=BOOTSTRAP_SEED):
    """Resample players with replacement; 95% percentile intervals for macro-F1 and
    accuracy of each model and for paired differences (same resample for both models)."""
    pids = np.asarray(participant_ids)
    players = sorted(set(pids), key=lambda p: int(p[1:]))
    clip_idx = {p: np.flatnonzero(pids == p) for p in players}
    rng = np.random.default_rng(seed)
    draws = {name: {"macro_f1": np.empty(n), "accuracy": np.empty(n)} for name in preds}
    for b in range(n):
        pick = rng.choice(len(players), size=len(players), replace=True)
        idx = np.concatenate([clip_idx[players[i]] for i in pick])
        for name, p in preds.items():
            m = metrics_from_confusion(confusion(y[idx], p[idx]))
            draws[name]["macro_f1"][b] = m["macro_f1"]
            draws[name]["accuracy"][b] = m["accuracy"]

    def ci(a):
        lo, hi = np.percentile(a, [2.5, 97.5])
        return {"low": float(lo), "high": float(hi), "bootstrap_mean": float(a.mean())}

    per_model = {name: {k: ci(v) for k, v in d.items()} for name, d in draws.items()}
    diffs = {}
    for a, b in pairs:
        diffs[f"{a} - {b}"] = {}
        for k in ("macro_f1", "accuracy"):
            full_a = metrics_from_confusion(confusion(y, preds[a]))[k]
            full_b = metrics_from_confusion(confusion(y, preds[b]))[k]
            d = draws[a][k] - draws[b][k]
            diffs[f"{a} - {b}"][k] = {"observed": full_a - full_b, **ci(d),
                                      "share_of_resamples_above_0": float((d > 0).mean())}
    settings = {"unit": "player", "n_players": len(players), "players": players,
                "n_resamples": n, "seed": seed, "interval": "95% percentile",
                "metrics": "macro-F1 over the fixed 12 labels (zero_division=0) and accuracy"}
    return settings, per_model, diffs


def skill_levels():
    md = pd.read_csv(METADATA_CSV)
    levels = md.groupby("participant_id")["skill_level"].agg(lambda s: sorted(set(s)))
    assert all(len(v) == 1 for v in levels), "a participant has more than one skill level"
    return {p: v[0] for p, v in levels.items()}


def breakdowns(y, preds, participant_ids, opposite_handed):
    """Descriptive only: macro-F1/accuracy per player, opposite-handed vs others, beginners vs experts."""
    pids = np.asarray(participant_ids)
    skill = skill_levels()
    players = sorted(set(pids), key=lambda p: int(p[1:]))
    rows = []
    for p in players:
        idx = pids == p
        row = {"participant_id": p, "skill_level": skill[p], "opposite_handed": p in opposite_handed,
               "n_clips": int(idx.sum())}
        for name, pr in preds.items():
            m = metrics_from_confusion(confusion(y[idx], pr[idx]))
            row[f"{name}_macro_f1"] = m["macro_f1"]
            row[f"{name}_accuracy"] = m["accuracy"]
        rows.append(row)
    per_player = pd.DataFrame(rows)

    groups = [("handedness", "opposite-handed", [p for p in players if p in opposite_handed]),
              ("handedness", "other", [p for p in players if p not in opposite_handed]),
              ("skill", "beginner", [p for p in players if skill[p] == "beginner"]),
              ("skill", "expert", [p for p in players if skill[p] == "expert"])]
    grows = []
    for kind, group, members in groups:
        if not members:
            continue
        idx = np.isin(pids, members)
        row = {"breakdown": kind, "group": group, "players": " ".join(members),
               "n_players": len(members), "n_clips": int(idx.sum())}
        for name, pr in preds.items():
            m = metrics_from_confusion(confusion(y[idx], pr[idx]))
            row[f"{name}_macro_f1"] = m["macro_f1"]
            row[f"{name}_accuracy"] = m["accuracy"]
            row[f"{name}_mean_player_macro_f1"] = float(
                per_player.loc[per_player.participant_id.isin(members), f"{name}_macro_f1"].mean())
        grows.append(row)
    return per_player, pd.DataFrame(grows)


# ----------------------------------------------------------------------------
# Saving
# ----------------------------------------------------------------------------

def save_confusion(cm, name, out_dir, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay
    d = out_dir / "confusion"
    d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(cm, index=list(CLASS_NAMES), columns=list(CLASS_NAMES)).to_csv(d / f"{name}.csv")
    fig, ax = plt.subplots(figsize=(12, 10))
    ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=list(CLASS_NAMES)).plot(
        ax=ax, xticks_rotation=45, colorbar=False, cmap="Blues")
    ax.set_title(title)
    plt.tight_layout()
    fig.savefig(d / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_per_class(m, name, out_dir):
    d = out_dir / "per_class"
    d.mkdir(parents=True, exist_ok=True)
    pc = m["per_class"]
    pd.DataFrame({"class": list(CLASS_NAMES), "precision": pc["precision"], "recall": pc["recall"],
                  "f1": pc["f1"], "support": pc["support"].astype(int)}).to_csv(d / f"{name}.csv", index=False)


# ----------------------------------------------------------------------------
# Core evaluation
# ----------------------------------------------------------------------------

def evaluate_models(split, groups, include_rf, device, rf_loaded=None):
    """groups: {family: [(name, checkpoint_path), ...]}. Returns predictions for every
    single model, each family's ensemble and (optionally) the RF, all in one clip order."""
    probs, cfgs, ref = {}, {}, None
    for family, members in groups.items():
        for name, path in members:
            p, ds, cfg = predict_checkpoint(path, split, device)
            if ref is None:
                ref = ds
            assert ds.video_paths == ref.video_paths and (ds.labels == ref.labels).all(), (
                "models were evaluated on different clip orders")
            probs[name], cfgs[name] = p, cfg
    y = ref.labels.copy()
    out = {"labels": y, "video_paths": list(ref.video_paths),
           "participant_ids": list(ref.participant_ids), "probs": {}, "pred": {}, "kind": {},
           "family": {}, "configs": cfgs}
    for family, members in groups.items():
        for name, _ in members:
            out["probs"][name] = probs[name]
            out["kind"][name], out["family"][name] = "single", family
        if len(members) > 1:
            ens = f"{family}_ensemble{len(members)}"
            out["probs"][ens] = np.mean([probs[n] for n, _ in members], axis=0)
            out["kind"][ens], out["family"][ens] = "ensemble", family
    for name, p in out["probs"].items():
        out["pred"][name] = p.argmax(1)
    if include_rf:
        rf, cols = rf_loaded or load_rf()
        pred, p, labels = predict_rf(rf, cols, sorted(set(out["participant_ids"])), out["video_paths"])
        assert (labels == y).all(), "RF labels differ from the dataset labels"
        out["probs"]["random_forest"], out["pred"]["random_forest"] = p, pred
        out["kind"]["random_forest"], out["family"]["random_forest"] = "rf", "random_forest"
    return out


def compute_metrics(out):
    y = out["labels"]
    metrics = {}
    for name, pred in out["pred"].items():
        m = metrics_from_confusion(confusion(y, pred))
        check_against_sklearn(y, pred, m)
        m["confusion"] = confusion(y, pred)
        metrics[name] = m
    return metrics


def family_mean_std(out, metrics):
    rows = []
    for family in sorted({f for n, f in out["family"].items() if out["kind"][n] == "single"}):
        names = [n for n in out["pred"] if out["kind"][n] == "single" and out["family"][n] == family]
        row = {"model": family, "n_seeds": len(names)}
        for k in ("accuracy", "macro_f1", "macro_precision", "macro_recall"):
            v = np.array([metrics[n][k] for n in names])
            row[f"{k}_mean"] = float(v.mean())
            row[f"{k}_std"] = float(v.std(ddof=1)) if len(v) > 1 else float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def write_outputs(out, metrics, out_dir, split, pairs, opposite_handed, extra=None):
    out_dir.mkdir(parents=True, exist_ok=True)
    y, pids = out["labels"], out["participant_ids"]
    settings, boot, diffs = player_bootstrap(y, out["pred"], pids, pairs)
    rows = []
    for name, m in metrics.items():
        rows.append({"model": name, "kind": out["kind"][name], "family": out["family"][name],
                     "n_clips": int(len(y)), "accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
                     "macro_precision": m["macro_precision"], "macro_recall": m["macro_recall"],
                     "macro_f1_ci_low": boot[name]["macro_f1"]["low"],
                     "macro_f1_ci_high": boot[name]["macro_f1"]["high"],
                     "accuracy_ci_low": boot[name]["accuracy"]["low"],
                     "accuracy_ci_high": boot[name]["accuracy"]["high"]})
        save_per_class(m, name, out_dir)
        save_confusion(m["confusion"], name, out_dir, f"{name} - {split} confusion matrix")
    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "metrics.csv", index=False)
    fam = family_mean_std(out, metrics)
    fam.to_csv(out_dir / "single_models_mean_std.csv", index=False)
    pd.DataFrame([{"comparison": k, "metric": mk, **mv} for k, v in diffs.items() for mk, mv in v.items()]
                 ).to_csv(out_dir / "bootstrap_paired_differences.csv", index=False)
    (out_dir / "bootstrap.json").write_text(json.dumps(
        {"settings": settings, "per_model": boot, "paired_differences": diffs,
         "note": "Only 8 players: these intervals are wide and approximate."}, indent=2))
    per_player, groups = breakdowns(y, out["pred"], pids, opposite_handed)
    per_player.to_csv(out_dir / "per_player.csv", index=False)
    groups.to_csv(out_dir / "breakdowns.csv", index=False)
    np.savez(out_dir / "predictions.npz", labels=y, video_paths=np.array(out["video_paths"]),
             participant_ids=np.array(pids), class_names=np.array(CLASS_NAMES),
             **{f"probs__{n}": p.astype(np.float32) for n, p in out["probs"].items()},
             **{f"pred__{n}": p for n, p in out["pred"].items()})
    result = {"split": split, "n_clips": int(len(y)), "n_players": len(set(pids)),
              "class_names": list(CLASS_NAMES),
              "metric_definition": "macro metrics over the fixed 12 labels, zero_division=0",
              "metrics": {r["model"]: {k: r[k] for k in r if k != "model"} for r in rows},
              "single_models_mean_std": fam.to_dict(orient="records"),
              "bootstrap": {"settings": settings, "paired_differences": diffs},
              "checkpoints": {n: {"seed": c.get("seed"), "git_commit": c.get("git_commit"),
                                  "git_dirty": c.get("git_dirty")} for n, c in out["configs"].items()},
              **(extra or {})}
    (out_dir / "summary.json").write_text(json.dumps(result, indent=2))
    text = format_summary(summary, fam, diffs, groups, split, settings)
    (out_dir / "summary.txt").write_text(text)
    print(text)
    return result


def format_summary(summary, fam, diffs, groups, split, settings):
    L = [f"{split.upper()} EVALUATION ({summary.n_clips.iloc[0]} clips, {settings['n_players']} players; "
         "macro metrics over the fixed 12 labels, zero_division=0)", "",
         f"{'model':22s} {'acc':>7s} {'macro-F1':>9s} {'macro-P':>8s} {'macro-R':>8s}   "
         f"{'macro-F1 95% CI':>17s}   {'acc 95% CI':>17s}"]
    for r in summary.itertuples():
        L.append(f"{r.model:22s} {r.accuracy:7.4f} {r.macro_f1:9.4f} {r.macro_precision:8.4f} "
                 f"{r.macro_recall:8.4f}   [{r.macro_f1_ci_low:.4f}, {r.macro_f1_ci_high:.4f}]   "
                 f"[{r.accuracy_ci_low:.4f}, {r.accuracy_ci_high:.4f}]")
    L += ["", "single models, mean ± sample std over seeds:"]
    for r in fam.itertuples():
        L.append(f"  {r.model:8s} (n={r.n_seeds}) acc {r.accuracy_mean:.4f} ± {r.accuracy_std:.4f}  "
                 f"macro-F1 {r.macro_f1_mean:.4f} ± {r.macro_f1_std:.4f}  "
                 f"macro-P {r.macro_precision_mean:.4f} ± {r.macro_precision_std:.4f}  "
                 f"macro-R {r.macro_recall_mean:.4f} ± {r.macro_recall_std:.4f}")
    L += ["", f"paired differences (player bootstrap: {settings['n_resamples']} resamples of "
              f"{settings['n_players']} players, seed {settings['seed']}, 95% percentile intervals):"]
    for k, v in diffs.items():
        for mk, mv in v.items():
            L.append(f"  {k:36s} {mk:9s} {mv['observed']:+.4f}  [{mv['low']:+.4f}, {mv['high']:+.4f}]  "
                     f"(> 0 in {100 * mv['share_of_resamples_above_0']:.1f}% of resamples)")
    L.append("  NOTE: with only 8 players these intervals are wide and approximate.")
    L += ["", "breakdowns (descriptive only; pooled macro-F1 over the group's clips):"]
    fams = [c[:-len("_macro_f1")] for c in groups.columns
            if c.endswith("_macro_f1") and not c.endswith("_mean_player_macro_f1")]
    show = [f for f in fams if "ensemble" in f or f == "random_forest"]
    for r in groups.to_dict(orient="records"):
        vals = "  ".join(f"{f} {r[f + '_macro_f1']:.4f}" for f in show)
        L.append(f"  {r['group']:16s} ({r['n_players']} players, {r['n_clips']} clips): {vals}")
    return "\n".join(L) + "\n"


# ----------------------------------------------------------------------------
# B5 one-time test evaluation
# ----------------------------------------------------------------------------

def git(*cmd):
    return subprocess.run(["git", *cmd], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()


def b5_prechecks():
    """Everything that can be checked without scoring the test set. Returns context."""
    checks = []
    if TEST_MARKER.exists():
        raise SystemExit(f"REFUSED: the test set was already evaluated ({TEST_MARKER} exists). "
                         "The B5 test evaluation runs exactly once.")
    if not SELECTION_JSON.exists():
        raise SystemExit(f"REFUSED: {SELECTION_JSON} must exist before the test evaluation")
    selection = json.loads(SELECTION_JSON.read_text())
    rel = str(SELECTION_JSON.relative_to(REPO_ROOT))
    if not git("log", "-1", "--format=%H", "--", rel):
        raise SystemExit(f"REFUSED: {rel} is not committed")
    if git("status", "--porcelain", "--", rel):
        raise SystemExit(f"REFUSED: {rel} differs from its committed version")
    checks.append(f"selection.json present, committed in {git('log', '-1', '--format=%h', '--', rel)} "
                  f"and unchanged; selected classifier: {selection['selected_classifier']}")
    code_commit = selection["code_commit"]

    splits = json.loads(SPLITS_JSON.read_text())
    test_players = sorted(splits["test"], key=lambda p: int(p[1:]))
    assert len(test_players) == 8 and len(set(test_players)) == 8
    assert not set(test_players) & (set(splits["train"]) | set(splits["val"]))
    checks.append(f"test players = the 8 in data/splits.json: {test_players}")

    rf, cols = load_rf()
    checks.append(f"RF checkpoint: {len(cols)} feature columns match data/features.csv; "
                  f"classes_ order == CLASS_NAMES ({len(CLASS_NAMES)} classes)")

    final = {c["model"]: c for c in json.loads(FINAL_CONFIGS.read_text())}
    train_ids = json.loads((RUNS_B5 / "train_val_participants.json").read_text())["train"]
    groups = {}
    for model in B5_MODELS:
        groups[model] = []
        for seed in B5_SEEDS:
            path = RUNS_B5 / f"{model}_seed{seed}" / "final.pt"
            assert path.exists() and (path.parent / "history.json").exists(), f"missing {path}"
            cfg = torch.load(path, map_location="cpu")["config"]
            assert cfg["git_commit"] == code_commit and cfg["git_dirty"] is False, (
                f"{path}: commit {cfg['git_commit']} dirty={cfg['git_dirty']}, expected {code_commit} clean")
            assert cfg["training"]["fixed_epochs"] == final[model]["b5_epochs"] == cfg["epochs_run"]
            assert cfg["seed"] == seed and cfg["data"]["participants"]["train"] == sorted(train_ids)
            assert not set(cfg["data"]["participants"]["train"]) & set(test_players)
            groups[model].append((f"{model}_seed{seed}", path))
    checks.append(f"10 checkpoints present; all record {code_commit[:7]} dirty=False, their seed, "
                  "the fixed epoch count and the 47 train+val players (no test player)")
    return selection, (rf, cols), groups, test_players, checks


def rf_consistency(metrics):
    """RF test result must reproduce A7: rounded accuracy/macro-F1 and the exact confusion matrix."""
    m = metrics["random_forest"]
    got = {"accuracy": round(m["accuracy"], 4), "macro_f1": round(m["macro_f1"], 4)}
    saved = pd.read_csv(RF_CONFUSION_CSV, index_col=0)
    assert list(saved.index) == list(CLASS_NAMES) and list(saved.columns) == list(CLASS_NAMES)
    cm_same = bool((saved.to_numpy() == m["confusion"]).all())
    ok = got == RF_EXPECTED_TEST and cm_same
    msg = (f"RF consistency: accuracy {got['accuracy']} (expected {RF_EXPECTED_TEST['accuracy']}), "
           f"macro-F1 {got['macro_f1']} (expected {RF_EXPECTED_TEST['macro_f1']}), confusion matrix "
           f"{'identical to' if cm_same else 'DIFFERENT FROM'} results/rf_confusion_matrix.csv -> "
           f"{'OK' if ok else 'FAILED'}")
    return ok, msg


def b5_test(device="mps"):
    device = pick_device(device)
    assert str(device) == "mps", f"B5 runs on MPS, got {device}"
    selection, rf_loaded, groups, test_players, checks = b5_prechecks()
    print("PRECHECKS (before scoring anything):")
    for c in checks:
        print("  OK", c)

    RESULTS_B5.mkdir(parents=True, exist_ok=True)
    TEST_MARKER.write_text(f"B5 test evaluation started {datetime.now():%Y-%m-%d %H:%M:%S}, "
                           f"code commit {git('rev-parse', 'HEAD')}\n")
    out = evaluate_models("test", groups, include_rf=True, device=device, rf_loaded=rf_loaded)
    assert sorted(set(out["participant_ids"]), key=lambda p: int(p[1:])) == test_players
    assert len(out["labels"]) == 272, f"expected 272 test clips, got {len(out['labels'])}"
    print(f"  OK test data: {len(out['labels'])} clips from the 8 test players; RF rows are the same videos")
    metrics = compute_metrics(out)
    print("  OK all metrics equal sklearn (labels = 12 fixed, zero_division=0)")
    ok, msg = rf_consistency(metrics)
    print(("  OK " if ok else "  STOP ") + msg)
    if not ok:
        (RESULTS_B5 / "rf_consistency_FAILED.txt").write_text(msg + "\n")
        raise SystemExit("RF consistency check failed: stopping before writing any test metrics.")

    pairs = [("cnn1d_ensemble5", "random_forest"), ("stgcn_ensemble5", "random_forest"),
             ("cnn1d_ensemble5", "stgcn_ensemble5")]
    extra = {"date": f"{datetime.now():%Y-%m-%d %H:%M:%S}", "code_commit": git("rev-parse", "HEAD"),
             "selection": selection, "prechecks": checks, "rf_consistency": msg,
             "opposite_handed_test_players": list(OPPOSITE_HANDED_TEST),
             "headline": {"cnn1d": "cnn1d_ensemble5", "stgcn": "stgcn_ensemble5"}}
    print()
    return write_outputs(out, metrics, RESULTS_B5, "test", pairs, OPPOSITE_HANDED_TEST, extra)


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Evaluate stroke classifiers")
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("split", help="evaluate on a non-test split (development / checks)")
    s.add_argument("--split", required=True, choices=["train", "val"])
    s.add_argument("--group", action="append", default=[],
                   help="FAMILY=ckpt1,ckpt2,... (an ensemble is added for 2+ checkpoints)")
    s.add_argument("--rf", action="store_true", help="also score the RF checkpoint")
    s.add_argument("--opposite-handed", default="", help="comma-separated player IDs (breakdown)")
    s.add_argument("--device", default="mps")
    s.add_argument("--out", required=True)
    t = sub.add_parser("b5-test", help="the one-time B5 test evaluation")
    t.add_argument("--device", default="mps")
    args = parser.parse_args()

    if args.command == "b5-test":
        b5_test(args.device)
        return
    groups = {}
    for g in args.group:
        family, paths = g.split("=", 1)
        paths = [Path(p) for p in paths.split(",")]
        groups[family] = [(f"{family}_{p.parent.name}", p) for p in paths]
    out = evaluate_models(args.split, groups, args.rf, pick_device(args.device))
    metrics = compute_metrics(out)
    ens = [n for n in out["pred"] if out["kind"][n] == "ensemble"]
    pairs = [(e, "random_forest") for e in ens] if args.rf else []
    if len(ens) >= 2:
        pairs.append((ens[0], ens[1]))
    oh = tuple(p for p in args.opposite_handed.split(",") if p)
    write_outputs(out, metrics, Path(args.out), args.split, pairs, oh)


if __name__ == "__main__":
    sys.exit(main())

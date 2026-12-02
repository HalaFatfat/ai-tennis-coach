"""B6 - run frozen models once on the 111 generalization clips; save 12-class probabilities.

    # 2c: CNN with both branches' code (the halas-task run is the official CNN run)
    conda run -n tennis python -B evaluation/b6_predict.py --code-root . \
        --models cnn --out-dir results/b6/predictions/raw
    conda run -n tennis python -B evaluation/b6_predict.py --code-root ../ai-tennis-coach-hala-trial \
        --models cnn --out-dir results/b6/sanity/hala-trial
    # 3: every other model once
    conda run -n tennis python -B evaluation/b6_predict.py --code-root . \
        --models stgcn rf --out-dir results/b6/predictions/raw
    conda run -n tennis python -B evaluation/b6_predict.py --code-root ../ai-tennis-coach-hala-trial \
        --models streams streams_cnn_half streams_stgcn_half --out-dir results/b6/predictions/raw

Checkpoint folders default to THIS repo's runs/b5 and runs/final (not the code root's),
so both branches use the same verified local checkpoints.

``--code-root`` is the checkout whose ``models`` package is imported (halas-task, or the
hala-trial worktree). Nothing else from that checkout or from this repo is imported here,
so this script works with either branch's code: it only calls models.predict. Family
columns are NOT computed here; evaluation/b6_metrics.py adds them on halas-task code.

Writes one CSV per model (<out-dir>/<model>.csv) and one run-info JSON. Refuses to
overwrite an existing output. Inference only, CPU, no augmentation.
"""

import argparse
import json
import os
import subprocess
import sys
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

THIS_REPO = Path(__file__).resolve().parents[1]           # halas-task checkout (this script's repo)
RULE_FILE = THIS_REPO / "results" / "b6" / "comparison_rule.json"
JOINT_IDS = [0] + list(range(11, 33))
WARN_TEXT = "outside the training data"
HALVES = {"streams_cnn_half": "cnn1d", "streams_stgcn_half": "stgcn"}
ALL_MODELS = ("cnn", "stgcn", "rf", "streams", *HALVES)


def prob_col(name):
    return "p_" + name.lower().replace(" ", "_")


def git_state(root):
    """(HEAD commit, modified tracked files, untracked files). Untracked files (the new B6
    scripts, models/families.py) are allowed: models.predict never imports them."""
    commit = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    modified = subprocess.check_output(["git", "-C", str(root), "status", "--porcelain",
                                        "--untracked-files=no"], text=True).strip()
    untracked = subprocess.check_output(["git", "-C", str(root), "ls-files", "--others",
                                         "--exclude-standard"], text=True).split()
    return commit, modified, untracked


def import_models(code_root):
    sys.path.insert(0, str(code_root))
    import models.predict as pm
    got = Path(pm.__file__).resolve().parents[1]
    if got != code_root:
        sys.exit(f"STOP: imported models.predict from {got}, expected {code_root}")
    return pm


def load_clips(data_root):
    labels = pd.read_csv(data_root / "own_videos" / "labels.csv")
    if labels["accepted"].dtype != bool:
        sys.exit(f"STOP: labels.csv 'accepted' is not boolean (dtype {labels['accepted'].dtype})")
    acc = labels[labels["accepted"]].sort_values("file_name").reset_index(drop=True)
    if acc["file_name"].duplicated().any():
        sys.exit("STOP: duplicated file_name among accepted rows")
    clean = data_root / "own_videos" / "cleaned"
    on_disk = sorted(p.stem for p in clean.glob("*.npz"))
    if on_disk != list(acc["file_name"]):
        sys.exit(f"STOP: cleaned/*.npz ({len(on_disk)}) do not match the accepted rows ({len(acc)})")
    strokes, fps = [], []
    for name in acc["file_name"]:
        z = np.load(clean / f"{name}.npz", allow_pickle=False)
        if z["joint_ids"].tolist() != JOINT_IDS:
            sys.exit(f"STOP: {name}: joint_ids {z['joint_ids'].tolist()} != {JOINT_IDS}")
        strokes.append(z["landmarks"])
        fps.append(float(z["fps"]))
    return acc, strokes, fps


def run_model(pm, model, strokes, fps, b5_dir, final_dir, rf_path):
    """Returns (probs (N,12) float64, mirrored list, members, model commit, n warnings)."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if model in ("cnn", "stgcn"):
            res = pm.predict_batch(strokes, fps, model=model, device="cpu", checkpoint_dir=b5_dir)
        elif model == "rf":
            res = pm.predict_batch(strokes, fps, model="rf", rf_path=rf_path)
        elif model == "streams":
            res = pm.predict_batch(strokes, fps, model="streams", device="cpu", checkpoint_dir=final_dir)
        else:
            res = None
    n_warn = sum(WARN_TEXT in str(w.message) for w in caught)
    other = [str(w.message) for w in caught if WARN_TEXT not in str(w.message)]
    if other:
        print(f"[{model}] other warnings ({len(other)}): " + " | ".join(sorted(set(other))))
    if res is not None:
        probs = np.array([[r["probabilities"][c] for c in pm.CLASS_NAMES] for r in res], dtype=np.float64)
        return probs, [r["mirrored"] for r in res], res[0]["members"], res[0]["commit"], n_warn

    # Streams halves: the frozen bundle (hashes and configs checked by get_model), one
    # architecture group at a time through the same _streams_probs as model="streams".
    bundle = pm.get_model("streams", "cpu", final_dir)
    arch = HALVES[model]
    groups = [g for g, a in zip(bundle["groups"], pm.STREAMS_ARCHS) if a == arch]
    if len(groups) != 1 or not all(n.startswith(arch + "_") for n in groups[0]["names"]):
        sys.exit(f"STOP: could not find the {arch} group in the streams bundle")
    arrays = [np.asarray(s) for s in strokes]
    probs, mirrored = pm._streams_probs({"groups": groups}, arrays, "cpu")
    return probs, mirrored, list(groups[0]["names"]), bundle["commit"], 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--code-root", required=True, type=Path)
    ap.add_argument("--models", nargs="+", required=True, choices=ALL_MODELS)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--b5-dir", type=Path, default=THIS_REPO / "runs" / "b5")
    ap.add_argument("--final-dir", type=Path, default=THIS_REPO / "runs" / "final")
    ap.add_argument("--data-root", type=Path, default=None, help="default: $TENNIS_DATA_ROOT")
    args = ap.parse_args()

    if not RULE_FILE.is_file():
        sys.exit(f"STOP: {RULE_FILE} must exist before any B6 model is run")
    code_root = args.code_root.resolve()
    data_root = args.data_root or (Path(os.environ["TENNIS_DATA_ROOT"]) if "TENNIS_DATA_ROOT" in os.environ else None)
    if data_root is None:
        sys.exit("STOP: TENNIS_DATA_ROOT is not set (use the tennis conda env or --data-root)")
    data_root = data_root.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    outputs = {m: out_dir / f"{m}.csv" for m in args.models}
    clash = [str(p) for p in outputs.values() if p.exists()]
    if clash:
        sys.exit(f"STOP: refusing to overwrite {clash}")

    commit, modified, untracked = git_state(code_root)
    if modified:
        sys.exit(f"STOP: code root {code_root} has modified tracked files:\n{modified}")
    pm = import_models(code_root)
    if any(m.startswith("streams") for m in args.models) and "streams" not in pm.MODELS:
        sys.exit(f"STOP: code at {code_root} has no model='streams'")
    rf_path = data_root / "checkpoints" / "random_forest.joblib"

    acc, strokes, fps = load_clips(data_root)
    info = {"date": stamp, "code_root": str(code_root), "code_commit": commit,
            "untracked_files_in_code_root": untracked, "data_root": str(data_root),
            "n_clips": len(acc), "models": {}}
    for model in args.models:
        probs, mirrored, members, model_commit, n_warn = run_model(
            pm, model, strokes, fps, args.b5_dir.resolve(), args.final_dir.resolve(), rf_path)
        if probs.shape != (len(acc), len(pm.CLASS_NAMES)) or not np.isfinite(probs).all():
            sys.exit(f"STOP: {model}: bad probabilities, shape {probs.shape}")
        if not np.allclose(probs.sum(1), 1.0, atol=1e-6):
            sys.exit(f"STOP: {model}: probabilities do not sum to 1")
        df = pd.DataFrame({
            "clip": acc["file_name"], "participant": acc["participant_id"], "level": acc["level"],
            "true_family": acc["stroke"], "n_frames": [len(s) for s in strokes], "fps": fps,
            "duration_s": [len(s) / f for s, f in zip(strokes, fps)], "mirrored": mirrored})
        for i, c in enumerate(pm.CLASS_NAMES):
            df[prob_col(c)] = probs[:, i]
        best = probs.argmax(1)
        df["pred_class"] = [pm.CLASS_NAMES[k] for k in best]
        df["pred_class_prob"] = probs[np.arange(len(best)), best]
        df["model"] = model
        df["model_commit"] = model_commit
        df["code_commit"] = commit
        df.to_csv(outputs[model], index=False, float_format="%.17g")   # float64 round-trips exactly
        info["models"][model] = {"output": str(outputs[model]), "members": members,
                                 "model_commit": model_commit, "n_predicted": int(len(df)),
                                 "n_short_or_out_of_range_warnings": n_warn,
                                 "n_mirrored": int(sum(bool(m) for m in mirrored if m is not None))}
        print(f"[{model}] {len(df)} clips predicted, {n_warn} out-of-range warnings -> {outputs[model]}")

    if "streams" in args.models and all(h in args.models for h in HALVES):
        full = pd.read_csv(outputs["streams"])
        halves = [pd.read_csv(outputs[h]) for h in HALVES]
        cols = [prob_col(c) for c in pm.CLASS_NAMES]
        mean = np.mean([h[cols].to_numpy() for h in halves], axis=0)
        same = bool(np.array_equal(mean, full[cols].to_numpy()))
        info["halves_mean_equals_streams"] = same
        print(f"check: mean of the two halves == streams output exactly: {same}")
        if not same:
            print(f"  max abs difference {np.abs(mean - full[cols].to_numpy()).max():.3e}")

    tag = Path(code_root).name
    info_path = out_dir / f"run_info__{tag}__{stamp}.json"
    info_path.write_text(json.dumps(info, indent=2) + "\n")
    print(f"run info -> {info_path}")


if __name__ == "__main__":
    main()

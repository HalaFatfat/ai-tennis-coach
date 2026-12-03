"""Final-model training driver (git-ignored). Trains the frozen stream ensemble on the 47
train+val players with fixed epochs, then writes runs/final/manifest.json. No test data.

    nohup python runs/final/train_final.py >> runs/final/train_final.log 2>&1 &

Same method as B5 (runs/b5/train_b5.py, models.train --fixed-epochs); the only changes are
--streams and the epoch counts (median best epoch of the 15 stream CV runs, models/tune.py:471).
"""
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
EXPECTED = "dac4ca6f988a1604eea55e1ff3f9b3077741a6bd"
RUNS = REPO / "runs" / "final"
PARTS = REPO / "runs" / "b5" / "train_val_participants.json"
MANIFEST = RUNS / "manifest.json"
SEEDS = (42, 43, 44)
PLAN = {  # model -> (variant, streams, CV run dir pattern)
    "cnn1d": ("JBM", ["joint", "bone", "motion"]),
    "stgcn": ("JM", ["joint", "motion"]),
}


def say(msg):
    print(f"[{time.strftime('%F %T')}] {msg}", flush=True)


def git(*cmd):
    return subprocess.run(["git", *cmd], cwd=REPO, capture_output=True, text=True).stdout.strip()


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def epochs_from_cv(model, cid, variant):
    """B5 method (models/tune.py:471): int(round(median best epoch)) over 5 folds x 3 seeds."""
    vals = []
    for f in range(5):
        for s in SEEDS:
            d = REPO / "runs" / "streams" / "runs" / f"{model}_c{cid:02d}_{variant}_f{f}_s{s}"
            c = json.loads((d / "config.json").read_text())
            assert c["git_commit"] == EXPECTED and c["git_dirty"] is False, d
            vals.append(int(json.loads((d / "history.json").read_text())["best"]["epoch"]))
    assert len(vals) == 15
    return int(round(float(np.median(vals)))), vals


def main():
    splits = json.loads((REPO / "data" / "splits.json").read_text())
    train_ids = json.loads(PARTS.read_text())["train"]
    assert len(train_ids) == 47 and set(train_ids) == set(splits["train"]) | set(splits["val"])
    assert not set(train_ids) & set(splits["test"]), "test player in the training list"
    assert not MANIFEST.exists(), "manifest already written: the final model is frozen"
    say(f"training list: {len(train_ids)} players, no test player")
    cfgs = {c["model"]: c for c in json.loads((REPO / "results" / "b4" / "final_configs.json").read_text())}
    epochs = {m: epochs_from_cv(m, cfgs[m]["config_id"], PLAN[m][0]) for m in PLAN}
    assert epochs["cnn1d"][0] == 49 and epochs["stgcn"][0] == 67, epochs
    runs = []
    for model, (variant, streams) in PLAN.items():
        cfg, n_ep = cfgs[model], epochs[model][0]
        d, t = cfg["data"], cfg["train"]
        for seed in SEEDS:
            name = f"{model}_{variant}_seed{seed}"
            out = RUNS / name
            runs.append((model, variant, streams, seed, name))
            if (out / "history.json").exists():
                say(f"skip {name} (done)")
                continue
            assert git("rev-parse", "HEAD") == EXPECTED, "HEAD changed"
            assert not git("status", "--porcelain", "--untracked-files=no"), "modified tracked files"
            cmd = [sys.executable, "-m", "models.train", "train", "--model", model,
                   "--model-args", json.dumps(cfg["model_args"]), "--seed", str(seed), "--device", "mps",
                   "--out-dir", str(RUNS), "--run-name", name, "--max-epochs", str(cfg["max_epochs"]),
                   "--fixed-epochs", str(n_ep), "--train-participants-file", str(PARTS),
                   "--use-z" if d["use_z"] else "--no-use-z", "--handedness", d["handedness"],
                   "--mirror-aug-p", str(d["mirror_aug_p"]), "--lr", str(t["lr"]),
                   "--weight-decay", str(t["weight_decay"]), "--batch-size", str(t["batch_size"]),
                   "--label-smoothing", str(t["label_smoothing"]), "--lr-schedule", t["lr_schedule"],
                   "--streams", *streams]
            if d["geometric_aug"]:
                cmd.append("--geometric-aug")
            say(f"start {name}: {n_ep} epochs, streams {streams}")
            t0 = time.time()
            with open(RUNS / f"{name}.log", "w") as f:
                rc = subprocess.run(cmd, cwd=REPO, stdout=f, stderr=subprocess.STDOUT).returncode
            if rc != 0:
                say(f"ERROR {name} exited {rc}; see runs/final/{name}.log")
                sys.exit(1)
            h = json.loads((out / "history.json").read_text())["final"]
            say(f"done {name}: {h['epoch']} epochs, final train_loss {h['train_loss']:.4f}, "
                f"train time {h['train_seconds']:.0f}s, wall {time.time() - t0:.0f}s")

    # ---- checks and manifest ------------------------------------------------------------
    models = []
    for model, variant, streams, seed, name in runs:
        out = RUNS / name
        c = json.loads((out / "config.json").read_text())
        cfg, d, t = cfgs[model], cfgs[model]["data"], cfgs[model]["train"]
        assert c["git_commit"] == EXPECTED and c["git_dirty"] is False, (name, c["git_commit"], c["git_dirty"])
        assert c["data"]["streams"] == streams, name
        assert c["training"]["fixed_epochs"] == c["epochs_run"] == epochs[model][0], name
        assert c["seed"] == seed and c["model"] == model, name
        assert c["data"]["use_z"] == d["use_z"] and c["data"]["handedness"] == d["handedness"], name
        assert c["data"]["mirror_aug_p"] == d["mirror_aug_p"], name
        assert all(c["data"][k] == d["geometric_aug"] for k in ("scale_aug", "rotate_aug", "time_jitter_aug")), name
        assert all(c["training"][k] == t[k] for k in ("lr", "weight_decay", "batch_size", "label_smoothing")), name
        assert c["training"]["max_epochs"] == cfg["max_epochs"], name
        assert {k: v for k, v in c["model_config"].items() if k in cfg["model_args"]} == cfg["model_args"], name
        assert c["model_config"]["in_coords"] == (3 if d["use_z"] else 2) * len(streams), name
        assert c["data"]["participants"]["val"] == [], name
        assert sorted(c["data"]["participants"]["train"]) == sorted(train_ids), name
        assert not set(c["data"]["participants"]["train"]) & set(splits["test"]), f"test player in {name}"
        ckpt = out / "final.pt"
        models.append({
            "name": name, "architecture": model, "config_id": cfg["config_id"], "variant": variant,
            "checkpoint": str(ckpt.relative_to(REPO)), "sha256": sha256(ckpt), "bytes": ckpt.stat().st_size,
            "seed": seed, "fixed_epochs": c["training"]["fixed_epochs"],
            "model_config": c["model_config"], "num_parameters": c["num_parameters"],
            "data": {k: v for k, v in c["data"].items() if k != "participants"},
            "training": c["training"], "class_names": c["class_names"],
            "git_commit": c["git_commit"], "git_dirty": c["git_dirty"], "torch_version": c["torch_version"],
            "device": c["device"], "final_train_loss": c["final"]["train_loss"],
            "train_seconds": c["final"]["train_seconds"]})
    manifest = {
        "frozen": "This is the final model. Nothing in this manifest changes after it was written.",
        "created": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "commit": EXPECTED, "branch": git("rev-parse", "--abbrev-ref", "HEAD"), "dirty": False,
        "name": "streams ensemble: CNN #51 J+B+M + ST-GCN #42 J+M, 3 seeds each",
        "test_policy": "runs/streams/test_policy.json: not evaluated on the THETIS test set; "
                       "to be evaluated once on a new dataset, seen only after this freeze",
        "train_participants": {"file": str(PARTS.relative_to(REPO)), "sha256": sha256(PARTS),
                               "n_players": len(train_ids), "players": sorted(train_ids),
                               "note": "all 47 train+val players of data/splits.json; no test player"},
        "epoch_selection": {
            "method": "B5 method (models/tune.py:471): fixed epochs = int(round(median best epoch)) over the "
                      "15 stream CV runs (5 folds x seeds 42/43/44) of that architecture and variant; trained "
                      "with models.train --fixed-epochs (no validation set, final-epoch weights saved)",
            **{f"{m}_{PLAN[m][0]}": {"best_epochs_fold_seed_order": epochs[m][1], "median": float(np.median(epochs[m][1])),
                                     "fixed_epochs": epochs[m][0]} for m in PLAN}},
        "ensemble_rule": "softmax probabilities: average the 3 seeds of each architecture, then 50/50 "
                         "across the two architectures (cnn1d J+B+M, stgcn J+M); prediction = argmax",
        "input": "cleaned landmarks (T, 23, 3) -> models.dataset.preprocess_clip with each model's data options "
                 "(no augmentation) -> models.dataset.apply_streams with the model's streams",
        "selection_evidence": {"decision_rules": ["results/streams/decision_rule.json",
                                                  "results/ensemble/decision_rule.json"],
                               "cv_macro_f1": {"primary_ensemble": 0.7153, "cnn1d_JBM": 0.7015, "stgcn_JM": 0.6869}},
        "models": models,
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
    say(f"wrote {MANIFEST.relative_to(REPO)} (sha256 {sha256(MANIFEST)})")
    say("all final training runs finished")


if __name__ == "__main__":
    main()

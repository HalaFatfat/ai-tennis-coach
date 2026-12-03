# B4 – hyperparameter tuning driver – Person B
"""
Three-stage tuning for cnn1d and stgcn. Uses only the 47 train+val players;
the 8 test players are never loaded (asserted here and in models.train).

Stage 1  data options grid (16 combos x 3 seeds) on the original train/val split
Stage 2  random search (60 configs x 3 seeds) with stage-1 data options fixed
Stage 3  5-fold CV by player on the top 3 stage-2 configs (x 3 seeds)

Each run is a subprocess: python -m models.train train ... (MPS, max 300 epochs).
Resumable: a run with history.json + best.pt + val_outputs.npz is skipped.
Unfinished run folders are deleted and re-run. Any failed run stops the job.

    python -m models.tune                 # all stages
    python -m models.tune --stages 1      # one stage (earlier stages must be done)

Runs:     runs/b4/stage{1,2,3}/<run_name>/   (git-ignored), log: runs/b4/tune.log
Results:  results/b4/*.csv, *.json             (small, meant to be committed)
"""

import argparse
import itertools
import json
import math
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from models.dataset import CLASS_NAMES, REPO_ROOT, SPLITS_JSON, load_cache

RUNS = REPO_ROOT / "runs" / "b4"
RESULTS = REPO_ROOT / "results" / "b4"
LOG_FILE = RUNS / "tune.log"

MODELS = ("cnn1d", "stgcn")
SEEDS = (42, 43, 44)
MAX_EPOCHS = 300
DEVICE = "mps"
N_SEARCH = 60
SEARCH_SEEDS = {"cnn1d": 2024, "stgcn": 2025}
FOLD_SEED = 364
N_FOLDS = 5
TOP_K = 3
MAX_PARAMS = 500_000
OPPOSITE_HANDED = ["p5", "p7", "p9", "p24", "p48", "p52"]   # non-test members of that group

DEFAULT_TRAIN = {"lr": 1e-3, "weight_decay": 1e-2, "batch_size": 32, "label_smoothing": 0.0,
                 "lr_schedule": "none", "patience": 15}
DEFAULT_ARCH = {
    "cnn1d": {"n_blocks": 3, "base_channels": 64, "kernel_size": 5, "dropout": 0.3, "pool_every": 0},
    "stgcn": {"n_blocks": 4, "base_channels": 32, "temporal_kernel": 9, "dropout": 0.3,
              "partition": "spatial", "edge_importance": False},
}
BASELINE_RUNS = {"cnn1d": "runs/b2/cnn1d_baseline_seed{}_clean",
                 "stgcn": "runs/b3/stgcn_baseline_seed{}_clean"}
RF_VAL_F1 = 0.466


# ----------------------------------------------------------------------------
# Logging and run execution
# ----------------------------------------------------------------------------

def log(msg=""):
    RUNS.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = str(msg).splitlines() or [""]
    with open(LOG_FILE, "a") as f:
        for line in lines:
            f.write(f"[{stamp}] {line}\n")
    print(msg, flush=True)


def stop(msg):
    log(f"STOPPED: {msg}")
    raise SystemExit(f"STOPPED: {msg}")


def channels_for(n_blocks, base):
    """First ceil(n/2) blocks use base channels, the rest 2*base (reproduces both defaults)."""
    half = math.ceil(n_blocks / 2)
    return [base] * half + [2 * base] * (n_blocks - half)


def model_args_for(model, arch):
    ch = channels_for(arch["n_blocks"], arch["base_channels"])
    if model == "cnn1d":
        return {"channels": ch, "kernel_size": arch["kernel_size"], "dropout": arch["dropout"],
                "pool_every": arch["pool_every"]}
    return {"channels": ch, "temporal_kernel": arch["temporal_kernel"], "dropout": arch["dropout"],
            "partition": arch["partition"], "edge_importance": arch["edge_importance"]}


def is_done(d):
    return all((d / f).exists() for f in ("history.json", "best.pt", "val_outputs.npz"))


def load_result(d):
    h = json.loads((d / "history.json").read_text())
    c = json.loads((d / "config.json").read_text())
    meta = json.loads((d / "tune_meta.json").read_text()) if (d / "tune_meta.json").exists() else {}
    for row in h["history"]:
        if not all(math.isfinite(row[k]) for k in ("train_loss", "val_loss", "val_macro_f1")):
            stop(f"non-finite values in {d}")
    return {"val_macro_f1": h["best"]["val_macro_f1"], "val_accuracy": h["best"]["val_accuracy"],
            "val_loss": h["best"]["val_loss"], "best_epoch": h["best"]["epoch"],
            "epochs_run": len(h["history"]), "num_parameters": c["num_parameters"],
            "wall_seconds": meta.get("wall_seconds"), "dir": str(d)}


def train_run(stage, name, model, model_args, data, train, seed, participants_file=None):
    out = RUNS / stage
    d = out / name
    if is_done(d):
        return load_result(d)
    if d.exists():
        shutil.rmtree(d)
    cmd = [sys.executable, "-m", "models.train", "train", "--model", model,
           "--model-args", json.dumps(model_args), "--seed", str(seed), "--device", DEVICE,
           "--out-dir", str(out), "--run-name", name, "--max-epochs", str(MAX_EPOCHS),
           "--use-z" if data["use_z"] else "--no-use-z", "--handedness", data["handedness"],
           "--mirror-aug-p", repr(float(data["mirror_aug_p"])),
           "--lr", repr(float(train["lr"])), "--weight-decay", repr(float(train["weight_decay"])),
           "--batch-size", str(train["batch_size"]),
           "--label-smoothing", repr(float(train["label_smoothing"])),
           "--lr-schedule", train["lr_schedule"], "--patience", str(train["patience"])]
    if data["geometric_aug"]:
        cmd.append("--geometric-aug")
    if participants_file:
        cmd += ["--participants-file", str(participants_file)]
    (out / "logs").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(out / "logs" / f"{name}.log", "w") as f:
        proc = subprocess.run(cmd, cwd=REPO_ROOT, stdout=f, stderr=subprocess.STDOUT)
    wall = time.time() - t0
    if proc.returncode != 0 or not is_done(d):
        tail = (out / "logs" / f"{name}.log").read_text().splitlines()[-15:]
        stop(f"run {stage}/{name} failed (exit {proc.returncode}):\n" + "\n".join(tail))
    (d / "tune_meta.json").write_text(json.dumps({"wall_seconds": round(wall, 1)}))
    res = load_result(d)
    log(f"  done {stage}/{name}: val_f1 {res['val_macro_f1']:.4f} best epoch {res['best_epoch']}"
        f"/{res['epochs_run']} ({wall:.0f}s)")
    return res


def check_no_test_players(ids):
    test = set(json.loads(SPLITS_JSON.read_text())["test"])
    bad = sorted(set(ids) & test)
    assert not bad, f"Test players must never be used in B4: {bad}"


def within_noise(df, mean_col, std_col):
    best = df.loc[df[mean_col].idxmax()]
    threshold = best[mean_col] - best[std_col]
    return df[mean_col] >= threshold, best, threshold


def baseline_scores(model):
    f1 = []
    for s in SEEDS:
        p = REPO_ROOT / BASELINE_RUNS[model].format(s) / "history.json"
        f1.append(json.loads(p.read_text())["best"]["val_macro_f1"])
    return float(np.mean(f1)), float(np.std(f1, ddof=1))


def write_report(stage, text):
    (RUNS / f"report_stage{stage}.txt").write_text(text + "\n")
    log(text)


# ----------------------------------------------------------------------------
# Stage 1: data options
# ----------------------------------------------------------------------------

STAGE1_GRID = list(itertools.product([True, False], ["none", "per_clip"], [0.0, 0.5], [False, True]))


def stage1_name(model, z, h, m, g, seed):
    return f"{model}_z{int(z)}_{'pc' if h == 'per_clip' else 'hn'}_m{int(m * 10)}_g{int(g)}_s{seed}"


def run_stage1():
    log("=" * 70 + "\nSTAGE 1: data options grid (default arch + training, max 300 epochs)")
    check_no_test_players(json.loads(SPLITS_JSON.read_text())["train"] +
                          json.loads(SPLITS_JSON.read_text())["val"])
    rows = []
    total = len(MODELS) * len(STAGE1_GRID) * len(SEEDS)
    k = 0
    for model in MODELS:
        args = model_args_for(model, DEFAULT_ARCH[model])
        for z, h, m, g in STAGE1_GRID:
            data = {"use_z": z, "handedness": h, "mirror_aug_p": m, "geometric_aug": g}
            res = []
            for seed in SEEDS:
                k += 1
                name = stage1_name(model, z, h, m, g, seed)
                log(f"[stage1 {k}/{total}] {name}")
                res.append(train_run("stage1", name, model, args, data, DEFAULT_TRAIN, seed))
            f1 = [r["val_macro_f1"] for r in res]
            rows.append({"model": model, "use_z": z, "handedness": h, "mirror_aug_p": m,
                         "geometric_aug": g,
                         **{f"f1_seed{s}": v for s, v in zip(SEEDS, f1)},
                         "mean_f1": float(np.mean(f1)), "std_f1": float(np.std(f1, ddof=1)),
                         "mean_acc": float(np.mean([r["val_accuracy"] for r in res])),
                         "mean_best_epoch": float(np.mean([r["best_epoch"] for r in res])),
                         "mean_wall_s": float(np.mean([r["wall_seconds"] or np.nan for r in res])),
                         "n_options_on": int(m > 0) + int(g) + int(h == "per_clip")})
    df = pd.DataFrame(rows)
    choices, report = {}, ["STAGE 1 REPORT"]
    for model in MODELS:
        sub = df[df.model == model].copy()
        mask, best, thr = within_noise(sub, "mean_f1", "std_f1")
        sub["within_noise"] = mask
        cand = sub[mask].sort_values(["n_options_on", "use_z", "mean_f1"], ascending=[True, True, False])
        chosen = cand.iloc[0]
        df.loc[sub.index, "within_noise"] = mask
        df.loc[sub.index, "rank"] = sub.mean_f1.rank(ascending=False, method="first").astype(int)
        df.loc[sub.index, "chosen"] = sub.index == chosen.name
        choices[model] = {"use_z": bool(chosen.use_z), "handedness": str(chosen.handedness),
                          "mirror_aug_p": float(chosen.mirror_aug_p),
                          "geometric_aug": bool(chosen.geometric_aug),
                          "mean_f1": float(chosen.mean_f1), "std_f1": float(chosen.std_f1)}
        report.append(f"\n{model}: best mean {best.mean_f1:.4f} ± {best.std_f1:.4f} -> noise threshold {thr:.4f}; "
                      f"{int(mask.sum())}/16 combos within noise")
        show = sub.sort_values("mean_f1", ascending=False)
        for _, r in show.iterrows():
            report.append(f"  {'*' if r.name == chosen.name else ' '} z={int(r.use_z)} hand={r.handedness:8s} "
                          f"mirror={r.mirror_aug_p:.1f} geo={int(r.geometric_aug)}  "
                          f"val_f1 {r.mean_f1:.4f} ± {r.std_f1:.4f}  epoch {r.mean_best_epoch:5.1f}  "
                          f"{'within noise' if r.within_noise else ''}")
        report.append(f"  chosen (simplest within noise: fewest options on, then use_z False, then highest mean): "
                      f"{ {k: v for k, v in choices[model].items() if k not in ('mean_f1', 'std_f1')} } "
                      f"mean {chosen.mean_f1:.4f}")
        report.append(f"  mean wall time per run: {sub.mean_wall_s.mean():.0f}s")
    RESULTS.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS / "stage1_grid.csv", index=False)
    (RESULTS / "stage1_choice.json").write_text(json.dumps(choices, indent=2))
    write_report(1, "\n".join(report))
    return choices


# ----------------------------------------------------------------------------
# Stage 2: random search
# ----------------------------------------------------------------------------

def count_params(model, model_args, in_coords):
    from models.train import build_model
    return sum(p.numel() for p in build_model(model, {**model_args, "in_coords": in_coords}).parameters()
               if p.requires_grad)


def log_uniform(rng, low, high):
    return float(f"{10 ** rng.uniform(math.log10(low), math.log10(high)):.3g}")


def sample_config(model, rng):
    if model == "cnn1d":
        arch = {"n_blocks": int(rng.choice([2, 3, 4, 5])), "base_channels": int(rng.choice([32, 64, 96, 128])),
                "kernel_size": int(rng.choice([3, 5, 7, 9])), "dropout": round(float(rng.uniform(0.1, 0.5)), 3),
                "pool_every": int(rng.choice([0, 2]))}
        if arch["n_blocks"] <= 2:
            arch["pool_every"] = 0   # with 2 blocks no pooling layer is ever inserted: same model
    else:
        arch = {"n_blocks": int(rng.choice([3, 4, 5, 6])), "base_channels": int(rng.choice([16, 32, 48, 64])),
                "temporal_kernel": int(rng.choice([5, 9])), "dropout": round(float(rng.uniform(0.1, 0.5)), 3),
                "partition": str(rng.choice(["spatial", "uniform"])),
                "edge_importance": bool(rng.choice([True, False]))}
    train = {"lr": log_uniform(rng, 1e-4, 3e-3), "weight_decay": log_uniform(rng, 1e-4, 5e-2),
             "batch_size": int(rng.choice([16, 32, 64])), "label_smoothing": float(rng.choice([0.0, 0.1])),
             "lr_schedule": str(rng.choice(["none", "cosine"])), "patience": int(rng.choice([15, 30]))}
    return arch, train


def stage2_configs(choices):
    path = RESULTS / "stage2_configs.json"
    if path.exists():
        saved = json.loads(path.read_text())
        for model in MODELS:
            if saved[model]["data"] != {k: choices[model][k] for k in ("use_z", "handedness", "mirror_aug_p", "geometric_aug")}:
                stop(f"stage2_configs.json data options for {model} differ from stage-1 choice")
        return saved
    out = {}
    for model in MODELS:
        data = {k: choices[model][k] for k in ("use_z", "handedness", "mirror_aug_p", "geometric_aug")}
        in_coords = 3 if data["use_z"] else 2
        rng = np.random.default_rng(SEARCH_SEEDS[model])
        configs, seen, rejected = [], set(), 0
        arch, train = dict(DEFAULT_ARCH[model]), dict(DEFAULT_TRAIN)
        while len(configs) < N_SEARCH:
            key = json.dumps([arch, train], sort_keys=True)
            args = model_args_for(model, arch)
            params = count_params(model, args, in_coords)
            if params > MAX_PARAMS:
                rejected += 1
            elif key not in seen:
                seen.add(key)
                configs.append({"id": len(configs) + 1, "arch": arch, "model_args": args,
                                "train": train, "num_parameters": params})
            arch, train = sample_config(model, rng)
        out[model] = {"data": data, "sampling_seed": SEARCH_SEEDS[model], "rejected_over_500k": rejected,
                      "configs": configs}
        log(f"stage 2 {model}: sampled {N_SEARCH} configs (seed {SEARCH_SEEDS[model]}), "
            f"{rejected} rejected for > {MAX_PARAMS:,} parameters")
    RESULTS.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2))
    return out


def run_stage2(choices):
    log("=" * 70 + "\nSTAGE 2: random search")
    cfgs = stage2_configs(choices)
    rows = []
    total = len(MODELS) * N_SEARCH * len(SEEDS)
    k = 0
    for model in MODELS:
        data = cfgs[model]["data"]
        for c in cfgs[model]["configs"]:
            res = []
            for seed in SEEDS:
                k += 1
                name = f"{model}_c{c['id']:02d}_s{seed}"
                log(f"[stage2 {k}/{total}] {name}")
                res.append(train_run("stage2", name, model, c["model_args"], data, c["train"], seed))
            f1 = [r["val_macro_f1"] for r in res]
            rows.append({"model": model, "config_id": c["id"], **{f"arch_{a}": v for a, v in c["arch"].items()},
                         "channels": str(c["model_args"]["channels"]), **c["train"],
                         "num_parameters": c["num_parameters"],
                         **{f"f1_seed{s}": v for s, v in zip(SEEDS, f1)},
                         "mean_f1": float(np.mean(f1)), "std_f1": float(np.std(f1, ddof=1)),
                         "mean_acc": float(np.mean([r["val_accuracy"] for r in res])),
                         "mean_best_epoch": float(np.mean([r["best_epoch"] for r in res])),
                         "mean_epochs_run": float(np.mean([r["epochs_run"] for r in res])),
                         "mean_wall_s": float(np.mean([r["wall_seconds"] or np.nan for r in res]))})
    df = pd.DataFrame(rows)
    top, report = {}, ["STAGE 2 REPORT"]
    for model in MODELS:
        sub = df[df.model == model].sort_values(["mean_f1", "std_f1"], ascending=[False, True])
        df.loc[sub.index, "rank"] = range(1, len(sub) + 1)
        base_mean, base_std = baseline_scores(model)
        if (sub.mean_f1 < base_mean).all():
            stop(f"every stage-2 {model} config scores below its original baseline ({base_mean:.4f})")
        top[model] = [int(i) for i in sub.config_id.iloc[:TOP_K]]
        df.loc[sub.index, "top3"] = sub.config_id.isin(top[model]).values
        c1 = sub[sub.config_id == 1].iloc[0]
        report.append(f"\n{model}: original baseline (B2/B3, max 200 ep) {base_mean:.4f} ± {base_std:.4f}; "
                      f"config #1 (defaults + stage-1 data options) {c1.mean_f1:.4f} ± {c1.std_f1:.4f} "
                      f"(rank {int(df.loc[c1.name, 'rank'])}); "
                      f"{int((sub.mean_f1 > base_mean).sum())}/{len(sub)} configs above the original baseline")
        for _, r in sub.head(10).iterrows():
            report.append(f"  {'TOP' if r.config_id in top[model] else '   '} #{int(r.config_id):2d} "
                          f"val_f1 {r.mean_f1:.4f} ± {r.std_f1:.4f}  params {int(r.num_parameters):7,}  "
                          f"ch {r.channels} lr {r.lr:.3g} wd {r.weight_decay:.3g} bs {int(r.batch_size)} "
                          f"ls {r.label_smoothing} sched {r.lr_schedule} pat {int(r.patience)}  "
                          f"best ep {r.mean_best_epoch:.0f}")
        report.append(f"  top {TOP_K} (by mean val macro-F1) -> stage 3: {top[model]}")
    df.to_csv(RESULTS / "stage2_search.csv", index=False)
    (RESULTS / "stage2_top3.json").write_text(json.dumps(top, indent=2))
    write_report(2, "\n".join(report))
    return cfgs, top


# ----------------------------------------------------------------------------
# Stage 3: 5-fold CV by player
# ----------------------------------------------------------------------------

def make_folds():
    splits = json.loads(SPLITS_JSON.read_text())
    pool = sorted(splits["train"] + splits["val"], key=lambda p: int(p[1:]))
    check_no_test_players(pool)
    assert len(pool) == 47, len(pool)
    meta = pd.read_csv(REPO_ROOT / "data" / "metadata.csv")
    skill = meta.drop_duplicates("participant_id").set_index("participant_id").skill_level.to_dict()
    rng = np.random.default_rng(FOLD_SEED)
    folds = [[] for _ in range(N_FOLDS)]
    lefties = list(rng.permutation(OPPOSITE_HANDED))
    for i, p in enumerate(lefties):
        if i < N_FOLDS:
            folds[i].append(str(p))
        else:
            folds[int(rng.integers(N_FOLDS))].append(str(p))
    for level in ("beginner", "expert"):
        rest = [p for p in pool if skill[p] == level and p not in OPPOSITE_HANDED]
        for p in rng.permutation(rest):
            counts = [(sum(skill[q] == level for q in f), len(f), i) for i, f in enumerate(folds)]
            folds[min(counts)[2]].append(str(p))
    folds = [sorted(f, key=lambda p: int(p[1:])) for f in folds]
    flat = [p for f in folds for p in f]
    assert sorted(flat) == sorted(pool) and len(flat) == len(set(flat))
    return folds, skill


def setup_folds():
    folds, skill = make_folds()
    path = RESULTS / "folds.json"
    if path.exists():
        saved = json.loads(path.read_text())["folds"]
        if saved != folds:
            stop("results/b4/folds.json differs from the deterministic fold assignment")
    else:
        RESULTS.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"seed": FOLD_SEED, "n_folds": N_FOLDS,
                                    "opposite_handed": OPPOSITE_HANDED, "folds": folds}, indent=2))
    cache = load_cache()
    clips = pd.Series(cache["participant_ids"]).value_counts().to_dict()
    files = []
    fold_dir = RUNS / "stage3" / "folds"
    fold_dir.mkdir(parents=True, exist_ok=True)
    lines = ["5-fold assignment (seed %d):" % FOLD_SEED]
    for k, f in enumerate(folds):
        train = [p for j, g in enumerate(folds) if j != k for p in g]
        check_no_test_players(train + f)
        assert not set(train) & set(f)
        spec = {"name": f"fold{k}", "train": train, "val": f}
        fp = fold_dir / f"fold{k}.json"
        fp.write_text(json.dumps(spec, indent=2))
        files.append(fp)
        lines.append(f"  fold {k}: {len(f)} players ({sum(skill[p] == 'beginner' for p in f)} beginners, "
                     f"{sum(skill[p] == 'expert' for p in f)} experts), {sum(clips[p] for p in f)} clips, "
                     f"opposite-handed {[p for p in f if p in OPPOSITE_HANDED]}: {f}")
    log("\n".join(lines))
    return folds, files


def run_stage3(cfgs, top):
    log("=" * 70 + "\nSTAGE 3: 5-fold cross-validation by player")
    folds, files = setup_folds()
    per_fold, summary = [], []
    total = len(MODELS) * TOP_K * N_FOLDS * len(SEEDS)
    k = 0
    for model in MODELS:
        data = cfgs[model]["data"]
        by_id = {c["id"]: c for c in cfgs[model]["configs"]}
        for cid in top[model]:
            c = by_id[cid]
            fold_scores, ens_scores, best_epochs = [], [], []
            for f, fp in enumerate(files):
                res = []
                for seed in SEEDS:
                    k += 1
                    name = f"{model}_c{cid:02d}_f{f}_s{seed}"
                    log(f"[stage3 {k}/{total}] {name}")
                    res.append(train_run("stage3", name, model, c["model_args"], data, c["train"], seed, fp))
                outs = [np.load(Path(r["dir"]) / "val_outputs.npz") for r in res]
                for o in outs[1:]:
                    assert (o["video_paths"] == outs[0]["video_paths"]).all()
                assert set(outs[0]["participant_ids"]) == set(folds[f])
                probs = np.mean([o["probs"] for o in outs], axis=0)
                ens = float(f1_score(outs[0]["labels"], probs.argmax(1), labels=list(range(len(CLASS_NAMES))),
                                     average="macro", zero_division=0))
                f1 = [r["val_macro_f1"] for r in res]
                fold_scores.append(float(np.mean(f1)))
                ens_scores.append(ens)
                best_epochs += [r["best_epoch"] for r in res]
                per_fold.append({"model": model, "config_id": cid, "fold": f,
                                 **{f"f1_seed{s}": v for s, v in zip(SEEDS, f1)},
                                 "fold_mean_f1": float(np.mean(f1)), "ensemble_f1": ens,
                                 **{f"best_epoch_seed{s}": r["best_epoch"] for s, r in zip(SEEDS, res)}})
            summary.append({"model": model, "config_id": cid, "num_parameters": c["num_parameters"],
                            "cv_mean_f1": float(np.mean(fold_scores)), "cv_std_f1": float(np.std(fold_scores, ddof=1)),
                            "ensemble_cv_mean_f1": float(np.mean(ens_scores)),
                            "ensemble_cv_std_f1": float(np.std(ens_scores, ddof=1)),
                            "best_epoch_median": float(np.median(best_epochs)),
                            "best_epoch_mean": float(np.mean(best_epochs)),
                            "best_epoch_min": int(min(best_epochs)), "best_epoch_max": int(max(best_epochs)),
                            "b5_epochs": int(round(float(np.median(best_epochs)))),
                            "fold_scores": json.dumps([round(s, 4) for s in fold_scores])})
    pf, sm = pd.DataFrame(per_fold), pd.DataFrame(summary)
    final, report = [], ["STAGE 3 REPORT (5-fold CV by player, 47 train+val players)"]
    for model in MODELS:
        sub = sm[sm.model == model].copy()
        mask, best, thr = within_noise(sub, "cv_mean_f1", "cv_std_f1")
        cand = sub[mask].sort_values(["num_parameters", "cv_mean_f1"], ascending=[True, False])
        chosen = cand.iloc[0]
        sm.loc[sub.index, "within_noise"] = mask
        sm.loc[sub.index, "chosen"] = sub.index == chosen.name
        report.append(f"\n{model}: best CV mean {best.cv_mean_f1:.4f} ± {best.cv_std_f1:.4f} -> "
                      f"noise threshold {thr:.4f}")
        for _, r in sub.sort_values("cv_mean_f1", ascending=False).iterrows():
            report.append(f"  {'*' if r.name == chosen.name else ' '} #{int(r.config_id):2d} params {int(r.num_parameters):7,} "
                          f"CV {r.cv_mean_f1:.4f} ± {r.cv_std_f1:.4f} folds {r.fold_scores}  "
                          f"ensemble {r.ensemble_cv_mean_f1:.4f}  best epochs median {r.best_epoch_median:.0f} "
                          f"(mean {r.best_epoch_mean:.1f}, range {r.best_epoch_min}-{r.best_epoch_max})"
                          f"{'  within noise' if mask[r.name] else ''}")
        report.append(f"  chosen (simplest within noise = fewest parameters): #{int(chosen.config_id)}; "
                      f"B5 epochs = {int(chosen.b5_epochs)}")
        c = {cc["id"]: cc for cc in cfgs[model]["configs"]}[int(chosen.config_id)]
        s2 = pd.read_csv(RESULTS / "stage2_search.csv")
        s2r = s2[(s2.model == model) & (s2.config_id == int(chosen.config_id))].iloc[0]
        final.append({"model": model, "config_id": int(chosen.config_id), "model_args": c["model_args"],
                      "arch": c["arch"], "data": cfgs[model]["data"], "train": c["train"],
                      "max_epochs": MAX_EPOCHS, "num_parameters": int(chosen.num_parameters),
                      "stage2_val_mean_f1": float(s2r.mean_f1), "stage2_val_std_f1": float(s2r.std_f1),
                      "cv_mean_f1": float(chosen.cv_mean_f1), "cv_std_f1": float(chosen.cv_std_f1),
                      "ensemble_cv_mean_f1": float(chosen.ensemble_cv_mean_f1),
                      "ensemble_cv_std_f1": float(chosen.ensemble_cv_std_f1),
                      "b5_epochs": int(chosen.b5_epochs), "best_epoch_mean": float(chosen.best_epoch_mean),
                      "best_epoch_min": int(chosen.best_epoch_min), "best_epoch_max": int(chosen.best_epoch_max)})
    pf.to_csv(RESULTS / "stage3_cv_per_fold.csv", index=False)
    sm.to_csv(RESULTS / "stage3_cv_summary.csv", index=False)
    (RESULTS / "final_configs.json").write_text(json.dumps(final, indent=2))
    flat = [{**{k: v for k, v in f.items() if k not in ("model_args", "arch", "data", "train")},
             "model_args": json.dumps(f["model_args"]), **{f"data_{k}": v for k, v in f["data"].items()},
             **{f"train_{k}": v for k, v in f["train"].items()}} for f in final]
    pd.DataFrame(flat).to_csv(RESULTS / "final_configs.csv", index=False)
    write_report(3, "\n".join(report))
    return final


def final_summary(final):
    lines = ["FINAL B4 SUMMARY (validation / cross-validation only; test split never used)",
             f"  Random Forest (val, trained on train only)          macro-F1 {RF_VAL_F1:.3f}"]
    for model in MODELS:
        m, s = baseline_scores(model)
        lines.append(f"  {model:5s} original baseline (B2/B3, val, 3 seeds)   macro-F1 {m:.4f} ± {s:.4f}")
    for f in final:
        lines.append(f"  {f['model']:5s} tuned #{f['config_id']} ({f['num_parameters']:,} params): "
                     f"stage-2 val {f['stage2_val_mean_f1']:.4f} ± {f['stage2_val_std_f1']:.4f}; "
                     f"5-fold CV single model {f['cv_mean_f1']:.4f} ± {f['cv_std_f1']:.4f}, "
                     f"3-seed ensemble {f['ensemble_cv_mean_f1']:.4f} ± {f['ensemble_cv_std_f1']:.4f}; "
                     f"B5 epochs {f['b5_epochs']} (best-epoch mean {f['best_epoch_mean']:.1f}, "
                     f"range {f['best_epoch_min']}-{f['best_epoch_max']})")
    lines.append("  NOTE: these CV scores are for model selection only. The candidates were chosen using "
                 "players from the same pool, so the scores are somewhat optimistic and are not an "
                 "independent estimate of generalization. Only the B5 test result is. No overall winner "
                 "is declared here; that is B5.")
    text = "\n".join(lines)
    (RUNS / "report_final.txt").write_text(text + "\n")
    log("=" * 70 + "\n" + text)


def main():
    parser = argparse.ArgumentParser(description="B4 tuning driver")
    parser.add_argument("--stages", nargs="+", type=int, default=[1, 2, 3])
    args = parser.parse_args()
    log(f"tune.py start: stages {args.stages}, device {DEVICE}, max_epochs {MAX_EPOCHS}")
    choices = run_stage1() if 1 in args.stages else json.loads((RESULTS / "stage1_choice.json").read_text())
    if 2 in args.stages:
        cfgs, top = run_stage2(choices)
    elif 3 in args.stages:
        cfgs = json.loads((RESULTS / "stage2_configs.json").read_text())
        top = {k: v for k, v in json.loads((RESULTS / "stage2_top3.json").read_text()).items()}
    if 3 in args.stages:
        final = run_stage3(cfgs, top)
        final_summary(final)
    log("tune.py finished")


if __name__ == "__main__":
    main()

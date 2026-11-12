# Streams experiment (hala-trial branch) – bone and motion input streams
"""
Does adding bone and motion streams improve the B4 final models?

Same 5-fold CV by player as B4 stage 3 (results/b4/folds.json, seeds 42/43/44,
early stopping on the held-out fold). Only the input changes; every
hyperparameter comes unchanged from results/b4/final_configs.json.
The THETIS test players are never used: every fold is asserted test-free and
no test Dataset is ever built here.

Variants per model (J = the B4 stage 3 runs, reused):
    early fusion (one model, stacked channels): JB, JM, JBM
    single-stream models for late fusion:       B, M
    late fusion (no training; mean softmax per fold and seed, matched by video path):
                                                 late_JB, late_JBM

    python -m models.streams_cv check        # parent table + symmetry + layout checks
    python -m models.streams_cv rule         # write results/streams/decision_rule.json
    python -m models.streams_cv regress      # cnn1d_baseline_seed42 vs runs/b2 (bit-for-bit)
    python -m models.streams_cv repro        # 1 stage 3 fold-seed per model vs runs/b4 (bit-for-bit)
    python -m models.streams_cv status
    python -m models.streams_cv run          # resumable; skips finished runs (used by session.sh)
    python -m models.streams_cv summarize    # CSVs + report + decision in results/streams/

Outputs: runs/streams/ (git-ignored) and results/streams/.
"""

import argparse
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

from models.dataset import (BONE_MIDPOINT_PARENTS, BONE_PARENT_IDS, CLASS_NAMES, JOINT_IDS,
                            NUM_CLASSES, REPO_ROOT, SPLITS_JSON, apply_streams, bone_stream,
                            build_participant_datasets, load_cache, mirror, motion_stream,
                            preprocess_clip)

RUNS = REPO_ROOT / "runs" / "streams"
RESULTS = REPO_ROOT / "results" / "streams"
B4_RESULTS = REPO_ROOT / "results" / "b4"
B4_STAGE3 = REPO_ROOT / "runs" / "b4" / "stage3"
B2_BASELINE = REPO_ROOT / "runs" / "b2" / "cnn1d_baseline_seed42_clean"
LOG_FILE = RUNS / "driver.log"

MODELS = ("cnn1d", "stgcn")
EXPECTED_CONFIG_IDS = {"cnn1d": 51, "stgcn": 42}
SEEDS = (42, 43, 44)
N_FOLDS = 5
MAX_EPOCHS = 300
DEVICE = "mps"

VARIANTS = {            # trained variants, in run order
    "JB": ("joint", "bone"),
    "JM": ("joint", "motion"),
    "JBM": ("joint", "bone", "motion"),
    "B": ("bone",),
    "M": ("motion",),
}
LATE = {"late_JB": ("J", "B"), "late_JBM": ("J", "B", "M")}
REPRO_RUNS = {"cnn1d": "cnn1d_c51_f0_s42", "stgcn": "stgcn_c42_f0_s42"}

# Decision rule: simplicity order (lower = simpler). B and M are reported only.
SIMPLICITY = {"J": 0, "JB": 1, "JM": 1, "JBM": 2, "late_JB": 3, "late_JBM": 4}
REPORT_ONLY = ("B", "M")
SERVES = ("Service flat", "Service kick", "Service slice")
SLICE_VOLLEY = ("Backhand slice", "Forehand slice", "Backhand volley", "Forehand volley")

MP_NAMES = {0: "nose", 11: "left_shoulder", 12: "right_shoulder", 13: "left_elbow",
            14: "right_elbow", 15: "left_wrist", 16: "right_wrist", 17: "left_pinky",
            18: "right_pinky", 19: "left_index", 20: "right_index", 21: "left_thumb",
            22: "right_thumb", 23: "left_hip", 24: "right_hip", 25: "left_knee",
            26: "right_knee", 27: "left_ankle", 28: "right_ankle", 29: "left_heel",
            30: "right_heel", 31: "left_foot_index", 32: "right_foot_index"}


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------

def log(msg=""):
    RUNS.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(LOG_FILE, "a") as f:
        for line in (str(msg).splitlines() or [""]):
            f.write(f"[{stamp}] {line}\n")
    print(msg, flush=True)


def test_players():
    return set(json.loads(SPLITS_JSON.read_text())["test"])


def assert_no_test_players(ids, where):
    bad = sorted(set(ids) & test_players())
    assert not bad, f"Test players must never be used in the streams experiment ({where}): {bad}"


def final_configs():
    cfgs = {c["model"]: c for c in json.loads((B4_RESULTS / "final_configs.json").read_text())}
    for m in MODELS:
        assert cfgs[m]["config_id"] == EXPECTED_CONFIG_IDS[m], (m, cfgs[m]["config_id"])
    return cfgs


def fold_files():
    """Write runs/streams/folds/fold{k}.json exactly as B4 stage 3 did; assert they
    equal B4's files and contain no test player."""
    folds = json.loads((B4_RESULTS / "folds.json").read_text())["folds"]
    assert len(folds) == N_FOLDS
    out = RUNS / "folds"
    out.mkdir(parents=True, exist_ok=True)
    files = []
    for k, f in enumerate(folds):
        train = [p for j, g in enumerate(folds) if j != k for p in g]
        assert_no_test_players(train + f, f"fold {k}")
        assert not set(train) & set(f)
        spec = {"name": f"fold{k}", "train": train, "val": f}
        b4 = json.loads((B4_STAGE3 / "folds" / f"fold{k}.json").read_text())
        assert b4 == spec, f"fold {k} differs from runs/b4/stage3/folds/fold{k}.json"
        fp = out / f"fold{k}.json"
        fp.write_text(json.dumps(spec, indent=2))
        files.append(fp)
    all_ids = [p for f in folds for p in f]
    assert len(all_ids) == len(set(all_ids)) == 47
    assert_no_test_players(all_ids, "folds.json")
    return files, folds


def run_name(model, variant, fold, seed):
    cid = EXPECTED_CONFIG_IDS[model]
    if variant == "J":
        return f"{model}_c{cid:02d}_f{fold}_s{seed}"
    return f"{model}_c{cid:02d}_{variant}_f{fold}_s{seed}"


def run_dir(model, variant, fold, seed):
    if variant == "J":
        return B4_STAGE3 / run_name(model, "J", fold, seed)
    return RUNS / "runs" / run_name(model, variant, fold, seed)


def is_done(d):
    return all((d / f).exists() for f in ("history.json", "best.pt", "val_outputs.npz"))


def wall_of(d):
    for name in ("meta.json", "tune_meta.json"):
        p = d / name
        if p.exists():
            return float(json.loads(p.read_text())["wall_seconds"])
    return None


def train_cmd(model, cfg, seed, out_dir, name, participants_file, streams=None):
    """Same command as models.tune.train_run() for stage 3, plus --streams if given."""
    data, train = cfg["data"], cfg["train"]
    cmd = [sys.executable, "-m", "models.train", "train", "--model", model,
           "--model-args", json.dumps(cfg["model_args"]), "--seed", str(seed), "--device", DEVICE,
           "--out-dir", str(out_dir), "--run-name", name, "--max-epochs", str(MAX_EPOCHS),
           "--use-z" if data["use_z"] else "--no-use-z", "--handedness", data["handedness"],
           "--mirror-aug-p", repr(float(data["mirror_aug_p"])),
           "--lr", repr(float(train["lr"])), "--weight-decay", repr(float(train["weight_decay"])),
           "--batch-size", str(train["batch_size"]),
           "--label-smoothing", repr(float(train["label_smoothing"])),
           "--lr-schedule", train["lr_schedule"], "--patience", str(train["patience"])]
    if data["geometric_aug"]:
        cmd.append("--geometric-aug")
    cmd += ["--participants-file", str(participants_file)]
    if streams is not None:
        cmd += ["--streams", *streams]
    assert cfg["max_epochs"] == MAX_EPOCHS
    return cmd


def execute(cmd, out_dir, name):
    d = Path(out_dir) / name
    if d.exists():
        shutil.rmtree(d)
    (Path(out_dir) / "logs").mkdir(parents=True, exist_ok=True)
    logf = Path(out_dir) / "logs" / f"{name}.log"
    t0 = time.time()
    with open(logf, "w") as f:
        proc = subprocess.run(cmd, cwd=REPO_ROOT, stdout=f, stderr=subprocess.STDOUT)
    wall = time.time() - t0
    if proc.returncode != 0 or not is_done(d):
        tail = "\n".join(logf.read_text().splitlines()[-15:])
        raise SystemExit(f"STOPPED: run {name} failed (exit {proc.returncode}):\n{tail}")
    (d / "meta.json").write_text(json.dumps({"wall_seconds": round(wall, 1), "written_by": "streams_cv"}))
    return d, wall


def git_state():
    def run(*cmd):
        return subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()
    return run("git", "rev-parse", "HEAD"), bool(run("git", "status", "--porcelain", "--untracked-files=no"))


# ----------------------------------------------------------------------------
# Bit-for-bit comparison of two runs
# ----------------------------------------------------------------------------

def compare_runs(new, old, ckpt="best.pt"):
    """Weights, best epoch/metrics, every history value except timings, val outputs,
    and the model/data/training config. Returns (identical, list of differences)."""
    new, old = Path(new), Path(old)
    diffs = []
    a = torch.load(new / ckpt, map_location="cpu")
    b = torch.load(old / ckpt, map_location="cpu")
    if set(a["state_dict"]) != set(b["state_dict"]):
        diffs.append("state_dict keys differ")
    else:
        bad = [k for k in a["state_dict"] if not torch.equal(a["state_dict"][k], b["state_dict"][k])]
        if bad:
            diffs.append(f"weights differ in {len(bad)} tensors, e.g. {bad[:3]}")
    ca, cb = a["config"], b["config"]
    for key in ("model", "model_config", "num_parameters", "seed", "device", "class_names", "best",
                "epochs_run"):
        if ca.get(key) != cb.get(key):
            diffs.append(f"config[{key!r}] differs: {ca.get(key)} vs {cb.get(key)}")
    # Keys added to train.py after B2 (B4 augmentation, lr schedule); an older checkpoint
    # may lack them. Accepted only when the new run has them at their default value.
    later_defaults = {"data": {"scale_aug": False, "rotate_aug": False, "time_jitter_aug": False},
                      "training": {"lr_schedule": {"type": "none"}}}
    for key in ("data", "training"):
        common = set(ca[key]) & set(cb[key])
        only_old = set(cb[key]) - set(ca[key])
        only_new = set(ca[key]) - set(cb[key])
        bad_new = [k for k in only_new
                   if k not in later_defaults[key] or ca[key][k] != later_defaults[key][k]]
        if only_old or bad_new:
            diffs.append(f"config[{key!r}] key sets differ: {sorted(only_old | set(bad_new))}")
        elif only_new:
            print(f"  note: config[{key!r}] has later keys at default values: "
                  f"{ {k: ca[key][k] for k in sorted(only_new)} }")
        for k in common:
            if ca[key][k] != cb[key][k]:
                diffs.append(f"config[{key!r}][{k!r}] differs: {ca[key][k]} vs {cb[key][k]}")
    ha = json.loads((new / "history.json").read_text())
    hb = json.loads((old / "history.json").read_text())
    if ha["best"] != hb["best"]:
        diffs.append(f"history best differs: {ha['best']} vs {hb['best']}")
    strip = lambda rows: [{k: v for k, v in r.items() if k != "seconds"} for r in rows]  # noqa: E731
    if strip(ha["history"]) != strip(hb["history"]):
        n = sum(x != y for x, y in zip(strip(ha["history"]), strip(hb["history"])))
        diffs.append(f"history differs ({len(ha['history'])} vs {len(hb['history'])} epochs, "
                     f"{n} differing rows)")
    if (old / "val_outputs.npz").exists():
        va, vb = np.load(new / "val_outputs.npz"), np.load(old / "val_outputs.npz")
        for k in vb.files:
            if not np.array_equal(va[k], vb[k]):
                diffs.append(f"val_outputs[{k!r}] differs")
    info = (f"best epoch {ca['best']['epoch']}/{ca['epochs_run']}, val_f1 {ca['best']['val_macro_f1']:.6f} "
            f"(saved {cb['best']['val_macro_f1']:.6f}); new commit {ca['git_commit'][:7]} "
            f"dirty={ca['git_dirty']}, saved commit {cb['git_commit'][:7]} dirty={cb['git_dirty']}")
    return not diffs, diffs, info


# ----------------------------------------------------------------------------
# check: parent table, symmetry, stream/augmentation order, model layout
# ----------------------------------------------------------------------------

def swap_id(jid):
    if jid == 0:
        return 0
    return jid + 1 if jid % 2 == 1 else jid - 1


def check():
    from models import cnn1d, stgcn
    from models.stgcn import hop_distance_to_hips, neighbours

    ok = True
    print("== bone parent table (derived from the saved 28-edge skeleton of stgcn_c42_f0_s42)")
    ck = torch.load(B4_STAGE3 / REPRO_RUNS["stgcn"] / "best.pt", map_location="cpu")
    edges = ck["config"]["model_config"]["edges"]
    assert len(edges) == 28, len(edges)
    d, nb = hop_distance_to_hips(edges), neighbours(edges)
    derived, special = {}, {}
    for i, jid in enumerate(JOINT_IDS):
        closer = sorted(JOINT_IDS[j] for j in nb[i] if d[j] < d[i])
        if len(closer) == 1:
            derived[jid] = closer[0]
        else:
            special[jid] = closer      # nose: two shoulders; hips: none (d = 0)
    print(f"  joints with a unique closer neighbour: {len(derived)}; special: "
          f"{ {k: v for k, v in special.items()} }")
    match = derived == BONE_PARENT_IDS and set(special) == set(BONE_MIDPOINT_PARENTS) \
        and sorted(special[0]) == [11, 12] and special[23] == [] and special[24] == []
    print(f"  derived table == models.dataset.BONE_PARENT_IDS (+ nose/hip midpoints): {match}")
    ok &= match
    print(f"  {'ID':>3} {'joint':17s} d  parent")
    for i, jid in enumerate(JOINT_IDS):
        if jid in BONE_PARENT_IDS:
            p = BONE_PARENT_IDS[jid]
            par = f"{p:>2} {MP_NAMES[p]}"
        else:
            a, b = BONE_MIDPOINT_PARENTS[jid]
            par = f"midpoint of {a} {MP_NAMES[a]} and {b} {MP_NAMES[b]}"
        print(f"  {jid:>3} {MP_NAMES[jid]:17s} {d[i]}  {par}")

    print("\n== parent table left/right symmetry: parent(swap(j)) == swap(parent(j))")
    sym = True
    for jid in JOINT_IDS:
        s = swap_id(jid)
        if jid in BONE_PARENT_IDS:
            good = s in BONE_PARENT_IDS and BONE_PARENT_IDS[s] == swap_id(BONE_PARENT_IDS[jid])
        else:
            good = s in BONE_MIDPOINT_PARENTS and \
                set(BONE_MIDPOINT_PARENTS[s]) == {swap_id(p) for p in BONE_MIDPOINT_PARENTS[jid]}
        if not good:
            print(f"  FAIL: joint {jid}")
        sym &= good
    print(f"  all 23 joints (nose and hips included): {sym}")
    ok &= sym

    cache = load_cache()
    tp = test_players()
    idx = [i for i, p in enumerate(cache["participant_ids"]) if p not in tp]
    assert_no_test_players([cache["participant_ids"][i] for i in idx], "symmetry check")

    print("\n== bone/motion vs plain per-joint / per-frame loops (all CV clips, use_z=True)")
    pos = {jid: i for i, jid in enumerate(JOINT_IDS)}
    loop_ok = True
    for i in idx:
        x, _ = preprocess_clip(cache["sequences"][i], use_z=True)
        ref = np.zeros_like(x)
        for jid in JOINT_IDS:
            if jid in BONE_PARENT_IDS:
                ref[:, pos[jid]] = x[:, pos[jid]] - x[:, pos[BONE_PARENT_IDS[jid]]]
            else:
                a, b = BONE_MIDPOINT_PARENTS[jid]
                ref[:, pos[jid]] = x[:, pos[jid]] - np.float32(0.5) * (x[:, pos[a]] + x[:, pos[b]])
        mref = np.zeros_like(x)
        for t in range(len(x) - 1):
            mref[t] = x[t + 1] - x[t]
        loop_ok &= np.array_equal(bone_stream(x), ref) and np.array_equal(motion_stream(x), mref)
    print(f"  {len(idx)} clips identical to the loop versions: {loop_ok}")
    ok &= loop_ok

    print("\n== per-clip mirror equivariance (all clips of the 47 CV players; test players excluded)")
    setups = {"cnn1d (use_z=False, per_clip)": dict(use_z=False, handedness="per_clip"),
              "stgcn (use_z=True, per_clip)": dict(use_z=True, handedness="per_clip"),
              "raw (use_z=True, none)": dict(use_z=True, handedness="none")}
    for label, kw in setups.items():
        nb_fail = nm_fail = 0
        for i in idx:
            x, _ = preprocess_clip(cache["sequences"][i], **kw)
            mx = mirror(x)
            nb_fail += not np.array_equal(bone_stream(mx), mirror(bone_stream(x)))
            nm_fail += not np.array_equal(motion_stream(mx), mirror(motion_stream(x)))
        print(f"  {label}: {len(idx)} clips; bone(mirror(x)) == mirror(bone(x)) fails: {nb_fail}; "
              f"motion(mirror(x)) == mirror(motion(x)) fails: {nm_fail}")
        ok &= nb_fail == 0 and nm_fail == 0

    print("\n== streams are computed after augmentation (fold 0 datasets, same seed)")
    files, folds = fold_files()
    cfgs = final_configs()
    spec = json.loads(files[0].read_text())
    for m in MODELS:
        data = cfgs[m]["data"]
        kw = dict(use_z=data["use_z"], handedness=data["handedness"], mirror_aug_p=data["mirror_aug_p"],
                  scale_aug=data["geometric_aug"], rotate_aug=data["geometric_aug"],
                  time_jitter_aug=data["geometric_aug"], seed=42)
        tr_j, va_j = build_participant_datasets(spec["train"], spec["val"], **kw)
        tr_s, va_s = build_participant_datasets(spec["train"], spec["val"],
                                                streams=("joint", "bone", "motion"), **kw)
        assert_no_test_players(tr_s.participant_ids + va_s.participant_ids, "dataset check")
        c = tr_j.x.shape[-1]
        good = True
        for ds_j, ds_s, n in ((tr_j, tr_s, 64), (va_j, va_s, 32)):
            for i in range(n):
                xj, yj = ds_j[i]
                xs, ys = ds_s[i]
                xj = xj.numpy()
                good &= xs.shape == (64, 23, 3 * c) and int(yj) == int(ys)
                good &= np.array_equal(xs[..., :c].numpy(), xj)
                good &= np.array_equal(xs[..., c:2 * c].numpy(), bone_stream(xj))
                good &= np.array_equal(xs[..., 2 * c:].numpy(), motion_stream(xj))
        aug_differs = not np.array_equal(tr_j[0][0].numpy(), tr_j.x[0])
        print(f"  {m}: C={c}, J+B+M item shape {tuple(tr_s[0][0].shape)}, num_channels {tr_s.num_channels}; "
              f"stream parts == streams of the augmented joint item (64 train + 32 val items): {good}; "
              f"train item differs from un-augmented input (augmentation active): {aug_differs}")
        ok &= good
        same = all(np.array_equal(apply_streams(x, ("joint",)), x) for x in va_j.x[:20])
        ok &= same

    print("\n== model layout self-checks and forward pass for C = 2, 3, 4, 6, 9")
    for c in (2, 3, 4, 6, 9):
        res = []
        for m, mod in (("cnn1d", cnn1d), ("stgcn", stgcn)):
            mod.check_layout(c)
            args = {**cfgs[m]["model_args"], "in_coords": c}
            if m == "stgcn":
                args["edges"] = edges
            net = (cnn1d.build_cnn1d if m == "cnn1d" else stgcn.build_stgcn)(**args).eval()
            with torch.no_grad():
                out = net(torch.randn(2, 64, 23, c))
            assert out.shape == (2, NUM_CLASSES)
            res.append(f"{m} layout OK, params {sum(p.numel() for p in net.parameters()):,}")
        print(f"  C={c}: " + "; ".join(res))

    print("\n== test players: none in any fold:", True)
    print("\nALL CHECKS PASSED" if ok else "\nCHECKS FAILED")
    return ok


# ----------------------------------------------------------------------------
# Decision rule (written before any run)
# ----------------------------------------------------------------------------

DECISION_RULE = {
    "experiment": "bone and motion input streams on the B4 final models (cnn1d #51, stgcn #42)",
    "fixed_before_any_run": True,
    "protocol": "B4 stage 3 5-fold CV by player (results/b4/folds.json), seeds 42/43/44, early stopping "
                "on the held-out fold, every hyperparameter from results/b4/final_configs.json; "
                "test players never used",
    "score": "mean over the 5 folds of the fold's 3-seed mean macro-F1 (12 fixed labels, zero_division=0); "
             "spread = sample std (ddof=1) over the 5 fold scores",
    "candidates": ["J", "JB", "JM", "JBM", "late_JB", "late_JBM"],
    "report_only": {"B": "bone-only model; reported, cannot be adopted",
                    "M": "motion-only model; reported, cannot be adopted"},
    "late_fusion": "per fold and seed, mean of the softmax probabilities of the component models, "
                   "matched by video path",
    "rule": [
        "Per model, among the candidates take the one with the best CV mean (best).",
        "A candidate is within noise if its CV mean >= best mean - sample std of best's 5 fold scores.",
        "Among the candidates within noise, pick the simplest, in this order: "
        "J; then single early fusion (JB or JM); then J+B+M early (JBM); then late fusion, "
        "with late_JB simpler than late_JBM.",
        "Ties within the same step (JB vs JM) go to the higher CV mean.",
        "A variant is adopted only if it is the one picked; otherwise J stays.",
    ],
    "simplicity_order": SIMPLICITY,
}


def write_rule():
    RESULTS.mkdir(parents=True, exist_ok=True)
    p = RESULTS / "decision_rule.json"
    text = json.dumps(DECISION_RULE, indent=2) + "\n"
    if p.exists() and p.read_text() != text:
        raise SystemExit(f"{p} exists with different content; refusing to overwrite")
    p.write_text(text)
    print(text)


def apply_rule(summary):
    """summary: {variant: {"cv_mean_f1", "cv_std_f1", ...}}. Returns decision dict."""
    cands = {v: summary[v] for v in DECISION_RULE["candidates"]}
    best = max(cands, key=lambda v: cands[v]["cv_mean_f1"])
    thr = cands[best]["cv_mean_f1"] - cands[best]["cv_std_f1"]
    within = [v for v in cands if cands[v]["cv_mean_f1"] >= thr]
    picked = sorted(within, key=lambda v: (SIMPLICITY[v], -cands[v]["cv_mean_f1"]))[0]
    return {"best": best, "threshold": thr, "within_noise": within, "picked": picked,
            "adopted": picked if picked != "J" else None,
            "result": "J stays" if picked == "J" else f"adopt {picked}"}


# ----------------------------------------------------------------------------
# Regression / reproducibility runs
# ----------------------------------------------------------------------------

def regress():
    out = RUNS / "checks"
    name = "cnn1d_baseline_seed42"
    cmd = [sys.executable, "-m", "models.train", "train", "--model", "cnn1d", "--seed", "42",
           "--out-dir", str(out), "--run-name", name]
    d = out / name
    if d.exists():
        shutil.rmtree(d)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    with open(out / "logs" / f"{name}.log", "w") as f:
        rc = subprocess.run(cmd, cwd=REPO_ROOT, stdout=f, stderr=subprocess.STDOUT).returncode
    if rc != 0:
        raise SystemExit(f"regression run failed (exit {rc})")
    same, diffs, info = compare_runs(d, B2_BASELINE)
    print(f"cnn1d_baseline_seed42 (default settings) vs {B2_BASELINE.relative_to(REPO_ROOT)}: "
          f"{'IDENTICAL' if same else 'DIFFERENT'}\n  {info}")
    for x in diffs:
        print("  -", x)
    return same


def repro():
    commit, dirty = git_state()
    if dirty:
        raise SystemExit("repro: tracked files are modified; commit first (runs must record dirty=False)")
    files, _ = fold_files()
    cfgs = final_configs()
    out = RUNS / "repro"
    results = {}
    for m, name in REPRO_RUNS.items():
        fold = int(name.split("_f")[1][0])
        seed = int(name.split("_s")[-1])
        cmd = train_cmd(m, cfgs[m], seed, out, name, files[fold])
        log(f"[repro] {name}")
        d, wall = execute(cmd, out, name)
        same, diffs, info = compare_runs(d, B4_STAGE3 / name)
        log(f"  {name} vs runs/b4/stage3/{name}: {'IDENTICAL' if same else 'DIFFERENT'} ({wall:.0f}s)\n  {info}")
        for x in diffs:
            log(f"  - {x}")
        results[name] = {"identical": same, "differences": diffs, "wall_seconds": round(wall, 1),
                         "commit": commit}
    (out / "result.json").write_text(json.dumps(results, indent=2))
    return all(r["identical"] for r in results.values())


# ----------------------------------------------------------------------------
# Main experiment
# ----------------------------------------------------------------------------

def planned():
    return [(m, v, f, s) for m in MODELS for v in VARIANTS for f in range(N_FOLDS) for s in SEEDS]


def status():
    plan = planned()
    done = [p for p in plan if is_done(run_dir(*p))]
    nxt = next((run_name(*p) for p in plan if not is_done(run_dir(*p))), "(none: all runs done)")
    print(f"streams: {len(done)}/{len(plan)} runs done; next run: {nxt}")
    for m in MODELS:
        dm = [p for p in done if p[0] == m]
        walls = [wall_of(run_dir(*p)) for p in dm]
        walls = [w for w in walls if w is not None]
        left = sum(1 for p in plan if p[0] == m) - len(dm)
        if walls:
            mw, src = float(np.mean(walls)), f"mean of {len(walls)} finished runs"
        else:
            j = [wall_of(run_dir(m, "J", f, s)) for f in range(N_FOLDS) for s in SEEDS]
            mw, src = float(np.mean([w for w in j if w is not None])), "B4 stage 3 J runs"
        print(f"  {m}: {len(dm)}/{len(dm) + left} done, {left} left x {mw:.0f}s ({src}) = "
              f"{left * mw / 3600:.2f} h")


def run():
    commit, dirty = git_state()
    if dirty:
        raise SystemExit("STOPPED: tracked files are modified; runs must record dirty=False")
    rep = RUNS / "repro" / "result.json"
    if not rep.exists() or not all(r["identical"] for r in json.loads(rep.read_text()).values()):
        raise SystemExit("STOPPED: reproducibility runs missing or not identical")
    files, _ = fold_files()
    cfgs = final_configs()
    plan = planned()
    log("=" * 70 + f"\nSTREAMS run loop at {commit[:7]}: "
        f"{sum(is_done(run_dir(*p)) for p in plan)}/{len(plan)} done")
    for k, (m, v, f, s) in enumerate(plan, 1):
        d = run_dir(m, v, f, s)
        if is_done(d):
            continue
        name = run_name(m, v, f, s)
        log(f"[streams {k}/{len(plan)}] {name}")
        cmd = train_cmd(m, cfgs[m], s, d.parent, name, files[f], streams=VARIANTS[v])
        d, wall = execute(cmd, d.parent, name)
        c = json.loads((d / "config.json").read_text())
        assert c["data"]["streams"] == list(VARIANTS[v])
        assert c["git_commit"] == commit and c["git_dirty"] is False
        assert_no_test_players(c["data"]["participants"]["train"] + c["data"]["participants"]["val"], name)
        h = json.loads((d / "history.json").read_text())
        log(f"  done {name}: val_f1 {h['best']['val_macro_f1']:.4f} best epoch {h['best']['epoch']}"
            f"/{len(h['history'])} ({wall:.0f}s)")
    log("streams run loop finished: all runs done")


def finalize(name, start_epoch, end_epoch):
    """meta.json for a run that finished after the driver was stopped by session.sh."""
    d = RUNS / "runs" / name
    wall = round(float(end_epoch) - float(start_epoch), 1)
    if not is_done(d):
        print(f"run {name}: NOT complete after its process ended")
        return 1
    if not (d / "meta.json").exists():
        (d / "meta.json").write_text(json.dumps({"wall_seconds": wall, "written_by": "session.sh"}))
    h = json.loads((d / "history.json").read_text())
    c = json.loads((d / "config.json").read_text())
    print(f"run {name}: complete -- val_f1 {h['best']['val_macro_f1']:.4f}, best epoch {h['best']['epoch']}"
          f"/{len(h['history'])}, wall {wall:.0f}s, commit {c['git_commit'][:7]} dirty={c['git_dirty']}")
    return 0


# ----------------------------------------------------------------------------
# Summary
# ----------------------------------------------------------------------------

def load_outputs(d):
    o = np.load(d / "val_outputs.npz")
    return {"probs": o["probs"].astype(np.float64), "labels": o["labels"],
            "paths": [str(p) for p in o["video_paths"]], "pids": [str(p) for p in o["participant_ids"]]}


def align(ref, other):
    """Reorder `other` to ref's video-path order (late fusion is matched by path, not order)."""
    pos = {p: i for i, p in enumerate(other["paths"])}
    assert len(pos) == len(other["paths"]) and set(pos) == set(ref["paths"]), "video paths differ"
    idx = np.array([pos[p] for p in ref["paths"]])
    assert np.array_equal(other["labels"][idx], ref["labels"]), "labels differ for the same video"
    return other["probs"][idx]


def macro_f1(labels, probs):
    return float(f1_score(labels, probs.argmax(1), labels=list(range(NUM_CLASSES)),
                          average="macro", zero_division=0))


def per_class_f1(labels, probs):
    return f1_score(labels, probs.argmax(1), labels=list(range(NUM_CLASSES)), average=None,
                    zero_division=0)


def summarize():
    _, folds = fold_files()
    cfgs = final_configs()
    RESULTS.mkdir(parents=True, exist_ok=True)
    per_fold_rows, summary_rows, class_rows, report, decisions = [], [], [], [], {}
    all_variants = ["J", *VARIANTS, *LATE]
    for m in MODELS:
        components = ["J", *VARIANTS]
        missing = [run_name(m, v, f, s) for v in components for f in range(N_FOLDS) for s in SEEDS
                   if not is_done(run_dir(m, v, f, s))]
        if missing:
            print(f"{m}: {len(missing)} runs not finished (e.g. {missing[:3]}); skipping summary")
            continue
        outs, meta = {}, {}
        for v in components:
            for f in range(N_FOLDS):
                for s in SEEDS:
                    d = run_dir(m, v, f, s)
                    o = load_outputs(d)
                    assert set(o["pids"]) == set(folds[f]), (d, "val players != fold")
                    assert_no_test_players(o["pids"], str(d))
                    h = json.loads((d / "history.json").read_text())
                    c = json.loads((d / "config.json").read_text())
                    f1 = macro_f1(o["labels"], o["probs"])
                    assert abs(f1 - h["best"]["val_macro_f1"]) < 1e-12, (d, f1, h["best"]["val_macro_f1"])
                    outs[v, f, s] = o
                    meta[v, f, s] = {"params": c["num_parameters"], "wall": wall_of(d),
                                     "best_epoch": h["best"]["epoch"], "epochs_run": len(h["history"])}
        stats = {}
        for v in all_variants:
            parts = LATE.get(v, (v,))
            fold_scores, ens_scores, run_f1s, class_f1s = [], [], [], []
            for f in range(N_FOLDS):
                ref = outs["J", f, SEEDS[0]]
                seed_probs = []
                for s in SEEDS:
                    probs = np.mean([align(ref, outs[p, f, s]) for p in parts], axis=0)
                    seed_probs.append(probs)
                    run_f1s.append(macro_f1(ref["labels"], probs))
                    class_f1s.append(per_class_f1(ref["labels"], probs))
                f1_seeds = run_f1s[-len(SEEDS):]
                ens = macro_f1(ref["labels"], np.mean(seed_probs, axis=0))
                fold_scores.append(float(np.mean(f1_seeds)))
                ens_scores.append(ens)
                per_fold_rows.append({"model": m, "variant": v, "fold": f,
                                      **{f"f1_seed{s}": x for s, x in zip(SEEDS, f1_seeds)},
                                      "fold_mean_f1": fold_scores[-1], "ensemble_f1": ens})
            ms = [meta[p, f, s] for p in parts for f in range(N_FOLDS) for s in SEEDS]
            walls = [x["wall"] for x in ms]
            params = sum(meta[p, 0, SEEDS[0]]["params"] for p in parts)
            stats[v] = {"cv_mean_f1": float(np.mean(fold_scores)),
                        "cv_std_f1": float(np.std(fold_scores, ddof=1)),
                        "ensemble_cv_mean_f1": float(np.mean(ens_scores)),
                        "ensemble_cv_std_f1": float(np.std(ens_scores, ddof=1)),
                        "fold_scores": [round(x, 4) for x in fold_scores],
                        "num_parameters": params,
                        "train_hours_total": float(np.sum(walls)) / 3600 if None not in walls else None,
                        "train_seconds_per_run": float(np.mean(walls)) if None not in walls else None,
                        "class_f1": np.mean(class_f1s, axis=0)}
            if v not in LATE:
                be = [x["best_epoch"] for x in ms]
                stats[v]["best_epoch_mean"] = float(np.mean(be))
        dec = apply_rule(stats)
        decisions[m] = dec
        report.append(f"\n{m} (B4 config #{cfgs[m]['config_id']}): best {dec['best']} "
                      f"{stats[dec['best']]['cv_mean_f1']:.4f} ± {stats[dec['best']]['cv_std_f1']:.4f} "
                      f"-> noise threshold {dec['threshold']:.4f}")
        report.append(f"  {'variant':9s} {'CV mean ± std':17s} {'ensemble':8s} {'params':>9s} "
                      f"{'train h':>7s} {'s/run':>6s}  fold scores")
        for v in all_variants:
            st = stats[v]
            tag = "*" if v == dec["picked"] else ("~" if v in dec["within_noise"] else " ")
            tag += " (report only)" if v in REPORT_ONLY else ""
            report.append(f"  {v:9s} {st['cv_mean_f1']:.4f} ± {st['cv_std_f1']:.4f}  "
                          f"{st['ensemble_cv_mean_f1']:.4f}  {st['num_parameters']:9,d} "
                          f"{st['train_hours_total']:7.2f} {st['train_seconds_per_run']:6.0f}  "
                          f"{st['fold_scores']} {tag}")
            summary_rows.append({"model": m, "variant": v,
                                 **{k: x for k, x in st.items() if k != "class_f1"},
                                 "fold_scores": json.dumps(st["fold_scores"]),
                                 "within_noise": v in dec["within_noise"], "picked": v == dec["picked"],
                                 "candidate": v in DECISION_RULE["candidates"]})
            for ci, cname in enumerate(CLASS_NAMES):
                class_rows.append({"model": m, "variant": v, "class": cname,
                                   "mean_f1": float(st["class_f1"][ci]),
                                   "delta_vs_J": float(st["class_f1"][ci] - stats["J"]["class_f1"][ci])})
        report.append(f"  decision: picked {dec['picked']} -> {dec['result']} "
                      f"(within noise: {dec['within_noise']})")
        report.append("  mean per-class F1 change vs J (mean over 15 fold-seed runs):")
        focus = [*SERVES, *SLICE_VOLLEY]
        report.append("  " + f"{'variant':9s} " + " ".join(f"{c[:14]:>14s}" for c in focus))
        for v in all_variants:
            if v == "J":
                continue
            deltas = [stats[v]["class_f1"][CLASS_NAMES.index(c)] - stats["J"]["class_f1"][CLASS_NAMES.index(c)]
                      for c in focus]
            report.append("  " + f"{v:9s} " + " ".join(f"{x:+14.4f}" for x in deltas))
    if per_fold_rows:
        pd.DataFrame(per_fold_rows).to_csv(RESULTS / "cv_per_fold.csv", index=False)
        pd.DataFrame(summary_rows).to_csv(RESULTS / "cv_summary.csv", index=False)
        pd.DataFrame(class_rows).to_csv(RESULTS / "per_class_f1.csv", index=False)
        (RESULTS / "decision.json").write_text(json.dumps(decisions, indent=2))
        text = "STREAMS EXPERIMENT REPORT (5-fold CV by player, 47 players; test set never used)\n" \
               "* = picked under results/streams/decision_rule.json, ~ = within noise\n" + "\n".join(report)
        (RESULTS / "report.txt").write_text(text + "\n")
        print(text)


def main():
    p = argparse.ArgumentParser(description="Bone/motion streams experiment (5-fold CV, no test data)")
    sub = p.add_subparsers(dest="cmd", required=True)
    for c in ("check", "rule", "regress", "repro", "status", "run", "summarize"):
        sub.add_parser(c)
    fz = sub.add_parser("finalize")
    fz.add_argument("name")
    fz.add_argument("start_epoch")
    fz.add_argument("end_epoch")
    a = p.parse_args()
    if a.cmd == "check":
        sys.exit(0 if check() else 1)
    if a.cmd == "rule":
        write_rule()
    elif a.cmd == "regress":
        sys.exit(0 if regress() else 1)
    elif a.cmd == "repro":
        sys.exit(0 if repro() else 1)
    elif a.cmd == "status":
        status()
    elif a.cmd == "run":
        run()
    elif a.cmd == "summarize":
        summarize()
    elif a.cmd == "finalize":
        sys.exit(finalize(a.name, a.start_epoch, a.end_epoch))


if __name__ == "__main__":
    main()

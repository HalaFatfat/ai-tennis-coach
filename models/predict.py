# B7 – predict(stroke, fps) – Person B
"""
Classify one cleaned tennis stroke (or several) with a trained model.

    from models.predict import predict
    result = predict(stroke, fps)              # frozen final stream ensemble (default)
    result = predict(stroke, fps, model="cnn")     # 5-seed CNN ensemble (B5 pick)
    result = predict(stroke, fps, model="stgcn")
    result = predict(stroke, fps, model="rf")
    result["stroke"], result["probability"], result["top3"]

Input
-----
``stroke`` is one cleaned stroke, a float array of shape (T, 23, 3) in the
format Part A's cleaning produces: hip-centred per frame, scaled by torso
length, joint order [0] + 11..32 (MediaPipe IDs), coordinates (x, y, z).
Any length T >= MIN_FRAMES (8) is accepted.

Where fps is used
-----------------
* model="cnn" / "stgcn" / "streams": the clip is resampled to 64 frames
  (models.dataset.preprocess_clip), so fps is NOT used. It is still
  validated and used for the out-of-range warning below.
* model="rf": fps is passed to features.features.extract_features and sets
  the time-based features (duration, angular velocities, wrist speeds and
  wrist peak time). A wrong fps changes the RF prediction.

Range of the training data
--------------------------
THETIS clips were recorded at 8-19 fps and are about 2-8 s long (24-130
frames), each containing a full stroke with some lead-in and follow-through.
Very different clips, e.g. a tightly cut stroke of under a second or 60 fps
phone video, are outside what the models were trained on; predictions on
them may be unreliable. predict() issues a warning (not an error) when fps or
duration falls outside that range.

Models and checkpoints
----------------------
* "cnn":   5-seed ensemble of the 1D-CNN (cnn1d, seeds 42-46), the
          classifier selected in B5. Softmax outputs are averaged.
* "stgcn": 5-seed ensemble of the ST-GCN (stgcn, seeds 42-46).
* "rf":    the Random Forest on the 59 hand-crafted features (Part A).
* "streams" (default): the frozen final model (runs/final/manifest.json): 1D-CNN #51
          with joint+bone+motion input streams and ST-GCN #42 with
          joint+motion streams, 3 seeds each (42-44), trained on all 47
          train+val players. Softmax outputs are averaged over each
          architecture's 3 seeds, then 50/50 across the two architectures.
          Default since B6: on the 111 own generalization clips its family
          macro-F1 was higher than "cnn" (results/b6/).

"cnn" / "stgcn" checkpoints are looked up in ``checkpoint_dir``, else the
TENNIS_CHECKPOINTS environment variable, else <repo>/runs/b5. Two layouts
are accepted, per checkpoint:
    <dir>/cnn1d_seed42/final.pt     (training output, runs/b5/)
    <dir>/cnn1d_seed42.pt           (flat shared folder)
Each checkpoint's saved config must match its file name (model, seed), and
all 5 members of an ensemble must record the same git commit with
git_dirty=False and the same data options; the commit is returned in the
output. The RF is ``rf_path``, else
$TENNIS_DATA_ROOT/checkpoints/random_forest.joblib.

"streams" reads ``checkpoint_dir``, else the TENNIS_FINAL_CHECKPOINTS
environment variable, else <repo>/runs/final. That folder holds
manifest.json, and each of its 6 members as <name>/final.pt or <name>.pt
(same two layouts). Every checkpoint's SHA-256 must equal the manifest's,
and its saved config (model, seed, commit, git_dirty=False, model and data
options, streams, epochs) must match the manifest entry. Each architecture
gets its own preprocessing: models.dataset.preprocess_clip with its data
options, then models.dataset.apply_streams with its streams -- the same
functions the training Dataset uses, with no augmentation.

Models are loaded once per (model, location, device) and cached.
Runs on CPU by default; device="mps" (or "cuda") is optional. Preprocessing
reuses models.dataset.preprocess_clip with each checkpoint's saved data
options; no augmentation is ever applied. mediapipe is not imported.
"""

import hashlib
import json
import math
import os
import warnings
from numbers import Real
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from models.dataset import CLASS_NAMES, NUM_JOINTS, REPO_ROOT, apply_streams, preprocess_clip, validate_streams
from models.train import load_checkpoint

MODELS = {"cnn": "cnn1d", "stgcn": "stgcn", "rf": "random_forest", "streams": "streams"}
SEEDS = (42, 43, 44, 45, 46)
STREAMS_MANIFEST = "manifest.json"
STREAMS_ARCHS = ("cnn1d", "stgcn")         # 50/50 across these, after averaging each one's seeds
MIN_FRAMES = 8
TRAINING_FPS_RANGE = (8.0, 19.0)          # THETIS
TRAINING_DURATION_RANGE_S = (2.0, 8.0)    # THETIS, approximately
BATCH_SIZE = 256

_CACHE = {}


class CheckpointError(RuntimeError):
    """A checkpoint is missing, duplicated or does not match what is expected."""


# ----------------------------------------------------------------------------
# Input validation
# ----------------------------------------------------------------------------

def _validate_stroke(stroke, i=None):
    where = "stroke" if i is None else f"stroke {i}"
    if isinstance(stroke, torch.Tensor):
        raise TypeError(f"{where}: pass a NumPy array, not a torch.Tensor")
    arr = np.asarray(stroke)
    if arr.dtype.kind != "f":
        raise TypeError(f"{where}: expected a floating-point array (float32/float64), got dtype {arr.dtype}")
    if arr.ndim != 3 or arr.shape[1:] != (NUM_JOINTS, 3):
        raise ValueError(f"{where}: expected shape (T, {NUM_JOINTS}, 3) (frames, joints [0]+11..32, xyz), "
                         f"got {arr.shape}")
    if arr.shape[0] < MIN_FRAMES:
        raise ValueError(f"{where}: too short, {arr.shape[0]} frames; at least {MIN_FRAMES} are needed")
    if not np.isfinite(arr).all():
        bad = "NaN" if np.isnan(arr).any() else "Inf"
        raise ValueError(f"{where}: contains {bad} values; clean the landmarks first (Part A cleaning)")
    return arr


def _validate_fps(fps, i=None):
    where = "fps" if i is None else f"fps of stroke {i}"
    if isinstance(fps, (bool, np.bool_)) or not isinstance(fps, Real):
        raise TypeError(f"{where}: expected a number, got {type(fps).__name__}")
    fps = float(fps)
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError(f"{where}: must be a finite number > 0, got {fps}")
    return fps


def _warn_out_of_range(arr, fps, i=None):
    where = "stroke" if i is None else f"stroke {i}"
    duration = len(arr) / fps
    lo_f, hi_f = TRAINING_FPS_RANGE
    lo_d, hi_d = TRAINING_DURATION_RANGE_S
    if not (lo_f <= fps <= hi_f) or not (lo_d <= duration <= hi_d):
        warnings.warn(
            f"{where}: {len(arr)} frames at {fps:g} fps ({duration:.2f} s) is outside the training data "
            f"(THETIS: {lo_f:g}-{hi_f:g} fps, about {lo_d:g}-{hi_d:g} s); the prediction may be unreliable",
            stacklevel=4)


def _validate_inputs(strokes, fps):
    if isinstance(strokes, np.ndarray) and strokes.ndim == 3:
        raise ValueError("predict_batch expects a list of strokes; use predict() for a single (T, 23, 3) array")
    strokes = list(strokes)
    if not strokes:
        raise ValueError("no strokes given")
    if isinstance(fps, (Real, np.number)) and not isinstance(fps, (bool, np.bool_)):
        fps = [fps] * len(strokes)
    else:
        fps = list(np.asarray(fps).tolist()) if isinstance(fps, np.ndarray) else list(fps)
        if len(fps) != len(strokes):
            raise ValueError(f"got {len(strokes)} strokes but {len(fps)} fps values")
    one = len(strokes) == 1
    arrays = [_validate_stroke(s, None if one else i) for i, s in enumerate(strokes)]
    fps = [_validate_fps(f, None if one else i) for i, f in enumerate(fps)]
    for i, (a, f) in enumerate(zip(arrays, fps)):
        _warn_out_of_range(a, f, None if one else i)
    return arrays, fps


def _validate_model(model):
    if model not in MODELS:
        raise ValueError(f"model must be one of {sorted(MODELS)}, got {model!r}")
    return model


def _validate_device(device):
    device = str(device)
    if device == "cpu":
        return device
    if device == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("device='mps' requested but MPS is not available; use device='cpu'")
        return device
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("device='cuda' requested but CUDA is not available; use device='cpu'")
        return device
    raise ValueError(f"device must be 'cpu', 'mps' or 'cuda', got {device!r}")


# ----------------------------------------------------------------------------
# Checkpoint lookup and loading
# ----------------------------------------------------------------------------

def default_checkpoint_dir():
    """checkpoint_dir default: $TENNIS_CHECKPOINTS, else <repo>/runs/b5."""
    env = os.environ.get("TENNIS_CHECKPOINTS")
    return Path(env) if env else REPO_ROOT / "runs" / "b5"


def default_rf_path():
    """rf_path default: $TENNIS_DATA_ROOT/checkpoints/random_forest.joblib."""
    from config import DATA_ROOT
    root = os.environ.get("TENNIS_DATA_ROOT", DATA_ROOT)
    return Path(root) / "checkpoints" / "random_forest.joblib"


def find_checkpoints(family, checkpoint_dir=None):
    """Paths of the 5 checkpoints of one family, in seed order, from either layout.

    Raises CheckpointError if a seed is missing or present in both layouts.
    """
    d = Path(checkpoint_dir) if checkpoint_dir is not None else default_checkpoint_dir()
    if not d.is_dir():
        raise CheckpointError(f"checkpoint folder not found: {d} (set checkpoint_dir or TENNIS_CHECKPOINTS)")
    paths, missing, duplicated = [], [], []
    for seed in SEEDS:
        nested = d / f"{family}_seed{seed}" / "final.pt"
        flat = d / f"{family}_seed{seed}.pt"
        found = [p for p in (nested, flat) if p.is_file()]
        if not found:
            missing.append(f"{family}_seed{seed}")
        elif len(found) > 1:
            duplicated.append(f"{family}_seed{seed} ({nested.relative_to(d)} and {flat.name})")
        else:
            paths.append(found[0])
    problems = []
    if missing:
        problems.append("missing: " + ", ".join(missing))
    if duplicated:
        problems.append("found in both layouts: " + "; ".join(duplicated))
    if problems:
        raise CheckpointError(f"{family} ensemble in {d}: " + " | ".join(problems)
                              + f". Expected <name>/final.pt or <name>.pt for seeds {SEEDS[0]}-{SEEDS[-1]}.")
    return paths


def _load_ensemble(family, checkpoint_dir, device):
    paths = find_checkpoints(family, checkpoint_dir)
    members = []
    for seed, path in zip(SEEDS, paths):
        model, ckpt = load_checkpoint(path, device)
        cfg = ckpt["config"]
        errors = []
        if cfg.get("model") != family:
            errors.append(f"model is {cfg.get('model')!r}, expected {family!r}")
        if cfg.get("seed") != seed:
            errors.append(f"seed is {cfg.get('seed')!r}, expected {seed}")
        if not cfg.get("git_commit"):
            errors.append("no git commit recorded")
        if cfg.get("git_dirty") is not False:
            errors.append(f"git_dirty is {cfg.get('git_dirty')!r}, expected False")
        if errors:
            raise CheckpointError(f"{path}: " + "; ".join(errors))
        members.append((f"{family}_seed{seed}", model, cfg))
    commits = {cfg["git_commit"] for _, _, cfg in members}
    if len(commits) != 1:
        detail = ", ".join(f"{n}={cfg['git_commit'][:7]}" for n, _, cfg in members)
        raise CheckpointError(f"{family} members record different commits: {detail}")
    data_opts = [cfg["data"] for _, _, cfg in members]
    if any(opts != data_opts[0] for opts in data_opts[1:]):
        detail = ", ".join(f"{n}: use_z={cfg['data'].get('use_z')} handedness={cfg['data'].get('handedness')}"
                           for n, _, cfg in members)
        raise CheckpointError(f"{family} members have different data options ({detail})")
    return {
        "family": family,
        "names": [n for n, _, _ in members],
        "models": [m for _, m, _ in members],
        "commit": commits.pop(),
        "use_z": bool(data_opts[0]["use_z"]),
        "handedness": data_opts[0]["handedness"],
        "paths": [str(p) for p in paths],
    }


def default_streams_dir():
    """checkpoint_dir default for model="streams": $TENNIS_FINAL_CHECKPOINTS, else <repo>/runs/final."""
    env = os.environ.get("TENNIS_FINAL_CHECKPOINTS")
    return Path(env) if env else REPO_ROOT / "runs" / "final"


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_streams(checkpoint_dir, device):
    """The 6-model stream ensemble listed in <checkpoint_dir>/manifest.json, hashes verified."""
    d = Path(checkpoint_dir)
    mpath = d / STREAMS_MANIFEST
    if not mpath.is_file():
        raise CheckpointError(f"stream ensemble manifest not found: {mpath} "
                              "(set checkpoint_dir or TENNIS_FINAL_CHECKPOINTS)")
    manifest = json.loads(mpath.read_text())
    entries = manifest["models"]
    if sorted(e["architecture"] for e in entries) != sorted(a for a in STREAMS_ARCHS for _ in range(3)):
        raise CheckpointError(f"{mpath}: expected 3 cnn1d and 3 stgcn members, got "
                              f"{[e['name'] for e in entries]}")
    groups = {a: {"models": [], "names": [], "data": None} for a in STREAMS_ARCHS}
    paths = []
    for e in entries:
        name = e["name"]
        found = [p for p in (d / name / "final.pt", d / f"{name}.pt") if p.is_file()]
        if len(found) != 1:
            raise CheckpointError(f"{name}: expected exactly one of {name}/final.pt or {name}.pt in {d}, "
                                  f"found {len(found)}")
        path = found[0]
        digest = _sha256(path)
        if digest != e["sha256"]:
            raise CheckpointError(f"{path}: sha256 {digest} does not match the manifest ({e['sha256']})")
        model, ckpt = load_checkpoint(path, device)
        cfg = ckpt["config"]
        expected = {"model": e["architecture"], "seed": e["seed"], "git_commit": manifest["commit"],
                    "git_dirty": False, "model_config": e["model_config"], "class_names": list(CLASS_NAMES)}
        errors = [f"{k} is {cfg.get(k)!r}, expected {v!r}" for k, v in expected.items() if cfg.get(k) != v]
        data = {k: v for k, v in cfg["data"].items() if k != "participants"}
        if data != e["data"]:
            errors.append(f"data options {data} differ from the manifest {e['data']}")
        if cfg["training"]["fixed_epochs"] != e["fixed_epochs"]:
            errors.append(f"fixed_epochs is {cfg['training']['fixed_epochs']}, expected {e['fixed_epochs']}")
        if errors:
            raise CheckpointError(f"{path}: " + "; ".join(errors))
        g = groups[e["architecture"]]
        opts = {"use_z": bool(data["use_z"]), "handedness": data["handedness"],
                "streams": validate_streams(data["streams"])}
        if g["data"] is not None and g["data"] != opts:
            raise CheckpointError(f"{e['architecture']} members have different data options")
        g["data"] = opts
        g["models"].append(model)
        g["names"].append(name)
        paths.append(str(path))
    return {
        "family": "streams",
        "names": [n for a in STREAMS_ARCHS for n in groups[a]["names"]],
        "groups": [groups[a] for a in STREAMS_ARCHS],
        "commit": manifest["commit"],
        "paths": paths,
    }


def _load_rf(rf_path):
    from models.evaluate import load_rf  # checks the 59 feature columns and the class order
    path = Path(rf_path) if rf_path is not None else default_rf_path()
    if not path.is_file():
        raise CheckpointError(f"Random Forest checkpoint not found: {path} (set rf_path or TENNIS_DATA_ROOT)")
    rf, cols = load_rf(path)
    return {"rf": rf, "columns": cols, "path": str(path)}


def get_model(model="streams", device="cpu", checkpoint_dir=None, rf_path=None):
    """Load (once) and return the cached model bundle."""
    model = _validate_model(model)
    if model == "rf":
        path = Path(rf_path) if rf_path is not None else default_rf_path()
        key = ("rf", str(path.resolve()))
        if key not in _CACHE:
            _CACHE[key] = _load_rf(path)
        return _CACHE[key]
    device = _validate_device(device)
    if model == "streams":
        d = Path(checkpoint_dir) if checkpoint_dir is not None else default_streams_dir()
        key = (model, str(d.resolve()), device)
        if key not in _CACHE:
            _CACHE[key] = _load_streams(d, device)
        return _CACHE[key]
    d = Path(checkpoint_dir) if checkpoint_dir is not None else default_checkpoint_dir()
    key = (model, str(d.resolve()), device)
    if key not in _CACHE:
        _CACHE[key] = _load_ensemble(MODELS[model], d, device)
    return _CACHE[key]


def clear_cache():
    """Forget all loaded models."""
    _CACHE.clear()


# ----------------------------------------------------------------------------
# Prediction
# ----------------------------------------------------------------------------

def _deep_probs(bundle, arrays, device):
    xs, mirrored = [], []
    for a in arrays:
        x, m = preprocess_clip(a, use_z=bundle["use_z"], handedness=bundle["handedness"])
        xs.append(x)
        mirrored.append(bool(m))
    x_all = torch.from_numpy(np.stack(xs))
    per_member = []
    with torch.inference_mode():
        for net in bundle["models"]:
            net.eval()
            out = [torch.softmax(net(x_all[i:i + BATCH_SIZE].to(device)), dim=1).cpu()
                   for i in range(0, len(x_all), BATCH_SIZE)]
            per_member.append(torch.cat(out).numpy().astype(np.float64))
    return np.mean(per_member, axis=0), mirrored


def _streams_probs(bundle, arrays, device):
    """Per architecture: preprocess_clip + apply_streams (as in TennisStrokeDataset, no
    augmentation), mean softmax over its seeds; then 50/50 across the architectures."""
    per_arch, mirrored = [], None
    for g in bundle["groups"]:
        xs, mir = [], []
        for a in arrays:
            x, m = preprocess_clip(a, use_z=g["data"]["use_z"], handedness=g["data"]["handedness"])
            xs.append(apply_streams(x, g["data"]["streams"]))
            mir.append(bool(m))
        if mirrored is None:
            mirrored = mir
        elif mir != mirrored:
            raise RuntimeError("the two architectures disagree on per-clip handedness")
        x_all = torch.from_numpy(np.stack(xs))
        per_member = []
        with torch.inference_mode():
            for net in g["models"]:
                net.eval()
                out = [torch.softmax(net(x_all[i:i + BATCH_SIZE].to(device)), dim=1).cpu()
                       for i in range(0, len(x_all), BATCH_SIZE)]
                per_member.append(torch.cat(out).numpy().astype(np.float64))
        per_arch.append(np.mean(per_member, axis=0))
    return np.mean(per_arch, axis=0), mirrored


def _rf_probs(bundle, arrays, fps):
    from features.features import extract_features
    cols = bundle["columns"]
    rows = [extract_features(a, f) for a, f in zip(arrays, fps)]
    if set(rows[0]) != set(cols):
        raise RuntimeError(f"extract_features() keys differ from the RF's feature columns: "
                           f"missing {sorted(set(cols) - set(rows[0]))}, extra {sorted(set(rows[0]) - set(cols))}")
    probs = bundle["rf"].predict_proba(pd.DataFrame(rows)[cols])
    return np.asarray(probs, dtype=np.float64)


def _result(p, model, bundle, mirrored, n_frames, fps, device):
    order = np.argsort(-p, kind="stable")
    best = int(np.argmax(p))
    deep = model != "rf"
    return {
        "stroke": CLASS_NAMES[best],
        "probability": float(p[best]),
        "probabilities": {name: float(v) for name, v in zip(CLASS_NAMES, p)},
        "top3": [{"stroke": CLASS_NAMES[k], "probability": float(p[k])} for k in order[:3]],
        "model": model,
        "members": list(bundle["names"]) if deep else ["random_forest"],
        "commit": bundle["commit"] if deep else None,
        "mirrored": mirrored if deep else None,
        "num_frames": int(n_frames),
        "fps": float(fps),
        "device": device if deep else "cpu",
    }


def predict_batch(strokes, fps, model="streams", device="cpu", checkpoint_dir=None, rf_path=None):
    """Classify several cleaned strokes at once. ``fps`` is one number or one per stroke.

    Returns a list of result dicts (see predict()). The deep models process
    all strokes in one batched forward pass per ensemble member.
    """
    model = _validate_model(model)
    if model != "rf":
        device = _validate_device(device)
    arrays, fps = _validate_inputs(strokes, fps)
    bundle = get_model(model, device, checkpoint_dir, rf_path)
    if model == "rf":
        probs, mirrored = _rf_probs(bundle, arrays, fps), [None] * len(arrays)
    elif model == "streams":
        probs, mirrored = _streams_probs(bundle, arrays, device)
    else:
        probs, mirrored = _deep_probs(bundle, arrays, device)
    return [_result(p, model, bundle, m, len(a), f, device)
            for p, m, a, f in zip(probs, mirrored, arrays, fps)]


def predict(stroke, fps, model="streams", device="cpu", checkpoint_dir=None, rf_path=None):
    """Classify one cleaned stroke.

    Parameters
    ----------
    stroke : float array (T, 23, 3), T >= 8
        Cleaned landmarks (hip-centred, torso-scaled, joints [0] + 11..32).
    fps : float > 0
        Frame rate of the clip. Ignored by "streams", "cnn" and "stgcn" (they resample
        to 64 frames); used by "rf" for its time-based features. THETIS was
        8-19 fps and about 2-8 s per clip; outside that a warning is issued.
    model : "streams" (default; frozen final model: CNN J+B+M + ST-GCN J+M,
        3 seeds each, 50/50), "cnn" (5-seed CNN ensemble), "stgcn" (5-seed
        ST-GCN ensemble) or "rf" (Random Forest).
    device : "cpu" (default), "mps" or "cuda". Not used by "rf".
    checkpoint_dir : for "streams", the folder with manifest.json and its 6
        checkpoints (default $TENNIS_FINAL_CHECKPOINTS, else <repo>/runs/final);
        for "cnn" / "stgcn", the folder with their checkpoints (default
        $TENNIS_CHECKPOINTS, else <repo>/runs/b5); either layout.
    rf_path : RF .joblib (default $TENNIS_DATA_ROOT/checkpoints/random_forest.joblib).

    Returns
    -------
    dict with
        stroke        predicted class name
        probability   its probability
        probabilities all 12 class probabilities, in CLASS_NAMES order
        top3          [{"stroke", "probability"}, ...], highest first
        model         "cnn" / "stgcn" / "rf" / "streams"
        members       checkpoint names used (e.g. cnn1d_JBM_seed42 ... stgcn_JM_seed44)
        commit        git commit the ensemble was trained at (None for rf)
        mirrored      True if per-clip handedness canonicalisation mirrored
                      the clip (faster wrist = joint 16); None for rf
        num_frames, fps, device
    """
    if isinstance(stroke, (list, tuple)) and stroke and np.asarray(stroke[0]).ndim == 3:
        raise ValueError("predict() takes a single stroke; use predict_batch() for several")
    return predict_batch([stroke], [fps], model, device, checkpoint_dir, rf_path)[0]

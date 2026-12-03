# Tests for predict() with all four models – Person B
"""Run with:  python -m pytest tests/test_predict.py -v

Validation tests need no checkpoints. Tests that load models skip (with a
reason) when the checkpoints are not found: "cnn" / "stgcn" in
$TENNIS_CHECKPOINTS or runs/b5/, "streams" (the default) in
$TENNIS_FINAL_CHECKPOINTS or runs/final/ (with manifest.json), the RF in
$TENNIS_DATA_ROOT/checkpoints/.
Inputs are synthetic smooth pose sequences, so no data folder is needed.
These tests check behaviour only; they compute no performance metrics.
"""
import hashlib
import json
import shutil
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from models.dataset import CLASS_NAMES, mirror  # noqa: E402
from models.predict import (MIN_FRAMES, SEEDS, STREAMS_MANIFEST, CheckpointError,  # noqa: E402
                            clear_cache, default_checkpoint_dir, default_rf_path,
                            default_streams_dir, find_checkpoints, predict, predict_batch)

FPS = 15.0


def make_stroke(T=48, seed=0):
    """Smooth synthetic (T, 23, 3) pose sequence, roughly in cleaned units."""
    rng = np.random.default_rng(seed)
    base = rng.normal(0, 0.5, size=(1, 23, 3))
    t = np.linspace(0, 2 * np.pi, T)[:, None, None]
    amp = rng.normal(0, 0.3, size=(1, 23, 3))
    phase = rng.uniform(0, 2 * np.pi, size=(1, 23, 3))
    return (base + amp * np.sin(t + phase)).astype(np.float32)


def _has_deep():
    try:
        find_checkpoints("cnn1d")
        find_checkpoints("stgcn")
        return True
    except CheckpointError:
        return False


def _streams_manifest():
    return json.loads((default_streams_dir() / STREAMS_MANIFEST).read_text())


def _streams_files(d=None):
    """{member name: checkpoint path} of the stream ensemble in d (either layout), or None if incomplete."""
    d = Path(d) if d is not None else default_streams_dir()
    if not (d / STREAMS_MANIFEST).is_file():
        return None
    files = {}
    for e in json.loads((d / STREAMS_MANIFEST).read_text())["models"]:
        found = [p for p in (d / e["name"] / "final.pt", d / f"{e['name']}.pt") if p.is_file()]
        if len(found) != 1:
            return None
        files[e["name"]] = found[0]
    return files


needs_deep = pytest.mark.skipif(not _has_deep(), reason=f"deep checkpoints not found in {default_checkpoint_dir()}")
needs_streams = pytest.mark.skipif(_streams_files() is None,
                                   reason=f"stream ensemble (manifest + 6 checkpoints) not found in {default_streams_dir()}")
needs_rf = pytest.mark.skipif(not default_rf_path().is_file(), reason=f"RF not found at {default_rf_path()}")
DEEP = [pytest.param("cnn", marks=needs_deep), pytest.param("stgcn", marks=needs_deep),
        pytest.param("streams", marks=needs_streams)]
ALL = DEEP + [pytest.param("rf", marks=needs_rf)]


@pytest.fixture(autouse=True)
def _fresh_cache():
    clear_cache()
    yield
    clear_cache()


# ----------------------------------------------------------------- validation (no checkpoints needed)

@pytest.mark.parametrize("bad, err, match", [
    (np.zeros((48, 23, 2), np.float32), ValueError, r"shape \(T, 23, 3\)"),
    (np.zeros((48, 33, 3), np.float32), ValueError, r"shape \(T, 23, 3\)"),
    (np.zeros((23, 3), np.float32), ValueError, r"shape \(T, 23, 3\)"),
    (np.zeros((48, 23, 3), np.int64), TypeError, "floating-point"),
    (np.zeros((48, 23, 3), bool), TypeError, "floating-point"),
    (np.zeros((MIN_FRAMES - 1, 23, 3), np.float32), ValueError, "too short"),
])
def test_bad_stroke(bad, err, match):
    with pytest.raises(err, match=match):
        predict(bad, FPS)


@pytest.mark.parametrize("value, word", [(np.nan, "NaN"), (np.inf, "Inf"), (-np.inf, "Inf")])
def test_non_finite_stroke(value, word):
    x = make_stroke()
    x[10, 5, 0] = value
    with pytest.raises(ValueError, match=word):
        predict(x, FPS)


@pytest.mark.parametrize("fps, err", [(0, ValueError), (-15, ValueError), (float("nan"), ValueError),
                                      (float("inf"), ValueError), ("15", TypeError), (None, TypeError),
                                      (True, TypeError)])
def test_bad_fps(fps, err):
    with pytest.raises(err, match="fps"):
        predict(make_stroke(), fps)


def test_bad_model_and_device():
    with pytest.raises(ValueError, match="model must be one of"):
        predict(make_stroke(), FPS, model="lstm")
    with pytest.raises(ValueError, match="device must be"):
        predict(make_stroke(), FPS, device="tpu")


def test_batch_input_errors():
    with pytest.raises(ValueError, match="no strokes"):
        predict_batch([], FPS)
    with pytest.raises(ValueError, match="2 strokes but 3 fps"):
        predict_batch([make_stroke(), make_stroke()], [15, 15, 15])
    with pytest.raises(ValueError, match="stroke 1"):
        predict_batch([make_stroke(), make_stroke()[:3]], FPS)


@pytest.mark.parametrize("model", ["cnn", "stgcn", "streams"])
def test_missing_checkpoint_folder(tmp_path, model):
    with pytest.raises(CheckpointError, match="not found"):
        predict(make_stroke(), FPS, model=model, checkpoint_dir=tmp_path / "nowhere")


# ----------------------------------------------------------------- output format and behaviour

@pytest.mark.parametrize("model", ALL)
def test_output_format(model):
    r = predict(make_stroke(), FPS, model=model)
    assert set(r) == {"stroke", "probability", "probabilities", "top3", "model", "members", "commit",
                      "mirrored", "num_frames", "fps", "device"}
    assert list(r["probabilities"]) == list(CLASS_NAMES)
    p = np.array(list(r["probabilities"].values()))
    assert np.all(p >= 0) and abs(p.sum() - 1) < 1e-5
    assert r["stroke"] == CLASS_NAMES[int(np.argmax(p))] and r["probability"] == p.max()
    assert [t["stroke"] for t in r["top3"]][0] == r["stroke"] and len(r["top3"]) == 3
    tp = [t["probability"] for t in r["top3"]]
    assert tp == sorted(tp, reverse=True)
    assert all(r["probabilities"][t["stroke"]] == t["probability"] for t in r["top3"])
    assert r["model"] == model and r["num_frames"] == 48 and r["fps"] == FPS
    if model == "rf":
        assert r["members"] == ["random_forest"] and r["commit"] is None and r["mirrored"] is None
    elif model == "streams":
        manifest = _streams_manifest()
        assert r["members"] == [e["name"] for e in manifest["models"]]
        assert r["commit"] == manifest["commit"]
        assert isinstance(r["mirrored"], bool) and r["device"] == "cpu"
    else:
        family = {"cnn": "cnn1d", "stgcn": "stgcn"}[model]
        assert r["members"] == [f"{family}_seed{s}" for s in SEEDS]
        assert isinstance(r["commit"], str) and len(r["commit"]) == 40
        assert isinstance(r["mirrored"], bool) and r["device"] == "cpu"


def _same_result(a, b, model):
    """Deep models: exactly equal. RF: equal except last-bit float differences in the
    probabilities (the saved RF uses n_jobs=-1, so its tree sums run in varying order)."""
    if model != "rf":
        return a == b
    pa, pb = (np.array(list(r["probabilities"].values())) for r in (a, b))
    rest = [k for k in a if k not in ("probability", "probabilities", "top3")]
    return (all(a[k] == b[k] for k in rest) and list(a["probabilities"]) == list(b["probabilities"])
            and np.allclose(pa, pb, rtol=0, atol=1e-12)
            and [t["stroke"] for t in a["top3"]] == [t["stroke"] for t in b["top3"]])


@pytest.mark.parametrize("model", ALL)
def test_deterministic(model):
    x = make_stroke(seed=3)
    first = predict(x, FPS, model=model)
    assert _same_result(predict(x.copy(), FPS, model=model), first, model)
    clear_cache()                                   # also after reloading the models
    assert _same_result(predict(x.copy(), FPS, model=model), first, model)


@pytest.mark.filterwarnings("ignore:.*outside the training data")
@pytest.mark.parametrize("model", ALL)
@pytest.mark.parametrize("T", [MIN_FRAMES, 24, 64, 130, 300])
def test_any_length(model, T):
    r = predict(make_stroke(T=T, seed=T), FPS, model=model)
    assert r["num_frames"] == T and r["stroke"] in CLASS_NAMES


@pytest.mark.parametrize("model", ALL)
def test_float64_input_accepted(model):
    x = make_stroke(seed=4)
    assert predict(x.astype(np.float64), FPS, model=model)["stroke"] in CLASS_NAMES


@pytest.mark.parametrize("model", ALL)
def test_batch_matches_single(model):
    xs = [make_stroke(T=40 + 7 * i, seed=i) for i in range(4)]
    batch = predict_batch(xs, FPS, model=model)
    for x, b in zip(xs, batch):
        s = predict(x, FPS, model=model)
        assert s["stroke"] == b["stroke"]
        assert np.allclose(list(s["probabilities"].values()), list(b["probabilities"].values()), atol=1e-6)


@needs_rf
def test_rf_uses_fps():
    x = make_stroke(seed=5)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = predict(x, 10.0, model="rf")["probabilities"]
        b = predict(x, 19.0, model="rf")["probabilities"]
    assert a != b


@pytest.mark.parametrize("model", DEEP)
def test_deep_models_ignore_fps(model):
    x = make_stroke(seed=6)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert predict(x, 10.0, model=model)["probabilities"] == predict(x, 19.0, model=model)["probabilities"]


@pytest.mark.parametrize("model", DEEP)
def test_mirrored_flag_flips(model):
    x = make_stroke(seed=8)
    a, b = predict(x, FPS, model=model), predict(mirror(x), FPS, model=model)
    assert a["mirrored"] != b["mirrored"]


def test_out_of_range_warning():
    # the warning is issued during validation, before any model is loaded
    with pytest.warns(UserWarning, match="outside the training data"):
        try:
            predict(make_stroke(T=48), 60.0)                # 60 fps phone video
        except CheckpointError:
            pass


def test_in_range_no_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        try:
            predict(make_stroke(T=48), FPS)                 # 48 frames at 15 fps = 3.2 s
        except CheckpointError:
            pass


# ----------------------------------------------------------------- checkpoint layouts

def _copy_flat(dst, family="cnn1d", seeds=SEEDS, rename=None):
    src = default_checkpoint_dir()
    dst.mkdir(parents=True, exist_ok=True)
    for s in seeds:
        name = rename.get(s, s) if rename else s
        shutil.copyfile(src / f"{family}_seed{s}" / "final.pt", dst / f"{family}_seed{name}.pt")
    return dst


@needs_deep
def test_both_layouts_identical(tmp_path):
    flat = _copy_flat(tmp_path / "shared")
    xs = [make_stroke(seed=i) for i in range(3)]
    assert predict_batch(xs, FPS, model="cnn", checkpoint_dir=default_checkpoint_dir()) == \
        predict_batch(xs, FPS, model="cnn", checkpoint_dir=flat)


@needs_deep
def test_env_var_checkpoint_dir(tmp_path, monkeypatch):
    flat = _copy_flat(tmp_path / "shared")
    monkeypatch.setenv("TENNIS_CHECKPOINTS", str(flat))
    assert default_checkpoint_dir() == flat
    assert predict(make_stroke(), FPS, model="cnn")["members"][0] == "cnn1d_seed42"


@needs_deep
def test_missing_checkpoint(tmp_path):
    flat = _copy_flat(tmp_path / "shared", seeds=SEEDS[:4])
    with pytest.raises(CheckpointError, match="missing: cnn1d_seed46"):
        predict(make_stroke(), FPS, model="cnn", checkpoint_dir=flat)


@needs_deep
def test_duplicate_checkpoint(tmp_path):
    flat = _copy_flat(tmp_path / "shared")
    (flat / "cnn1d_seed43").mkdir()
    shutil.copyfile(flat / "cnn1d_seed43.pt", flat / "cnn1d_seed43" / "final.pt")
    with pytest.raises(CheckpointError, match="both layouts: cnn1d_seed43"):
        predict(make_stroke(), FPS, model="cnn", checkpoint_dir=flat)


@needs_deep
def test_mismatched_seed(tmp_path):
    flat = _copy_flat(tmp_path / "shared", rename={42: 43, 43: 42})   # files swapped
    with pytest.raises(CheckpointError, match="seed is 43, expected 42"):
        predict(make_stroke(), FPS, model="cnn", checkpoint_dir=flat)


@needs_deep
def test_mismatched_model(tmp_path):
    flat = tmp_path / "shared"
    flat.mkdir()
    for s in SEEDS:                                  # ST-GCN weights under CNN names
        shutil.copyfile(default_checkpoint_dir() / f"stgcn_seed{s}" / "final.pt", flat / f"cnn1d_seed{s}.pt")
    with pytest.raises(CheckpointError, match="model is 'stgcn', expected 'cnn1d'"):
        predict(make_stroke(), FPS, model="cnn", checkpoint_dir=flat)


@needs_deep
def test_commit_mismatch_and_dirty(tmp_path):
    import torch
    flat = _copy_flat(tmp_path / "shared")
    p = flat / "cnn1d_seed44.pt"
    ckpt = torch.load(p)
    ckpt["config"]["git_commit"] = "0" * 40
    torch.save(ckpt, p)
    with pytest.raises(CheckpointError, match="different commits"):
        predict(make_stroke(), FPS, model="cnn", checkpoint_dir=flat)
    clear_cache()
    ckpt["config"]["git_dirty"] = True
    torch.save(ckpt, p)
    with pytest.raises(CheckpointError, match="git_dirty is True"):
        predict(make_stroke(), FPS, model="cnn", checkpoint_dir=flat)


@needs_deep
def test_data_option_mismatch(tmp_path):
    import torch
    flat = _copy_flat(tmp_path / "shared")
    p = flat / "cnn1d_seed45.pt"
    ckpt = torch.load(p)
    ckpt["config"]["data"]["handedness"] = "none"
    torch.save(ckpt, p)
    with pytest.raises(CheckpointError, match="different data options"):
        predict(make_stroke(), FPS, model="cnn", checkpoint_dir=flat)


# ----------------------------------------------------------------- default model and "streams" checks

@needs_streams
def test_default_model_is_streams():
    xs = [make_stroke(seed=i) for i in range(3)]
    r = predict(xs[0], FPS)
    assert r["model"] == "streams"
    assert r == predict(xs[0], FPS, model="streams")
    assert predict_batch(xs, FPS) == predict_batch(xs, FPS, model="streams")


def _copy_streams_flat(dst):
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(default_streams_dir() / STREAMS_MANIFEST, dst / STREAMS_MANIFEST)
    for name, path in _streams_files().items():
        shutil.copyfile(path, dst / f"{name}.pt")
    return dst


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@needs_streams
def test_streams_both_layouts_identical(tmp_path):
    flat = _copy_streams_flat(tmp_path / "final")
    xs = [make_stroke(seed=i) for i in range(3)]
    assert predict_batch(xs, FPS, model="streams", checkpoint_dir=default_streams_dir()) == \
        predict_batch(xs, FPS, model="streams", checkpoint_dir=flat)


@needs_streams
def test_streams_env_var_checkpoint_dir(tmp_path, monkeypatch):
    flat = _copy_streams_flat(tmp_path / "final")
    monkeypatch.setenv("TENNIS_FINAL_CHECKPOINTS", str(flat))
    assert default_streams_dir() == flat
    assert predict(make_stroke(), FPS)["members"][0] == "cnn1d_JBM_seed42"


@needs_streams
def test_streams_manifest_hashes_match_local_checkpoints():
    manifest = _streams_manifest()
    files = _streams_files()
    assert [e["name"] for e in manifest["models"]] == list(files)
    assert all(_sha256(files[e["name"]]) == e["sha256"] for e in manifest["models"])


@needs_streams
def test_streams_missing_manifest(tmp_path):
    flat = _copy_streams_flat(tmp_path / "final")
    (flat / STREAMS_MANIFEST).unlink()
    with pytest.raises(CheckpointError, match="manifest not found"):
        predict(make_stroke(), FPS, model="streams", checkpoint_dir=flat)


@needs_streams
def test_streams_missing_member(tmp_path):
    flat = _copy_streams_flat(tmp_path / "final")
    (flat / "stgcn_JM_seed43.pt").unlink()
    with pytest.raises(CheckpointError, match="stgcn_JM_seed43: expected exactly one of"):
        predict(make_stroke(), FPS, model="streams", checkpoint_dir=flat)


@needs_streams
def test_streams_hash_mismatch(tmp_path):
    flat = _copy_streams_flat(tmp_path / "final")
    with open(flat / "cnn1d_JBM_seed43.pt", "ab") as f:      # one extra byte
        f.write(b"\0")
    with pytest.raises(CheckpointError, match="does not match the manifest"):
        predict(make_stroke(), FPS, model="streams", checkpoint_dir=flat)


@needs_streams
def test_streams_config_mismatch(tmp_path):
    # hash updated in the copied manifest, so the saved-config check is what fails
    import torch
    flat = _copy_streams_flat(tmp_path / "final")
    p = flat / "stgcn_JM_seed44.pt"
    ckpt = torch.load(p)
    ckpt["config"]["git_dirty"] = True
    torch.save(ckpt, p)
    manifest = json.loads((flat / STREAMS_MANIFEST).read_text())
    for e in manifest["models"]:
        if e["name"] == "stgcn_JM_seed44":
            e["sha256"] = _sha256(p)
    (flat / STREAMS_MANIFEST).write_text(json.dumps(manifest))
    with pytest.raises(CheckpointError, match="git_dirty is True, expected False"):
        predict(make_stroke(), FPS, model="streams", checkpoint_dir=flat)

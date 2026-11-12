"""Verification of models/predict.py for the frozen streams ensemble (git-ignored helper).

    python -B runs/final/verify_predict.py before   # with the unchanged predict.py (dac4ca6)
    python -B runs/final/verify_predict.py after    # after adding model="streams"

Training-split clips only (47 train+val players); the THETIS test players are never loaded.
"""
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from models import dataset as D  # noqa: E402

OUT = REPO / "runs" / "final" / "verify"
BEFORE = OUT / "before.npz"
OLD_MODELS = ("cnn", "stgcn", "rf")
TOL = 1e-6


def select_clips():
    """Training-split clips: shortest / median / longest of each per-clip handedness orientation,
    plus 4 more spread over the length range. Deterministic."""
    cache = D.load_cache()
    owner = D.load_splits()
    test = {p for p, s in owner.items() if s == "test"}
    idx = [i for i, p in enumerate(cache["participant_ids"]) if owner[p] in ("train", "val")]
    assert not {cache["participant_ids"][i] for i in idx} & test
    lens = {i: len(cache["sequences"][i]) for i in idx}
    mirrored = {i: D.canonicalize_handedness(cache["sequences"][i])[1] for i in idx}
    chosen = []
    for m in (False, True):
        grp = sorted((i for i in idx if mirrored[i] == m), key=lambda i: (lens[i], cache["video_paths"][i]))
        chosen += [grp[0], grp[len(grp) // 2], grp[-1], grp[len(grp) // 4], grp[3 * len(grp) // 4]]
    chosen = list(dict.fromkeys(chosen))
    clips = [{"path": cache["video_paths"][i], "pid": cache["participant_ids"][i],
              "label": cache["stroke_names"][i], "frames": lens[i], "fps": float(cache["fps"][i]),
              "mirrored_per_clip": bool(mirrored[i])} for i in chosen]
    assert not {c["pid"] for c in clips} & test, "test player selected"
    assert {c["mirrored_per_clip"] for c in clips} == {False, True}
    return clips, [np.asarray(cache["sequences"][i]) for i in chosen]


def old_outputs(clips, seqs):
    from models.predict import clear_cache, predict, predict_batch
    clear_cache()
    out = {}
    for m in OLD_MODELS:
        res = predict_batch(seqs, [c["fps"] for c in clips], model=m)
        out[f"batch__{m}"] = np.array([[r["probabilities"][k] for k in D.CLASS_NAMES] for r in res])
        single = [predict(s, c["fps"], model=m) for s, c in zip(seqs, clips)]
        out[f"single__{m}"] = np.array([[r["probabilities"][k] for k in D.CLASS_NAMES] for r in single])
        out[f"mirrored__{m}"] = np.array([r["mirrored"] is True for r in res])
    return out


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def direct_streams(clips, manifest):
    """Training-time path: TennisStrokeDataset (cache -> preprocess_clip -> apply_streams in
    __getitem__), val role so no augmentation, then a forward pass through each checkpoint."""
    from models.train import load_checkpoint
    pids = sorted({c["pid"] for c in clips})
    per_arch = {}
    for m in manifest["models"]:
        d = m["data"]
        ds = D.TennisStrokeDataset("val", d["use_z"], d["handedness"], 0.0, participants=pids,
                                   streams=d["streams"])
        pos = {p: i for i, p in enumerate(ds.video_paths)}
        x = torch.stack([ds[pos[c["path"]]][0] for c in clips])
        assert x.shape[1:] == (64, 23, m["model_config"]["in_coords"]), x.shape
        net, ckpt = load_checkpoint(REPO / m["checkpoint"], "cpu")
        net.eval()
        with torch.inference_mode():
            p = torch.softmax(net(x), dim=1).numpy().astype(np.float64)
        per_arch.setdefault(m["architecture"], []).append(p)
    assert sorted(per_arch) == ["cnn1d", "stgcn"] and all(len(v) == 3 for v in per_arch.values())
    return 0.5 * np.mean(per_arch["cnn1d"], axis=0) + 0.5 * np.mean(per_arch["stgcn"], axis=0)


def main(mode):
    OUT.mkdir(parents=True, exist_ok=True)
    clips, seqs = select_clips()
    if mode == "before":
        assert not BEFORE.exists(), "before outputs already recorded"
        out = old_outputs(clips, seqs)
        np.savez(BEFORE, clips=json.dumps(clips), **out)
        print(f"recorded {BEFORE.relative_to(REPO)} for {len(clips)} clips:")
        for c in clips:
            print("  ", c)
        return

    from models.predict import CheckpointError, clear_cache, predict, predict_batch
    ok = True
    print(f"{len(clips)} training-split clips (no test player):")
    for c in clips:
        print(f"   {c['path']:40s} player {c['pid']}  {c['frames']:3d} frames  {c['fps']:4.1f} fps  "
              f"per-clip mirrored={c['mirrored_per_clip']}  ({c['label']})")

    # 1. existing options unchanged
    before = np.load(BEFORE)
    assert json.loads(str(before["clips"])) == clips, "clip selection changed"
    now = old_outputs(clips, seqs)
    print("\n1. existing options vs the outputs recorded with the unchanged predict.py")
    print("   (rf: RandomForest n_jobs=-1 sums tree probabilities in parallel, so even the unchanged HEAD\n"
          "    predict.py differs by ~1e-16 between runs; rf is checked to 1e-12 and same predicted class)")
    for k in sorted(now):
        same = np.array_equal(now[k], before[k])
        if same:
            print(f"   {k:20s} identical (bit-for-bit)")
            continue
        diff = float(np.abs(now[k].astype(float) - before[k].astype(float)).max())
        rf_ok = k.endswith("__rf") and diff < 1e-12 and (now[k].argmax(1) == before[k].argmax(1)).all()
        ok &= rf_ok
        print(f"   {k:20s} {'equal within 1e-12, same classes' if rf_ok else 'DIFFERENT'} (max abs diff {diff:.3g})")

    # 2. streams vs direct forward pass with the training-time stream code
    manifest = json.loads((REPO / "runs" / "final" / "manifest.json").read_text())
    clear_cache()
    res = predict_batch(seqs, [c["fps"] for c in clips], model="streams")
    p_pred = np.array([[r["probabilities"][k] for k in D.CLASS_NAMES] for r in res])
    p_single = np.array([[predict(s, c["fps"], model="streams")["probabilities"][k] for k in D.CLASS_NAMES]
                         for s, c in zip(seqs, clips)])
    p_direct = direct_streams(clips, manifest)
    d1, d2 = np.abs(p_pred - p_direct).max(), np.abs(p_single - p_direct).max()
    agree = (p_pred.argmax(1) == p_direct.argmax(1)).all()
    ok &= d1 < TOL and d2 < TOL and agree
    print("\n2. model='streams' vs direct forward pass (TennisStrokeDataset streams, 6 checkpoints, "
          "3 seeds averaged per architecture, then 50/50)")
    print(f"   predict_batch max abs diff {d1:.3g}; predict() max abs diff {d2:.3g} (tolerance {TOL:g}); "
          f"same predicted class on all clips: {agree}")
    mir = [r["mirrored"] for r in res]
    ok &= mir == [c["mirrored_per_clip"] for c in clips]
    print(f"   mirrored flags equal the per-clip handedness of each clip: {mir == [c['mirrored_per_clip'] for c in clips]}")
    print(f"   members: {res[0]['members']}; commit {res[0]['commit']}")
    for c, r in zip(clips, res):
        print(f"   {c['path']:40s} true {c['label']:24s} pred {r['stroke']:24s} p={r['probability']:.3f}")

    # 3. hash check: a wrong hash in the manifest is refused
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        bad = json.loads(json.dumps(manifest))
        for m in manifest["models"]:
            shutil.copy(REPO / m["checkpoint"], tmp / f"{m['name']}.pt")
        bad["models"][2]["sha256"] = "0" * 64
        (tmp / "manifest.json").write_text(json.dumps(bad))
        clear_cache()
        try:
            predict(seqs[0], clips[0]["fps"], model="streams", checkpoint_dir=tmp)
            refused = False
        except CheckpointError as e:
            refused = "sha256" in str(e)
            print(f"\n3. tampered manifest hash refused: {refused} ({str(e)[:110]}...)")
        ok &= refused
        (tmp / "manifest.json").write_text(json.dumps(manifest))
        clear_cache()
        flat = predict_batch(seqs, [c["fps"] for c in clips], model="streams", checkpoint_dir=tmp)
        same = np.array_equal(np.array([[r["probabilities"][k] for k in D.CLASS_NAMES] for r in flat]), p_pred)
        ok &= same
        print(f"   flat layout (<dir>/<name>.pt + manifest.json) gives identical outputs: {same}")
    clear_cache()
    print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main(sys.argv[1])

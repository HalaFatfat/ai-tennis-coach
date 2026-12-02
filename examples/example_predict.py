# How to call predict() – Person B
"""Classify one cleaned stroke with all four models ("streams" is the default).

    export TENNIS_DATA_ROOT=/path/to/AI-Tennis-Coach-Data
    python examples/example_predict.py                      # first clip under cleaned/
    python examples/example_predict.py cleaned/serve/p3_serve_s2.npz

A cleaned .npz (Part A output) holds "landmarks" (T, 23, 3) and "fps".
"streams" checkpoints are read from $TENNIS_FINAL_CHECKPOINTS or runs/final/
(with manifest.json); "cnn" / "stgcn" from $TENNIS_CHECKPOINTS or runs/b5/; the
RF from $TENNIS_DATA_ROOT/checkpoints/random_forest.joblib.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import CLEANED, DATA_ROOT  # noqa: E402
from models.predict import predict  # noqa: E402


def load_clip(arg=None):
    if arg is None:
        files = sorted(Path(CLEANED).rglob("*.npz"))
        if not files:
            sys.exit(f"No cleaned .npz files under {CLEANED}; set TENNIS_DATA_ROOT or pass a file path")
        path = files[0]
    else:
        path = Path(arg)
        if not path.is_file():
            path = Path(DATA_ROOT) / arg
    with np.load(path) as d:
        return path, np.asarray(d["landmarks"], dtype=np.float32), float(d["fps"])


def main():
    path, stroke, fps = load_clip(sys.argv[1] if len(sys.argv) > 1 else None)
    print(f"clip: {path.relative_to(CLEANED) if path.is_relative_to(CLEANED) else path}")
    print(f"      {stroke.shape[0]} frames at {fps:g} fps ({stroke.shape[0] / fps:.1f} s)\n")
    for model in ("streams", "cnn", "stgcn", "rf"):
        r = predict(stroke, fps, model=model)
        extra = (f"commit {r['commit'][:7]}, mirrored={r['mirrored']}" if r["commit"] else "Random Forest")
        print(f"[{model}] {r['stroke']} ({r['probability']:.1%})   {extra}")
        for t in r["top3"]:
            print(f"    {t['stroke']:<25s} {t['probability']:.3f}")
        print()


if __name__ == "__main__":
    main()

"""B6 - figures of the 6-family confusion matrices of the final model (streams).

    conda run -n tennis python -B evaluation/plot_b6_confusion.py

Reads the saved counts (no model is run):
  results/b6/confusion_reference/cv__streams.csv  (THETIS, pooled 5-fold CV, 1,631 clips)
  results/b6/confusion/streams__all.csv           (111 external clips)
Counts, drawn the same way as save_confusion() in models/evaluate.py.
Writes results/b6/figures/{thetis_cv,external}_streams_confusion.{pdf,png}.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import ConfusionMatrixDisplay  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
B6 = REPO / "results" / "b6"
OUT = B6 / "figures"
NAMES = {"forehand": "Forehand", "backhand": "Backhand", "serve": "Serve",
         "forehand_volley": "Forehand volley", "backhand_volley": "Backhand volley", "smash": "Smash"}
FIGURES = {
    "thetis_cv_streams_confusion": B6 / "confusion_reference" / "cv__streams.csv",
    "external_streams_confusion": B6 / "confusion" / "streams__all.csv",
}


def plot(csv, name):
    df = pd.read_csv(csv, index_col=0)
    fams = [c.removeprefix("pred_") for c in df.columns]
    if [r.removeprefix("true_") for r in df.index] != fams:
        raise SystemExit(f"STOP: row and column families differ in {csv}")
    cm = df.to_numpy()

    # same style as save_confusion() in models/evaluate.py
    fig, ax = plt.subplots(figsize=(4.2, 4.0))
    ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[NAMES[f] for f in fams]).plot(
        ax=ax, xticks_rotation=45, colorbar=False, cmap="Blues")
    plt.setp(ax.get_xticklabels(), ha="right", rotation_mode="anchor")
    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"{name}: n={cm.sum()}, accuracy={np.trace(cm) / cm.sum():.4f}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, csv in FIGURES.items():
        plot(csv, name)
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()

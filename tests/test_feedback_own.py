# Tests for C6 on our own videos (analysis/check_feedback_own.py) – Person C
# Run from the repo root:  python -m pytest tests/test_feedback_own.py -q

import ast
from pathlib import Path

import pandas as pd
import pytest

from analysis.check_feedback_own import FAMILY_CLASSES, prob_col, stroke_in_family
from analysis.feedback import STROKES


def test_family_mapping_matches_part_b():
    """The copy must equal models/families.py (read as text: importing it needs torch)."""
    tree = ast.parse(Path("models/families.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "FAMILY_CLASSES":
            assert ast.literal_eval(node.value) == FAMILY_CLASSES
            break
    else:
        pytest.fail("FAMILY_CLASSES not found in models/families.py")


def test_every_stroke_in_one_family():
    classes = [c for cs in FAMILY_CLASSES.values() for c in cs]
    assert sorted(classes) == sorted(STROKES)


def test_stroke_in_family_takes_best_class_of_that_family():
    p = pd.Series({prob_col(c): 0.0 for c in STROKES})
    p[prob_col("Forehand flat")] = 0.6      # best overall, but another family
    p[prob_col("Service kick")] = 0.3
    p[prob_col("Service slice")] = 0.1
    assert stroke_in_family(p, "serve") == "Service kick"
    assert stroke_in_family(p, "smash") == "Smash"   # one-class family


def test_prediction_columns_exist():
    preds = Path("results/b6/predictions/streams.csv")
    if not preds.exists():
        pytest.skip("B6 predictions not available")
    cols = pd.read_csv(preds, nrows=1).columns
    assert all(prob_col(c) in cols for c in STROKES)
    assert {"clip", "pred_class", "pred_class_prob"} <= set(cols)

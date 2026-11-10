# Tests for give_feedback() – Person C
# Run from the repo root:  python -m pytest tests/test_feedback.py -q
# Needs: cleaned/ data, results/c1_player_features.csv, results/c2_selected_features.json
# and references/ (python -m analysis.player_features / stats_tests / references).

import glob

import numpy as np
import pytest

from analysis.common import JOINT_IDS, mirror
from analysis.feedback import STROKES, give_feedback

CLIP = sorted(glob.glob("cleaned/flat_service/p15_*.npz"))  # p15 is a validation player


@pytest.fixture(scope="module")
def stroke():
    if not CLIP:
        pytest.skip("cleaned/ data not available")
    with np.load(CLIP[0]) as d:
        assert list(d["joint_ids"]) == JOINT_IDS
        return d["landmarks"], float(d["fps"])


def test_output_fields(stroke):
    seq, fps = stroke
    out = give_feedback(seq, "Service flat", fps)
    assert out["status"] in {"ok", "no_major_difference"}
    assert isinstance(out["sentence"], str) and out["sentence"]
    assert 0 <= out["frame"] < len(seq)
    assert out["player_pose"].shape == (23, 3)
    assert out["reference_pose"].shape == (23, 3)
    assert 0 <= out["expert_distance_percentile"] <= 100
    for item in out["feedback"]:
        assert abs(item["z"]) >= 2.0


def test_low_confidence_gives_no_feedback(stroke):
    seq, fps = stroke
    out = give_feedback(seq, "Service flat", fps, confidence=0.2)
    assert out["status"] == "uncertain_stroke"
    assert out["feedback"] == []


def test_mirrored_input_gives_same_feedback(stroke):
    """A left-handed version of the same swing must get the same advice."""
    seq, fps = stroke
    a = give_feedback(seq, "Service flat", fps)
    b = give_feedback(mirror(seq), "Service flat", fps, needs_mirror=not a["mirrored"])
    assert [x["feature"] for x in a["feedback"]] == [x["feature"] for x in b["feedback"]]
    assert a["sentence"] == b["sentence"]


def test_works_for_all_strokes(stroke):
    seq, fps = stroke
    for s in STROKES:  # wrong label on purpose: must not crash
        assert give_feedback(seq, s, fps)["sentence"]


@pytest.mark.parametrize("bad", [np.zeros((10, 33, 3)), np.zeros((3, 23, 3)),
                                 np.full((20, 23, 3), np.nan)])
def test_rejects_bad_input(bad):
    with pytest.raises(ValueError):
        give_feedback(bad, "Smash", 18)


def test_rejects_unknown_stroke(stroke):
    seq, fps = stroke
    with pytest.raises(ValueError):
        give_feedback(seq, "Tweener", fps)

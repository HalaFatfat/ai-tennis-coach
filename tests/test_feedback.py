# Tests for give_feedback() – Person C
# Run from the repo root:  python -m pytest tests/test_feedback.py -q
# Needs: cleaned/ data, results/c1_player_features.csv, results/c2_selected_features.json
# and references/ (python -m analysis.player_features / stats_tests / references).

import glob
import warnings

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


def test_thetis_rate_is_not_resampled(stroke):
    """THETIS clips (<= 24 fps) are measured at their own rate, as before."""
    seq, fps = stroke
    out = give_feedback(seq, "Service flat", fps)
    assert out["input_fps"] == fps and out["analysis_fps"] == fps


def test_high_fps_input_is_resampled_and_mapped_back(stroke):
    """A 60-fps version of the same swing gets the same advice, and every
    returned frame index refers to the 60-fps input."""
    from analysis.dtw_align import resample_fps
    seq, fps = stroke
    a = give_feedback(seq, "Service flat", fps)
    hi = resample_fps(seq, fps, 60.0)
    b = give_feedback(hi, "Service flat", 60.0, needs_mirror=a["mirrored"], image_size=(640, 480))
    assert b["input_fps"] == 60.0 and b["analysis_fps"] == 18.0
    assert b["status"] == a["status"]
    # Same main advice. Resampling 18 -> 60 -> 18 fps is not lossless, so a
    # borderline secondary flag (|z| near 2.0) may appear or vanish; on the
    # 284 validation clips the main feature matched in 97% of cases.
    assert b["feedback"][0]["feature"] == a["feedback"][0]["feature"]
    assert b["feedback"][0]["direction"] == a["feedback"][0]["direction"]
    assert abs(b["feedback"][0]["player_value"] - a["feedback"][0]["player_value"]) < 0.1 * max(
        1.0, abs(a["feedback"][0]["player_value"]))  # the value in the sentence moves only slightly
    assert 0 <= b["frame"] < len(hi) and 0 <= b["contact_frame"] < len(hi)
    assert abs(b["contact_frame"] - a["contact_frame"] * 60.0 / fps) <= 4
    assert np.allclose(b["player_pose"].shape, (23, 3))


# --- adopted method (single-stroke spread) and low-evidence strokes ---------

def test_default_is_single_spread_and_original_is_available(stroke):
    seq, fps = stroke
    new = give_feedback(seq, "Service flat", fps)
    old = give_feedback(seq, "Service flat", fps, spread="player")
    assert new["spread"] == "single" and old["spread"] == "player"
    # same features and directions can be flagged; only the z scale differs
    for item in new["feedback"]:
        assert abs(item["z"]) >= 2.0


def test_unknown_spread_rejected(stroke):
    seq, fps = stroke
    with pytest.raises(ValueError):
        give_feedback(seq, "Service flat", fps, spread="median")


@pytest.mark.parametrize("weak", ["Forehand slice", "Forehand volley", "Forehand open stance"])
def test_low_evidence_strokes_give_no_technique_feedback(stroke, weak):
    seq, fps = stroke  # the label decides; the movement itself does not matter here
    out = give_feedback(seq, weak, fps)
    assert out["status"] == "insufficient_evidence" and out["evidence"] == "low"
    assert out["feedback"] == []
    assert "isn't available yet" in out["sentence"]
    assert out["player_pose"].shape == (23, 3) and out["reference_pose"].shape == (23, 3)
    assert out["frame"] == out["contact_frame"]  # overlay shows contact, no claim


def test_low_evidence_override_for_research(stroke):
    seq, fps = stroke
    out = give_feedback(seq, "Forehand slice", fps, allow_low_evidence=True)
    assert out["status"] in {"ok", "no_major_difference"} and out["evidence"] == "low"


# --- evidence level, estimated contact, image_size warning -------------------

def test_items_carry_evidence_level(stroke):
    import analysis.feedback as fb
    seq, fps = stroke
    old = fb.Z_THRESHOLD
    fb.Z_THRESHOLD = 0.0  # make every beginner-direction feature an item
    try:
        main = give_feedback(seq, "Service flat", fps)        # C2: passed FDR
        expl = give_feedback(seq, "Forehand flat", fps)       # C2: fallback only
    finally:
        fb.Z_THRESHOLD = old
    assert main["feedback"] and all(x["evidence"] == "main" for x in main["feedback"])
    assert not main["sentence"].startswith(fb.EXPLORATORY_PREFIX)
    if expl["feedback"]:
        assert all(x["evidence"] == "exploratory" for x in expl["feedback"])
        assert expl["sentence"].startswith(fb.EXPLORATORY_PREFIX)


def test_phase_refers_to_estimated_contact(stroke):
    seq, fps = stroke
    out = give_feedback(seq, "Service flat", fps)
    for item in out["feedback"]:
        assert item["phase"].endswith("the estimated contact")
        assert " at contact" not in item["sentence"]


def test_warns_when_image_size_missing_for_phone_rate(stroke):
    from analysis.dtw_align import resample_fps
    seq, fps = stroke
    hi = resample_fps(seq, fps, 60.0)
    with pytest.warns(UserWarning, match="image_size"):
        give_feedback(hi, "Service flat", 60.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        give_feedback(hi, "Service flat", 60.0, image_size=(1920, 1080))
        give_feedback(seq, "Service flat", fps)  # THETIS rate: no warning


def _cut_around_peak(seq, fps, seconds):
    """Short clip centred on the fastest wrist frame, like many A8 clips."""
    speed = np.linalg.norm(np.diff(seq[:, 5:7, :2], axis=0), axis=-1).max(1)
    c, n = int(np.argmax(speed)) + 1, int(round(seconds * fps))
    a = max(0, min(len(seq) - n, c - n // 2))
    return seq[a:a + n]


def test_full_clip_keeps_window_features(stroke):
    seq, fps = stroke
    out = give_feedback(seq, "Service flat", fps)
    assert out["window_coverage"] == pytest.approx(1.0)
    assert out["skipped_features"] == []


def test_short_clip_skips_window_features(stroke):
    from analysis.feedback import WINDOW_FEATURES, _selected
    seq, fps = stroke
    short = _cut_around_peak(seq, fps, 1.0)
    out = give_feedback(short, "Service flat", fps)
    assert out["window_coverage"] < 0.9
    expected = [f for f in _selected()["Service flat"] if f in WINDOW_FEATURES]
    assert out["skipped_features"] == expected
    assert not {x["feature"] for x in out["feedback"]} & WINDOW_FEATURES
    if out["status"] == "no_major_difference" and expected:
        assert "doesn't show the whole swing" in out["sentence"]


def test_short_clip_rule_can_be_switched_off(stroke):
    seq, fps = stroke
    short = _cut_around_peak(seq, fps, 1.0)
    out = give_feedback(short, "Service flat", fps, min_window_coverage=0.0)
    assert out["skipped_features"] == []


def _prediction(**p):
    probs = {s: 0.0 for s in STROKES}
    probs.update(p)
    return {"probabilities": probs}


def test_feedback_from_prediction_uses_family_confidence(stroke):
    from analysis.feedback import feedback_from_prediction
    seq, fps = stroke
    # no single serve class reaches 50%, but the serve family does (0.6)
    pred = _prediction(**{"Service flat": 0.35, "Service kick": 0.25, "Smash": 0.4})
    out = feedback_from_prediction(seq, fps, pred)
    assert out["family"] == "serve" and out["stroke_type"] == "Service flat"
    assert out["family_confidence"] == pytest.approx(0.6)
    assert out["status"] != "uncertain_stroke"


def test_feedback_from_prediction_uncertain_family(stroke):
    from analysis.feedback import feedback_from_prediction
    seq, fps = stroke
    pred = _prediction(**{"Service flat": 0.4, "Smash": 0.35, "Backhand": 0.25})
    out = feedback_from_prediction(seq, fps, pred)
    assert out["status"] == "uncertain_stroke"
    assert "best guess: serve" in out["sentence"]

from copy import deepcopy

import cv2
import numpy as np
import pytest
from PIL import ImageDraw

from analysis import feedback
from analysis.common import J, mirror, square_units
from data_pipeline.clean import JOINT_IDS
from demo import overlay
from demo.overlay import (
    TimelineContext, _draw_pose, _pose, _project, map_feedback_frame, render_feedback,
)
from models.stgcn import mediapipe_edges


@pytest.fixture
def poses():
    pose = np.zeros((23, 3), dtype=np.float32)
    pose[:, 0] = np.linspace(-0.8, 0.8, len(pose))
    pose[:, 1] = np.linspace(-1.3, 1.3, len(pose))
    return pose


@pytest.fixture
def result(poses):
    return dict(status="ok", stroke_type="Forehand flat", sentence="Synthetic feedback (91\u00b0 vs 103\u00b0).",
                frame=2, reference_frame=8, contact_frame=3, mirrored=False,
                feedback=[dict(feature="racket_elbow_at_contact", frame=2)],
                player_pose=poses, reference_pose=poses * 0.9)


def test_canonical_anatomical_connections():
    assert J == {joint: i for i, joint in enumerate(JOINT_IDS)}
    assert JOINT_IDS == [0, *range(11, 33)]
    edges = {tuple(sorted(JOINT_IDS[i] for i in edge)) for edge in mediapipe_edges()}
    assert {(0, 11), (0, 12), (11, 12), (23, 24)} <= edges
    for side in (0, 1):
        assert {tuple(j + side for j in edge) for edge in (
            (11, 13), (13, 15), (11, 23), (23, 25), (25, 27), (27, 29), (29, 31),
            (15, 17), (15, 19), (15, 21),
        )} <= edges


def test_projection_shared_scale_orientation_and_missing_joints(poses):
    player = poses.copy()
    player[J[13], 2] = np.inf
    player[J[14]] = np.nan
    reasons = []
    parsed = _pose(player, "Player", reasons)
    assert reasons == ["Player pose has 2 missing joints"]
    a, b = _project((parsed, _pose(poses, "Expert", [])), 320, 260)
    assert J[13] not in a and J[14] not in a
    assert np.array_equal(a[J[11]], b[J[11]])
    assert a[J[11]][0] < a[J[12]][0] and a[J[11]][1] < a[J[12]][1]

    shape = np.zeros((23, 3))
    shape[1, :2], shape[2, :2] = (1, 0), (0, 1)
    first, second = _project((_pose(shape, "Player", []), _pose(shape * 2, "Expert", [])), 400, 260)
    dx = first[1][0] - first[0][0]
    assert dx == first[2][1] - first[0][1]
    assert abs((second[1][0] - second[0][0]) - 2 * dx) <= 1

    image = np.zeros((40, 40, 3), dtype=np.uint8)
    _draw_pose(image, {0: (5, 20), 2: (35, 20)}, [(0, 1), (1, 2)], (255, 255, 255), set())
    assert not image[:, 15:25].any()


@pytest.fixture
def timeline():
    return TimelineContext(np.array([0, 1, 3, 4, 5]), {
        "timestamps": [5.0, 5.04, 5.08, 5.12, 5.16, 5.20],
        "source_pts": [5.0, 5.04, 5.04, 5.09, 5.16],
        "source_end": 5.24,
        "source_left": [0, 1, 2, 3, 4, 4],
        "source_right": [0, 1, 3, 4, 4, 4],
    })


def test_vfr_mapping(timeline):
    exact = map_feedback_frame(1, 5, timeline)
    assert (exact.source_frame, exact.source_mapping, exact.timestamp_s) == (1, "exact", 5.04)
    bracket = map_feedback_frame(2, 5, timeline)
    assert (bracket.processing_frame, bracket.timestamp_s) == (3, 5.12)
    assert (bracket.source_frame, bracket.source_bracket, bracket.source_mapping) == (3, (3, 4), "bracket")
    assert bracket.source_frame_pts_s == 5.09
    assert bracket.source_bracket_pts_s == (5.09, 5.16)
    tail = map_feedback_frame(4, 5, timeline)
    assert (tail.source_frame, tail.source_mapping) == (4, "covering")
    processing_only = TimelineContext(timeline.stroke_to_processing,
                                      {"timestamps": timeline.processing["timestamps"]})
    assert map_feedback_frame(2, 5, processing_only).source_mapping == "unavailable"
    timeline.processing["source_right"][3] = 3
    with pytest.raises(ValueError, match="disagrees"):
        map_feedback_frame(2, 5, timeline)


def test_expanded_stroke_maps_from_nonzero_processing_frame(timeline):
    # A detector interval at [3, 5) was expanded by one frame at each end.
    expanded = TimelineContext(np.arange(2, 6), timeline.processing)
    first = map_feedback_frame(0, 4, expanded)
    assert (first.processing_frame, first.timestamp_s) == (2, 5.08)
    assert (first.source_frame, first.source_frame_pts_s) == (2, 5.04)
    assert (first.source_bracket, first.source_bracket_pts_s) == ((2, 3), (5.04, 5.09))
    assert first.source_mapping == "bracket"
    exact = map_feedback_frame(2, 4, expanded)
    assert (exact.processing_frame, exact.source_frame, exact.source_frame_pts_s) == (4, 4, 5.16)
    assert exact.source_mapping == "exact" and exact.source_bracket is None
    last = map_feedback_frame(3, 4, expanded)
    assert (last.processing_frame, last.timestamp_s, last.source_frame_pts_s) == (5, 5.20, 5.16)
    assert last.source_mapping == "covering"
    for invalid in ([2, 3, 4, 6], [2, 3, 3, 5], [2, 3, 4]):
        with pytest.raises(ValueError):
            map_feedback_frame(0, 4, TimelineContext(invalid, timeline.processing))


@pytest.mark.parametrize("frame", [-1, 5, 1.5, True])
def test_invalid_frame_rejected(result, frame):
    result["frame"] = frame
    with pytest.raises(ValueError, match="feedback frame"):
        render_feedback(result, stroke_frame_count=5)


def test_render_d7_interface_deterministic_and_saved(result, timeline, tmp_path):
    before = deepcopy(result)
    output = tmp_path / "synthetic.png"
    options = dict(stroke_frame_count=5, timeline=timeline, size=(870, 530))
    first = render_feedback(result, output_path=output, **options)
    second = render_feedback(result, **options)
    assert first.status == "comparison" and first.feedback_status == "ok"
    assert first.image.shape == (530, 870, 3)
    assert first.frame.processing_frame == 3
    assert first.frame.stroke_frame == 2
    assert first.reference_frame == 8 and first.contact_frame == 3
    assert first.highlighted_landmarks == (13,)
    np.testing.assert_array_equal(first.image, second.image)
    np.testing.assert_array_equal(first.image, cv2.imread(str(output)))
    assert result.keys() == before.keys()
    for key, prior in before.items():
        if isinstance(prior, np.ndarray):
            np.testing.assert_array_equal(result[key], prior)
        else:
            assert result[key] == prior


def test_render_handedness_and_feature_gating(result):
    result["mirrored"] = True
    right = render_feedback(result, stroke_frame_count=5)
    assert right.highlighted_landmarks == (14,)
    result["feedback"][0]["feature"] = "forward_swing_time"
    assert render_feedback(result, stroke_frame_count=5).highlighted_landmarks == ()
    result.update(status="insufficient_evidence", feedback=[dict(feature="knee_min", frame=2)])
    suppressed = render_feedback(result, stroke_frame_count=5)
    assert suppressed.status == "comparison" and suppressed.highlighted_landmarks == ()


@pytest.mark.parametrize(("mirrored", "racket", "free"), [(False, 15, 16), (True, 16, 15)])
def test_racket_and_free_wrist_highlighting(result, mirrored, racket, free):
    result["mirrored"] = mirrored
    for feature, expected in [("contact_height", racket), ("free_wrist_height_max", free)]:
        result["feedback"][0]["feature"] = feature
        rendered = render_feedback(result, stroke_frame_count=5)
        wrists = set(rendered.highlighted_landmarks) & {15, 16}
        assert wrists == {expected}


@pytest.fixture
def drawn_text(monkeypatch):
    calls = []
    original = ImageDraw.ImageDraw.text

    def record(draw, xy, text, *args, **kwargs):
        calls.append((xy, text, kwargs["font"]))
        return original(draw, xy, text, *args, **kwargs)

    monkeypatch.setattr(ImageDraw.ImageDraw, "text", record)
    return calls


@pytest.mark.parametrize(("status", "sentence"), [
    ("no_major_difference", "Your forehand is close to the expert reference."),
    ("insufficient_evidence", "There is insufficient evidence for reliable technique advice."),
])
def test_status_displays_original_sentence_without_correction(result, drawn_text, status, sentence):
    result.update(status=status, sentence=sentence)
    rendered = render_feedback(result, stroke_frame_count=5)
    labels = [text for _, text, _ in drawn_text]
    assert sentence in labels
    assert rendered.status == "comparison" and rendered.highlighted_landmarks == ()
    assert any("Insufficient evidence for technique feedback" in text for text in labels) == (
        status == "insufficient_evidence"
    )


def test_missing_reference_can_show_context_without_claiming_feedback_frame(result, drawn_text, timeline):
    result.update(status="missing_reference", frame=None, player_context_frame=1, contact_frame=None)
    rendered = render_feedback(result, stroke_frame_count=5, timeline=timeline)
    labels = [text for _, text, _ in drawn_text]
    assert rendered.status == "partial" and rendered.frame is None and rendered.reference_frame is None
    assert rendered.player_context.processing_frame == 1
    assert any("No highlighted frame | Player context: Stroke frame 1" in text for text in labels)
    assert any("Comparison unavailable" in text for text in labels)
    assert "Expert reference unavailable" in labels
    assert not np.any(np.all(rendered.image[300:, 480:] == overlay.REFERENCE_COLOR, axis=-1))
    assert np.any(np.all(rendered.image[300:, :480] == overlay.PLAYER_COLOR, axis=-1))
    assert rendered.highlighted_landmarks == ()


def test_long_feedback_fits_and_unusable_canvas_is_rejected(result, drawn_text):
    token = "W" * 78
    result["sentence"] = token + " Still shows the original angle (91\u00b0). " + "Wide wording. " * 12 + "END."
    render_feedback(result, stroke_frame_count=5, size=(640, 520))
    assert all(x + font.getlength(text) <= 624 for (x, _), text, font in drawn_text)
    lines = [text for _, text, _ in drawn_text]
    assert "".join(lines[1:]).startswith(token)
    assert any("91\u00b0" in line for line in lines) and any("END." in line for line in lines)
    for size in [(639, 400), (640, 399), (640.0, 520), (640,)]:
        with pytest.raises(ValueError, match="dimension|size|requires"):
            render_feedback(result, stroke_frame_count=5, size=size)
    result["sentence"] *= 15
    with pytest.raises(ValueError, match="too small for the feedback text"):
        render_feedback(result, stroke_frame_count=5, size=(640, 400))


def test_saving_errors_are_explicit(result, tmp_path):
    with pytest.raises(OSError, match="Could not encode visualization"):
        render_feedback(result, stroke_frame_count=5, output_path=tmp_path / "invalid.extension")
    with pytest.raises(FileNotFoundError):
        render_feedback(result, stroke_frame_count=5, output_path=tmp_path / "missing" / "preview.png")


def test_panel_insets_and_optional_confidence(result, drawn_text):
    result.update(family="forehand", family_confidence=.82)
    output = render_feedback(result, stroke_frame_count=5,
                             prediction={"stroke": "Forehand flat", "probability": .62})
    assert any("family 82.0%" in label and "class 62.0%" in label for _, label, _ in drawn_text)
    assert any("Feedback landmarks" in label for _, label, _ in drawn_text)
    for color in (overlay.PLAYER_COLOR, overlay.REFERENCE_COLOR):
        y, x = np.where(np.all(output.image == color, axis=2))
        assert x.min() >= 22 and x.max() < output.image.shape[1] - 20
        assert y.min() >= 20 and y.max() < output.image.shape[0] - 30
    drawn_text.clear()
    result.pop("family_confidence")
    render_feedback(result, stroke_frame_count=5)
    assert not any("%" in label for _, label, _ in drawn_text)


@pytest.mark.parametrize(("key", "value", "expected"), [
    ("player_pose", None, "Player pose unavailable"),
    ("player_pose", np.zeros((33, 3)), "Player pose must be a numeric 23 x 3 array"),
    ("player_pose", [[1, 2, 3], [4]], "Player pose must be a numeric 23 x 3 array"),
    ("reference_pose", np.full((23, 3), np.nan), "Expert reference pose has no finite joints"),
    ("reference_frame", None, "Expert reference unavailable"),
    ("frame", None, "Player feedback frame unavailable"),
    ("status", "missing_reference", "Expert reference unavailable"),
])
def test_unavailable_data(result, key, value, expected):
    result[key] = value
    output = render_feedback(result, stroke_frame_count=5)
    assert output.status == "partial" and expected in output.reasons


def test_actual_part_c_confidence_contract(poses):
    result = feedback.give_feedback(np.repeat(poses[None], 8, axis=0),
                                    "Forehand flat", 18, confidence=0.1)
    output = render_feedback(result, stroke_frame_count=8)
    assert output.feedback_status == "uncertain_stroke"
    assert output.status == "unavailable" and output.frame is None
    assert output.contact_frame is None and output.reference_frame is None


@pytest.mark.parametrize("needs_mirror", [False, True])
def test_part_c_aligned_pose_passed_directly(poses, monkeypatch, needs_mirror):
    # Exercise Part C's actual output construction with a synthetic reference in memory.
    stroke = np.repeat(poses[None], 12, axis=0)
    reference = poses.copy()
    reference[J[15], 0] += 1
    monkeypatch.setattr(feedback, "technique_features", lambda *args: ({}, (0, 4, 12)))
    monkeypatch.setattr(feedback, "_expert_stats", lambda: {"Forehand flat": {}})
    monkeypatch.setattr(feedback, "_sources", dict)
    monkeypatch.setattr(feedback, "_selected", dict)
    monkeypatch.setattr(feedback, "_reference", lambda _: {
        "mean_pose": np.repeat(reference[None], 12, axis=0),
        "expert_distances": np.array([1.0]),
    })
    result = feedback.give_feedback(stroke, "Forehand flat", 18, needs_mirror=needs_mirror)
    captured = []
    original = overlay._project

    def project(input_poses, width, height):
        captured.extend(pose[0] for pose in input_poses)
        return original(input_poses, width, height)

    monkeypatch.setattr(overlay, "_project", project)
    output = render_feedback(result, stroke_frame_count=12)
    assert output.status == "comparison" and output.frame.stroke_frame == 4
    np.testing.assert_array_equal(captured[0], square_units(stroke)[4, :, :2])
    aligned = mirror(reference[None])[0] if needs_mirror else reference
    np.testing.assert_array_equal(captured[1], aligned[:, :2])

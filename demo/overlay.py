"""Render Part C's selected poses for display without changing their coordinates."""

from dataclasses import dataclass
from numbers import Integral
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from analysis.common import J, OTHER, RACKET
from models.stgcn import mediapipe_edges


PLAYER_COLOR = (215, 145, 52)
REFERENCE_COLOR = (90, 181, 100)
HIGHLIGHT_COLOR = (65, 197, 255)
POSE_STATUSES = {"ok", "no_major_difference", "insufficient_evidence", "missing_reference"}


@dataclass(frozen=True)
class TimelineContext:
    """Map each frame passed to Part C to its original D3 processing index.

    processing uses the D3 keys timestamps, and optionally source_pts,
    source_end, source_left and source_right. All timestamps share a PTS clock.
    """

    stroke_to_processing: np.ndarray
    processing: dict


@dataclass(frozen=True)
class FrameLocation:
    stroke_frame: int
    processing_frame: int | None = None
    timestamp_s: float | None = None
    source_frame: int | None = None
    source_bracket: tuple[int, int] | None = None
    source_mapping: str = "unavailable"
    source_frame_pts_s: float | None = None
    source_bracket_pts_s: tuple[float, float] | None = None


@dataclass(frozen=True)
class Visualization:
    image: np.ndarray  # uint8 BGR
    status: str
    feedback_status: str
    frame: FrameLocation | None
    reference_frame: int | None
    contact_frame: int | None
    reasons: tuple[str, ...]
    highlighted_landmarks: tuple[int, ...]
    player_context: FrameLocation | None = None


def _index(value, name, count=None):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f"Invalid {name}: {value!r}")
    if count is not None and value >= count:
        raise ValueError(f"{name} lies outside its timeline")
    return int(value)


def _timestamps(values, name, *, strict=False):
    pts = np.asarray(values, dtype=float)
    if pts.ndim != 1 or not len(pts) or not np.isfinite(pts).all():
        raise ValueError(f"Invalid {name}")
    if np.any(pts[1:] < pts[:-1]) or (strict and np.any(pts[1:] == pts[:-1])):
        raise ValueError(f"Unordered {name}")
    return pts


def map_feedback_frame(frame, stroke_frame_count, timeline=None):
    """Resolve a stroke-local index using actual timestamps, including on VFR."""
    count = _index(stroke_frame_count, "stroke frame count")
    local = _index(frame, "feedback frame", count)
    if timeline is None:
        return FrameLocation(local)

    indices = np.asarray(timeline.stroke_to_processing)
    if (indices.shape != (count,) or indices.dtype.kind not in "iu"
            or np.any(indices[1:] <= indices[:-1])):
        raise ValueError("Invalid stroke-to-processing frame map")
    data = timeline.processing
    grid = _timestamps(data.get("timestamps"), "processing timestamps", strict=True)
    _index(indices[0], "first processing frame", len(grid))
    _index(indices[-1], "last processing frame", len(grid))
    processing_frame = int(indices[local])
    timestamp = float(grid[processing_frame])
    if "source_pts" not in data:
        return FrameLocation(local, processing_frame, timestamp)

    source = _timestamps(data["source_pts"], "source PTS")
    end = float(data["source_end"]) if "source_end" in data else None
    if (timestamp < source[0] or (end is None and timestamp > source[-1])
            or (end is not None and (not np.isfinite(end) or end <= source[-1] or timestamp >= end))):
        raise ValueError("Processing timestamp lies outside source bounds")

    # Match D3's 1 ns tolerance and first-duplicate choice for exact samples.
    right = int(np.searchsorted(source, timestamp, side="left"))
    candidate = min(right, len(source) - 1)
    if abs(source[candidate] - timestamp) <= 1e-9:
        left = right = candidate
        mapping = "exact"
    elif right == len(source):
        left = right = len(source) - 1
        mapping = "covering"
    else:
        left = right - 1
        mapping = "bracket"

    if "source_left" in data or "source_right" in data:
        for key, expected in (("source_left", left), ("source_right", right)):
            values = np.asarray(data.get(key))
            if values.shape != grid.shape or _index(values[processing_frame], key, len(source)) != expected:
                raise ValueError(f"{key} disagrees with the source timestamps")

    bracket = (left, right) if mapping == "bracket" else None
    bracket_pts = (float(source[left]), float(source[right])) if bracket else None
    return FrameLocation(local, processing_frame, timestamp, left, bracket, mapping,
                         float(source[left]), bracket_pts)


def _pose(value, name, reasons):
    if value is None:
        reasons.append(f"{name} pose unavailable")
        return None
    try:
        pose = np.asarray(value)
    except (TypeError, ValueError):
        pose = None
    if pose is None or pose.shape != (len(J), 3) or pose.dtype.kind not in "fiu":
        reasons.append(f"{name} pose must be a numeric 23 x 3 array")
        return None
    valid = np.isfinite(pose).all(axis=1)
    if not valid.any():
        reasons.append(f"{name} pose has no finite joints")
        return None
    if not valid.all():
        reasons.append(f"{name} pose has {int((~valid).sum())} missing joints")
    return pose[valid, :2], np.flatnonzero(valid)


def _highlight_ids(result):
    items = result.get("feedback") or []
    if result["status"] != "ok" or not items or items[0].get("frame") != result.get("frame"):
        return ()
    feature = items[0].get("feature")
    bilateral = {
        "knee_at_contact": (25, 26), "knee_min": (25, 26),
        "stance_width_at_contact": (27, 28), "shoulder_turn": (11, 12),
        "hip_turn": (23, 24), "trunk_lean_at_contact": (11, 12, 23, 24),
    }
    if feature in bilateral:
        return bilateral[feature]
    mirrored = result.get("mirrored")
    if not isinstance(mirrored, (bool, np.bool_)):
        return ()
    racket, free = (OTHER, RACKET) if mirrored else (RACKET, OTHER)
    unilateral = {
        "racket_elbow_at_contact": (racket["elbow"],),
        "racket_elbow_min": (racket["elbow"],),
        "racket_elbow_rom": (racket["elbow"],),
        "racket_shoulder_at_contact": (racket["shoulder"],),
        "racket_shoulder_max": (racket["shoulder"],),
        "contact_height": (racket["shoulder"], racket["wrist"]),
        "free_wrist_height_max": (free["wrist"],),
        "peak_swing_speed": (racket["wrist"], racket["elbow"]),
    }
    return unilateral.get(feature, ())


def _project(poses, width, height):
    """Fit both poses to common bounds with one positive scale for x and y."""
    points = np.concatenate([pose[0] for pose in poses if pose is not None]).astype(float)
    extent = max(1.0, float(np.abs(points).max()))
    # Scale before computing the bounds to avoid overflow for finite outliers.
    low = np.minimum((points / extent).min(axis=0), -1 / extent)
    high = np.maximum((points / extent).max(axis=0), 1 / extent)
    scale = min((width - 48) / (high[0] - low[0]), (height - 48) / (high[1] - low[1]))
    center = (low + high) / 2
    return [
        {} if pose is None else dict(zip(
            pose[1], np.rint((pose[0] / extent - center) * scale + (width / 2, height / 2)).astype(int)
        ))
        for pose in poses
    ]


def _draw_pose(image, points, edges, color, highlights):
    for a, b in edges:
        if a in points and b in points:
            cv2.line(image, points[a], points[b], color, 2, cv2.LINE_AA)
    for index, point in points.items():
        if index in highlights:
            cv2.circle(image, point, 8, HIGHLIGHT_COLOR, 2, cv2.LINE_AA)
        cv2.circle(image, point, 4, color, -1, cv2.LINE_AA)


def _frame_text(frame, reference, contact):
    fields = []
    if frame is not None:
        fields.append(f"Stroke frame {frame.stroke_frame}")
        if frame.processing_frame is not None:
            fields.append(f"Processing frame {frame.processing_frame} at {frame.timestamp_s:.6f} s PTS")
        if frame.source_bracket is not None:
            fields.append("Source bracket {}-{} (approximate)".format(*frame.source_bracket))
        elif frame.source_frame is not None:
            fields.append(f"Source frame {frame.source_frame} ({frame.source_mapping})")
    if reference is not None:
        fields.append(f"Expert frame {reference}")
    if contact is not None:
        fields.append(f"Estimated contact frame {contact}")
    return " | ".join(fields) or "No highlighted frame"


def _wrap_text(text, font, width):
    """Wrap to measured pixel widths, including unbroken words."""
    for paragraph in text.splitlines():
        while font.getlength(paragraph) > width:
            end, high = 1, len(paragraph)
            while high - end > 1:
                mid = (end + high) // 2
                if font.getlength(paragraph[:mid]) <= width:
                    end = mid
                else:
                    high = mid
            boundary = paragraph.rfind(" ", 0, end + 1)
            if boundary > 0:
                end = boundary
            yield paragraph[:end]
            paragraph = paragraph[end:].lstrip(" ")
        if paragraph:
            yield paragraph


def render_feedback(result, *, stroke_frame_count, stroke_label=None, timeline=None,
                    size=(960, 600), output_path=None, prediction=None):
    """Render a Part C result using zero-based indices.

    Part C raises FileNotFoundError for missing references. A caller that
    handles that exception can pass status="missing_reference" and its own
    explanatory sentence. A verified contextual pose can be supplied as
    player_pose with player_context_frame when no feedback frame was selected.
    Any supplied pose must already be in Part C display units.
    """
    if not isinstance(size, (tuple, list)) or len(size) != 2:
        raise ValueError("Image size must be a (width, height) pair")
    width, height = (_index(value, "image dimension") for value in size)
    if width < 640 or height < 400:
        raise ValueError("Visualization requires at least 640 x 400 pixels")
    count = _index(stroke_frame_count, "stroke frame count")
    if not count:
        raise ValueError("Stroke frame count must be positive")
    status = result["status"]
    if status not in POSE_STATUSES | {"uncertain_stroke"}:
        raise ValueError(f"Unknown Part C feedback status: {status!r}")

    reasons = []
    frame = reference = contact = player = expert = player_context = None
    if status in POSE_STATUSES:
        if result.get("frame") is None:
            reasons.append("Player feedback frame unavailable")
            if status == "missing_reference" and result.get("player_context_frame") is not None:
                player_context = map_feedback_frame(result["player_context_frame"], count, timeline)
                player = _pose(result.get("player_pose"), "Player", reasons)
        else:
            frame = map_feedback_frame(result["frame"], count, timeline)
            player = _pose(result.get("player_pose"), "Player", reasons)
        if result.get("contact_frame") is not None:
            contact = _index(result["contact_frame"], "estimated contact frame", count)
        if status == "missing_reference" or result.get("reference_frame") is None:
            reasons.append("Expert reference unavailable")
        else:
            reference = _index(result["reference_frame"], "expert reference frame")
            expert = _pose(result.get("reference_pose"), "Expert reference", reasons)
    else:
        reasons.append("Comparison withheld by Part C")

    highlights = _highlight_ids(result) if frame is not None and player is not None else ()
    label = result.get("stroke_type") or stroke_label or "Stroke type unavailable"
    summary = {"ok": "Technique feedback", "no_major_difference": "No major difference",
               "insufficient_evidence": "Insufficient evidence for technique feedback",
               "uncertain_stroke": "Stroke uncertain · Feedback withheld",
               "missing_reference": "Expert reference unavailable"}[status]
    if player is None or expert is None:
        summary += " | Comparison unavailable"
    sentence = result.get("sentence") or ""
    # DejaVu Sans ships with Matplotlib and supports Part C's degree signs.
    font_path = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"
    font = ImageFont.truetype(str(font_path), 16)
    title = ImageFont.truetype(str(font_path.with_name("DejaVuSans-Bold.ttf")), 24)
    frame_text = _frame_text(frame, reference, contact)
    if player_context is not None:
        frame_text += f" | Player context: {_frame_text(player_context, None, None)}"
    confidence = []
    if result.get("family") and result.get("family_confidence") is not None:
        confidence.append(f'{result["family"].replace("_", " ").title()} family {result["family_confidence"]:.1%}')
    if prediction and prediction.get("stroke") and prediction.get("probability") is not None:
        confidence.append(f'{prediction["stroke"]} class {prediction["probability"]:.1%}')
    lines = []
    for value, style, color in (
        (label, title, (239, 245, 252)), (sentence, font, (224, 233, 246)),
        (summary, font, (116, 209, 232)), ("  |  ".join(confidence), font, (170, 193, 216)),
        (frame_text, font, (170, 193, 216)), *((r, font, (170, 193, 216)) for r in reasons),
        ("Amber rings · Feedback landmarks" if highlights else "", font, HIGHLIGHT_COLOR[::-1]),
    ):
        lines.extend((line, style, color) for line in _wrap_text(value, style, width - 48))
    y = 20 + sum(style.size + 6 for _, style, _ in lines)
    if height - y < 130:
        raise ValueError("Output dimensions are too small for the feedback text")
    image = np.full((height, width, 3), (29, 22, 15), dtype=np.uint8)
    panel_width = (width - 60) // 2
    offsets = (22, 38 + panel_width)
    panel_top = y + 42
    panel_height = height - panel_top - 20
    for x in offsets:
        cv2.rectangle(image, (x, y), (x + panel_width - 1, height - 20), (48, 36, 26), -1)
    if player is not None or expert is not None:
        projected = _project((player, expert), panel_width, panel_height)
        edges = mediapipe_edges()
        for i, (points, color) in enumerate(zip(projected, (PLAYER_COLOR, REFERENCE_COLOR))):
            x = offsets[i]
            panel = image[panel_top:panel_top + panel_height, x:x + panel_width]
            _draw_pose(panel, points, edges, color, {J[joint] for joint in highlights})
    canvas = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(canvas)
    cursor = 16
    for line, style, color in lines:
        draw.text((24, cursor), line, font=style, fill=color)
        cursor += style.size + 6
    draw.text((offsets[0] + 14, y + 10), "Player" if player is not None else "Player unavailable",
              font=font, fill=PLAYER_COLOR[::-1])
    draw.text((offsets[1] + 14, y + 10), "Normalized expert reference" if expert is not None
              else "Expert reference unavailable", font=font, fill=REFERENCE_COLOR[::-1])
    image = cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)
    if output_path is not None:
        path = Path(output_path)
        try:
            ok, encoded = cv2.imencode(path.suffix, image)
        except cv2.error as error:
            raise OSError(f"Could not encode visualization for {path}") from error
        if not ok:
            raise OSError(f"Could not save visualization to {path}")
        path.write_bytes(encoded.tobytes())
    if player is not None and expert is not None:
        visualization_status = "partial" if reasons else "comparison"
    else:
        visualization_status = "partial" if player is not None or expert is not None else "unavailable"
    return Visualization(image, visualization_status, status, frame, reference, contact,
                         tuple(reasons), highlights, player_context)

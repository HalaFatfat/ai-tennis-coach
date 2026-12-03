# C5 – give_feedback(stroke, stroke_type, fps) – Person C
#
# Input
#   stroke       cleaned landmarks of ONE stroke, shape (T, 23, 3), joint order
#                [0] + list(range(11, 33)), hip-centred and torso-scaled
#                (i.e. the output of data_pipeline.clean / preprocess_full,
#                NOT the 64-frame prepare_stroke version). A little idle time
#                before/after the swing is fine.
#   stroke_type  one of the 12 THETIS labels, e.g. "Forehand flat"
#   fps          real frame rate of the video
#   confidence   optional classifier confidence (0–1). Below MIN_CONFIDENCE
#                no technique feedback is given (wrong stroke type ->
#                wrong reference -> misleading feedback).
#   needs_mirror optional: True/False if the player's racket arm is known,
#                None = detect it from this stroke.
#   image_size   (width, height) of the source video; THETIS = (640, 480).
#                Leave it out for strokes from Part A's pipeline: A8 converts new
#                videos to THETIS proportions (x * (W/H) / (640/480), agreed in the
#                Part B report), so 640x480 is then correct. Pass the real size ONLY
#                for landmarks that skipped that conversion, or they would be
#                corrected twice / not at all. If omitted for a video above
#                MAX_NATIVE_FPS, a reminder warning is raised.
#
# Output: dict (see give_feedback docstring). Main fields:
#   status     "ok" | "no_major_difference" | "uncertain_stroke"
#   sentence   one feedback sentence for the player
#   feedback   list of flagged differences, largest first
#   frame      frame index in the INPUT stroke for the overlay
#   player_pose / reference_pose   (23, 3) poses for the side-by-side overlay,
#              both in the input's orientation, hip-centred, torso-scaled
#
# How it decides:
#   1. measure the C1 technique features of the stroke;
#   2. for each feature C2 selected for this stroke, compare with the
#      TRAINING experts' per-player values: robust z = (value − expert
#      median) / scale, scale = max(1.4826 × MAD, IQR / 1.349, 1e-6)
#      (the IQR term guards against a near-zero MAD);
#   3. flag a feature only if |z| ≥ Z_THRESHOLD AND the difference goes in
#      the beginner direction (towards the beginner median);
#   4. the largest flagged z becomes the main sentence; the moment it refers
#      to is mapped onto the expert reference with DTW for the overlay.

import json
import warnings
from functools import lru_cache

import numpy as np
import pandas as pd

from analysis.common import (
    J, RACKET, OTHER, OVERHEAD, THETIS_IMAGE_SIZE, WINDOW_GROUNDSTROKE, WINDOW_OVERHEAD,
    canonicalize, detect_racket_side, mirror, square_units,
)
from analysis.dtw_align import TARGET_FPS, align, frame_features, resample_fps
from analysis.player_features import FEATURES, angle, technique_features, width
from analysis.references import load_reference

Z_THRESHOLD = 2.0  # robust z; ~outside 95% of training experts (chosen on validation, see C6)
MIN_CONFIDENCE = 0.5
# Inputs above this frame rate are resampled to TARGET_FPS (18) before any
# measurement. THETIS clips are 8–19 fps, so they are never resampled and
# their results are unchanged. Speeds are frame-to-frame differences, so at
# 30/60 fps the same landmark jitter produces larger speeds and noisier
# peak/contact detection than the THETIS experts were measured with.
MAX_NATIVE_FPS = 24.0

# Short clips. Features below are a min/max/range or a time over the WHOLE swing
# window (1.0 s before to 0.6 s after peak racket speed; 1.5 s before for
# serve/smash). When the clip ends before the window does, they are measured on
# part of the swing only and look wrong (e.g. less shoulder turn because the
# backswing is missing). Cutting THETIS test clips to 1 s made experts get
# feedback they did not get on the full clip, almost always from these
# features. They are skipped when less than MIN_WINDOW_COVERAGE of the window
# is in the clip; features measured AT contact are kept.
WINDOW_FEATURES = {
    "racket_elbow_min", "racket_elbow_rom", "racket_shoulder_max", "free_wrist_height_max",
    "knee_min", "shoulder_turn", "hip_turn", "forward_swing_time",
}
MIN_WINDOW_COVERAGE = 0.9


def window_coverage(start, end, fps, stroke_type):
    """Fraction of the intended swing window that is inside the clip (1.0 = complete)."""
    pre, post = WINDOW_OVERHEAD if stroke_type in OVERHEAD else WINDOW_GROUNDSTROKE
    intended = int(round(pre * fps)) + int(round(post * fps)) + 1
    return min(1.0, (end - start) / intended)


# Expert spread used in the robust z (see cross-validation, results/cv/):
#   "single" (default) – spread of training experts' SINGLE strokes. Feedback is
#            given on one stroke, which varies more than a player's median.
#   "player" – original method: spread of training experts' per-player medians.
#            Kept so the original C6 results stay reproducible.
SPREADS = ("single", "player")

# Strokes for which technique feedback is withheld by default. Rule fixed in
# advance (same bar as C2's medium effect): in 5-fold leave-players-out CV the
# player-level separation of flag rates between beginners and experts had
# Cliff's delta < 0.33 (forehand slice −0.02, forehand volley +0.09, forehand
# open stance +0.25). This list was chosen on the CV data and must be
# re-checked on new data (our own recordings).
LOW_EVIDENCE_STROKES = ("Forehand slice", "Forehand volley", "Forehand open stance")
LOW_EVIDENCE_SENTENCE = (
    "Technique feedback for the {stroke} isn't available yet: in our evaluation, "
    "the measured movements did not reliably tell experts from beginners for this stroke. "
    "The expert pose is shown for comparison only.")
MAX_ITEMS = 3

STROKES = [
    "Backhand", "Backhand slice", "Backhand volley", "Backhand with two hands",
    "Forehand flat", "Forehand open stance", "Forehand slice", "Forehand volley",
    "Service flat", "Service kick", "Service slice", "Smash",
]

# Stroke families, copied from models.families.FAMILY_CLASSES (importing that
# module needs torch). tests/test_feedback_own.py checks the two stay identical.
FAMILY_CLASSES = {
    "forehand": ("Forehand flat", "Forehand open stance", "Forehand slice"),
    "backhand": ("Backhand", "Backhand slice", "Backhand with two hands"),
    "serve": ("Service flat", "Service kick", "Service slice"),
    "forehand_volley": ("Forehand volley",),
    "backhand_volley": ("Backhand volley",),
    "smash": ("Smash",),
}
FAMILY_OF_CLASS = {c: fam for fam, classes in FAMILY_CLASSES.items() for c in classes}

# feature: (sentence if player value is HIGHER, sentence if LOWER)
# {v} = player value, {e} = expert median (already formatted with unit)
TEMPLATES = {
    "racket_elbow_at_contact": (
        "your racket arm is straighter around the estimated contact than the experts' ({v} vs {e})",
        "your racket elbow is more bent around the estimated contact than the experts' ({v} vs {e})"),
    "racket_elbow_min": (
        "your racket elbow never bends as much as the experts' during the swing (smallest angle {v} vs {e})",
        "your racket elbow bends more than the experts' during the swing (smallest angle {v} vs {e})"),
    "racket_elbow_rom": (
        "your racket elbow opens and closes more than the experts' (range {v} vs {e})",
        "your racket elbow moves less than the experts' (range {v} vs {e})"),
    "racket_shoulder_at_contact": (
        "your racket arm is lifted further from your body around the estimated contact than the experts' ({v} vs {e})",
        "your racket arm stays closer to your body around the estimated contact than the experts' ({v} vs {e})"),
    "racket_shoulder_max": (
        "you lift your racket arm higher than the experts ({v} vs {e})",
        "you don't lift your racket arm as high as the experts ({v} vs {e})"),
    "contact_height": (
        "you hit the ball higher relative to your shoulder than the experts ({v} vs {e})",
        "you hit the ball lower relative to your shoulder than the experts ({v} vs {e})"),
    "free_wrist_height_max": (
        "your free hand goes higher than the experts' ({v} vs {e})",
        "your free (non-racket) hand doesn't go as high as the experts' ({v} vs {e})"),
    "knee_at_contact": (
        "your legs are straighter around the estimated contact than the experts' (knee angle {v} vs {e})",
        "your knees are more bent around the estimated contact than the experts' (knee angle {v} vs {e})"),
    "knee_min": (
        "you don't bend your knees as deeply as the experts (deepest knee angle {v} vs {e})",
        "you bend your knees more deeply than the experts (deepest knee angle {v} vs {e})"),
    "stance_width_at_contact": (
        "your feet are wider apart around the estimated contact than the experts' ({v} vs {e})",
        "your feet are closer together around the estimated contact than the experts' ({v} vs {e})"),
    "shoulder_turn": (
        "you turn your shoulders less than the experts (turn ratio {v} vs {e}; lower = more turn)",
        "you turn your shoulders more than the experts (turn ratio {v} vs {e}; lower = more turn)"),
    "hip_turn": (
        "you turn your hips less than the experts (turn ratio {v} vs {e}; lower = more turn)",
        "you turn your hips more than the experts (turn ratio {v} vs {e}; lower = more turn)"),
    "trunk_lean_at_contact": (
        "you lean your upper body more around the estimated contact than the experts ({v} vs {e})",
        "you stay more upright around the estimated contact than the experts ({v} vs {e})"),
    "peak_swing_speed": (
        "you swing faster than the experts ({v} vs {e})",
        "your swing is slower than the experts' (peak speed {v} vs {e})"),
    "forward_swing_time": (
        "your forward swing takes longer than the experts' ({v} vs {e})",
        "your forward swing is shorter than the experts' ({v} vs {e})"),
}

UNITS = {"deg": "{:.0f}°", "torso": "{:.2f} torso lengths", "ratio": "{:.2f}",
         "torso/s": "{:.1f} torso lengths/s", "s": "{:.2f} s"}


@lru_cache(maxsize=1)
def _expert_stats():
    """Per stroke and feature: expert median, robust scales, beginner median (training only).

    "scale" = spread of experts' per-player medians (original method),
    "scale_single" = spread of experts' single strokes (default since CV).
    """
    players = pd.read_csv("results/c1_player_features.csv")
    train = players[players["split"] == "train"]
    strokes = pd.read_csv("results/c1_stroke_features.csv")
    train_expert_strokes = strokes[(strokes["split"] == "train") & (strokes["skill_level"] == "expert")]
    stats = {}
    for stroke, g in train.groupby("stroke_type"):
        exp, beg = g[g["skill_level"] == "expert"], g[g["skill_level"] == "beginner"]
        stats[stroke] = {}
        for f in FEATURES:
            e = exp[f].values
            med = float(np.median(e))
            mad = float(np.median(np.abs(e - med))) * 1.4826
            iqr_scale = float(np.subtract(*np.percentile(e, [75, 25]))) / 1.349
            scale = max(mad, iqr_scale, 1e-6)
            single = train_expert_strokes.loc[train_expert_strokes["stroke_type"] == stroke, f].values
            s_med = float(np.median(single))
            scale_single = max(float(np.median(np.abs(single - s_med))) * 1.4826,
                               float(np.subtract(*np.percentile(single, [75, 25]))) / 1.349, 1e-6)
            stats[stroke][f] = {
                "expert_median": med, "scale": scale, "scale_single": scale_single,
                "expert_q25": float(np.percentile(e, 25)),
                "expert_q75": float(np.percentile(e, 75)),
                "beginner_median": float(np.median(beg[f].values)),
            }
    return stats


@lru_cache(maxsize=1)
def _selected():
    with open("results/c2_selected_features.json") as f:
        return {k: [x["feature"] for x in v["features"]] for k, v in json.load(f).items()}


@lru_cache(maxsize=1)
def _sources():
    """Per stroke: "fdr" (passed C2's FDR test) or "fallback" (uncorrected, exploratory)."""
    with open("results/c2_selected_features.json") as f:
        return {k: v["source"] for k, v in json.load(f).items()}


EXPLORATORY_PREFIX = "Possibly worth checking (weaker evidence for this stroke): "


@lru_cache(maxsize=None)
def _reference(stroke_type):
    return load_reference(stroke_type)


def _fmt(value, feature):
    return UNITS[FEATURES[feature][1]].format(value)


def _phase(frame, contact, fps):
    dt = (frame - contact) / fps
    if dt < -0.15:
        return "before the estimated contact"
    if dt > 0.15:
        return "after the estimated contact"
    return "around the estimated contact"


def _moment(seq, feature, start, contact, end):
    """Frame (in seq) a feature refers to: contact, or where its min/max happens."""
    w = seq[start:end]
    R, O = RACKET, OTHER
    if feature in ("racket_elbow_min",):
        return start + int(np.argmin(angle(w, R["shoulder"], R["elbow"], R["wrist"])))
    if feature in ("racket_elbow_rom",):
        return start + int(np.argmin(angle(w, R["shoulder"], R["elbow"], R["wrist"])))
    if feature == "racket_shoulder_max":
        return start + int(np.argmax(angle(w, R["elbow"], R["shoulder"], R["hip"])))
    if feature == "free_wrist_height_max":
        return start + int(np.argmax(w[:, J[O["shoulder"]], 1] - w[:, J[O["wrist"]], 1]))
    if feature == "knee_min":
        k = angle(w, R["hip"], R["knee"], R["ankle"]) + angle(w, O["hip"], O["knee"], O["ankle"])
        return start + int(np.argmin(k))
    if feature == "shoulder_turn":
        return start + int(np.argmin(width(w, 11, 12)))
    if feature == "hip_turn":
        return start + int(np.argmin(width(w, 23, 24)))
    return contact


def _sentence(text, phase, feature):
    """Prefix the phase unless the text already says when (contact is only estimated)."""
    if "estimated contact" in text or phase == "around the estimated contact" or feature in (
            "racket_elbow_rom", "peak_swing_speed", "forward_swing_time"):
        return text[0].upper() + text[1:] + "."
    return f"{phase.capitalize()}, {text}."


def give_feedback(stroke, stroke_type, fps, confidence=None, needs_mirror=None,
                  image_size=None, spread="single", allow_low_evidence=False,
                  min_window_coverage=MIN_WINDOW_COVERAGE):
    """Compare one stroke with the expert reference and describe the main difference.

    Returns a dict:
      status          "ok", "no_major_difference", "uncertain_stroke" or
                      "insufficient_evidence" (LOW_EVIDENCE_STROKES: no technique
                      feedback; overlay poses at contact are still returned)
      stroke_type     as given
      sentence        text for the player
      feedback        list of {feature, description, player_value, expert_median,
                      expert_q25, expert_q75, z, direction, phase, frame, sentence,
                      evidence}, largest |z| first (at most MAX_ITEMS).
                      item evidence: "main" = the stroke's features passed C2's
                      FDR test; "exploratory" = C2 fallback features (uncorrected
                      p < 0.05, e.g. forehand flat); the main sentence then starts
                      with EXPLORATORY_PREFIX. phase is relative to the ESTIMATED
                      contact ("before/around/after the estimated contact").
      frame           frame index in the input stroke shown in the overlay
      reference_frame matching frame of the expert reference (reference fps = 18)
      player_pose     (23, 3) input pose at `frame`
      reference_pose  (23, 3) expert pose at `reference_frame`, mirrored to
                      match the player's racket side
      contact_frame   estimated contact frame in the input stroke
      dtw_distance    whole-swing distance to the reference
      expert_distance_percentile  % of training expert swings that are closer
                      to the reference than this one (0 = like the best experts)
      mirrored        whether the stroke was mirrored internally
      evidence        stroke-level: "ok", or "low" (stroke in LOW_EVIDENCE_STROKES)
      window_coverage fraction of the swing window inside the clip (1.0 = whole swing)
      skipped_features  selected features not checked because the clip is too
                      short for them (coverage < MIN_WINDOW_COVERAGE; see WINDOW_FEATURES)
      spread          which expert spread was used ("single" or "player")
      input_fps / analysis_fps  frame rate given / used for measuring (input
                      above MAX_NATIVE_FPS is resampled to 18 fps; frame
                      indices above always refer to the input)

    min_window_coverage: window features are skipped below this coverage
    (default MIN_WINDOW_COVERAGE). 0 = never skip, the behaviour the saved C6
    THETIS results were produced with (check_feedback.py uses 0).

    image_size is the (width, height) of the source video in pixels; it is
    needed because A2 stores normalized image coordinates. Poses are
    returned in square units: hip-centred, torso length = 1, y down.
    """
    seq = np.asarray(stroke, dtype=np.float32)
    if seq.ndim != 3 or seq.shape[1:] != (23, 3):
        raise ValueError("stroke must have shape (T, 23, 3)")
    if len(seq) < 5 or not np.isfinite(seq).all():
        raise ValueError("stroke is too short or contains NaN/inf")
    if spread not in SPREADS:
        raise ValueError(f"spread must be one of {SPREADS}")
    if stroke_type not in STROKES:
        raise ValueError(f"Unknown stroke_type {stroke_type!r}; expected one of {STROKES}")
    fps = float(fps)
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be positive")

    if image_size is None:
        if fps > MAX_NATIVE_FPS:  # not THETIS-like: probably a phone video
            warnings.warn(
                f"image_size not given for a {fps:.0f} fps video; assuming THETIS proportions "
                "(correct if Part A's A8 converted the landmarks). If they were NOT converted, "
                "pass image_size=(width, height) or joint angles will be distorted.",
                stacklevel=2)
        image_size = THETIS_IMAGE_SIZE
    seq = square_units(seq, image_size)

    # High-frame-rate input -> THETIS-like rate (see MAX_NATIVE_FPS).
    # All frame indices returned below are mapped back to the INPUT frames.
    input_seq, input_fps = seq, fps
    if fps > MAX_NATIVE_FPS:
        seq = resample_fps(seq, fps, TARGET_FPS)
        fps = TARGET_FPS

    def to_input(f):
        return min(len(input_seq) - 1, max(0, int(round(f * input_fps / fps))))

    if confidence is not None and confidence < MIN_CONFIDENCE:
        return {
            "status": "uncertain_stroke", "stroke_type": stroke_type,
            "sentence": (f"I'm not sure this was a {stroke_type.lower()} "
                         f"(confidence {confidence:.0%}), so no technique feedback is given."),
            "feedback": [], "frame": None, "reference_frame": None,
            "player_pose": None, "reference_pose": None,
        }

    if needs_mirror is None:
        needs_mirror = detect_racket_side(seq, fps) == "other_slot"
    canon = canonicalize(seq, fps, needs_mirror)

    # 1. features (same code as C1)
    values, (start, contact, end) = technique_features(canon, fps, stroke_type)

    # 2-3. compare with experts, keep beginner-direction differences
    stats = _expert_stats()[stroke_type]
    low_evidence = stroke_type in LOW_EVIDENCE_STROKES and not allow_low_evidence
    evidence = "main" if _sources().get(stroke_type) == "fdr" else "exploratory"
    coverage = window_coverage(start, end, fps, stroke_type)
    selected = [] if low_evidence else _selected().get(stroke_type, [])
    skipped = [f for f in selected if f in WINDOW_FEATURES and coverage < min_window_coverage]
    items = []
    for f in selected:
        if f in skipped:
            continue
        s = stats[f]
        z = (values[f] - s["expert_median"]) / (s["scale"] if spread == "player" else s["scale_single"])
        towards_beginner = np.sign(values[f] - s["expert_median"]) == np.sign(
            s["beginner_median"] - s["expert_median"])
        if abs(z) < Z_THRESHOLD or not towards_beginner:
            continue
        frame = _moment(canon, f, start, contact, end)
        higher = values[f] > s["expert_median"]
        text = TEMPLATES[f][0 if higher else 1].format(
            v=_fmt(values[f], f), e=_fmt(s["expert_median"], f))
        phase = _phase(frame, contact, fps)
        items.append({
            "feature": f, "description": FEATURES[f][0],
            "player_value": values[f], "expert_median": s["expert_median"],
            "expert_q25": s["expert_q25"], "expert_q75": s["expert_q75"],
            "z": float(z), "direction": "higher" if higher else "lower",
            "phase": phase, "frame": int(frame),
            "sentence": _sentence(text, phase, f),
            "evidence": evidence,
        })
    items.sort(key=lambda x: -abs(x["z"]))
    items = items[:MAX_ITEMS]

    # 4. DTW to the reference for the overlay + overall similarity
    ref = _reference(stroke_type)
    swing = resample_fps(canon[start:end], fps)
    a = align(frame_features(swing), frame_features(ref["mean_pose"]))
    pct = float((ref["expert_distances"] < a["distance"]).mean() * 100)

    frame = items[0]["frame"] if items else contact
    in_swing = min(len(swing) - 1, max(0, int(round((frame - start) * TARGET_FPS / fps))))
    ref_frame = int(a["to_ref"][in_swing])
    for item in items:  # internal frame -> input frame (identity when not resampled)
        item["frame"] = to_input(item["frame"])
    ref_pose = ref["mean_pose"][ref_frame]
    if needs_mirror:  # show the reference on the player's racket side
        ref_pose = mirror(ref_pose[None])[0]

    if low_evidence:
        status = "insufficient_evidence"
        sentence = LOW_EVIDENCE_SENTENCE.format(stroke=stroke_type.lower())
    elif items:
        status, sentence = "ok", items[0]["sentence"]
        if items[0]["evidence"] == "exploratory":
            sentence = EXPLORATORY_PREFIX + sentence[0].lower() + sentence[1:]
    else:
        status = "no_major_difference"
        sentence = (f"Your {stroke_type.lower()} is close to the expert reference "
                    f"on the measures that separate experts from beginners.")
        if skipped:
            sentence += (" The clip doesn't show the whole swing, so the movement before or "
                         "after contact could not be checked.")

    return {
        "status": status, "stroke_type": stroke_type, "sentence": sentence,
        "feedback": items, "frame": to_input(frame), "reference_frame": ref_frame,
        "player_pose": input_seq[to_input(frame)].copy(), "reference_pose": ref_pose.astype(np.float32),
        "contact_frame": to_input(contact), "dtw_distance": a["distance"],
        "input_fps": input_fps, "analysis_fps": fps,
        "evidence": "low" if stroke_type in LOW_EVIDENCE_STROKES else "ok", "spread": spread,
        "expert_distance_percentile": pct, "mirrored": bool(needs_mirror),
        "window_coverage": float(coverage), "skipped_features": skipped,
    }


def feedback_from_prediction(stroke, fps, prediction, **kwargs):
    """give_feedback() for a Part B prediction, with the confidence check done per FAMILY.

    prediction: the dict returned by models.predict.predict(stroke, fps); only its
    "probabilities" (12 class names -> probability) is used.

    Part B's mistakes are mostly inside a family (e.g. flat vs kick serve), so the
    model is often sure it is a serve without being sure which serve. Here the
    family is the one with the highest summed probability (as models.families.
    predict_family; ties: first in FAMILY_CLASSES order), the reference is the
    most likely class inside it, and that FAMILY probability is the confidence
    checked against MIN_CONFIDENCE. Other keyword arguments go to give_feedback().

    Returns give_feedback()'s dict plus "family", "family_confidence" and
    "class_confidence" (probability of the stroke_type used).
    """
    probs = prediction["probabilities"]
    missing = set(STROKES) - set(probs)
    if missing:
        raise ValueError(f"prediction['probabilities'] lacks {sorted(missing)}")
    fam_p = {fam: float(sum(probs[c] for c in cls)) for fam, cls in FAMILY_CLASSES.items()}
    family = max(FAMILY_CLASSES, key=lambda f: fam_p[f])
    stroke_type = max(FAMILY_CLASSES[family], key=lambda c: probs[c])
    out = give_feedback(stroke, stroke_type, fps, confidence=fam_p[family], **kwargs)
    if out["status"] == "uncertain_stroke":
        out["sentence"] = (f"I'm not sure which stroke this was (best guess: {family.replace('_', ' ')}, "
                           f"{fam_p[family]:.0%}), so no technique feedback is given.")
    out.update(family=family, family_confidence=fam_p[family], class_confidence=float(probs[stroke_type]))
    return out

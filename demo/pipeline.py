"""D7 integration of the approved detector, Part B, Part C and D6."""

from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from analysis import feedback, references
from analysis.common import THETIS_IMAGE_SIZE, detect_racket_side_multi, square_units
from demo.annotation_session import identifier, probe_video, source_sha256
from demo.demo_assets import dependency_versions, inspect_assets, problem
from demo.demo_output import publish_report, strict_json
from demo.overlay import TimelineContext, render_feedback
from demo.playback import prepare_preview
from detector.continuous import extract_continuous, preprocess_continuous
from detector.run_detector import infer_for_detector
from detector.window_pipeline import artifact_stage, read_npz
from models import predict as classifier
from models.dataset import CLASS_NAMES
from models.families import FAMILIES, family_of_class, family_probs


MIN_STROKE_FRAMES = 8
RAW_CACHE_SCHEMA = 1


def event_records(events, processing):
    """Record D4 boundaries unchanged and derive half-open processing indices."""
    pts = processing["timestamps"]
    records = []
    for number, event in enumerate(events, 1):
        a, b = np.searchsorted(pts, [event["start_time_s"] - 1e-9, event["end_time_s"] - 1e-9])
        span = int(processing["span_id"][a]) if a < b else None
        records.append(dict(event, event_id=f"S{number:04d}", processing_start_frame=int(a),
                            processing_end_frame=int(b), processing_span=span,
                            classification_status="unavailable", feedback_status="unavailable",
                            visualization_status="unavailable", reasons={}))
    return records


def candidate_frames(events, index, processing, context_frames):
    event = events[index]
    a, b, span = (event[k] for k in ("processing_start_frame", "processing_end_frame", "processing_span"))
    samples = processing["landmarks"]
    if not 0 <= a < b <= len(samples) or span is None or span < 0:
        raise ValueError("Event has no usable processing span")
    valid = (processing["span_id"] == span) & processing["valid"].all(axis=1)
    valid &= np.isfinite(samples).all(axis=(1, 2))
    if not valid[a:b].all():
        raise ValueError("Event crosses an invalid pose or discontinuous processing span")
    left = max(a - context_frames, events[index - 1]["processing_end_frame"] if index else 0)
    right = min(b + context_frames, events[index + 1]["processing_start_frame"]
                if index + 1 < len(events) else len(samples))
    lo, hi = a, b
    while lo > left and valid[lo - 1]:
        lo -= 1
    while hi < right and valid[hi]:
        hi += 1
    return np.arange(lo, hi)


def raw_landmarks(video, timeline, settings, pre, source, pose, versions, cache_dir):
    def verify_sources():
        if source_sha256(video) != source["sha256"] or source_sha256(settings.pose_model) != pose["sha256"]:
            raise ValueError("Video or pose model changed during processing")

    def extract():
        raw = extract_continuous(video, timeline, settings.pose_model, cut_threshold=pre.cut_threshold,
                                 max_source_gap=pre.max_source_gap)
        verify_sources()
        return raw

    if cache_dir is None:
        return extract(), dict(enabled=False)
    inputs = dict(schema=RAW_CACHE_SCHEMA, source_sha256=source["sha256"],
                  timeline=timeline.fingerprint, pose_model_sha256=pose["sha256"],
                  extraction=dict(cut_threshold=pre.cut_threshold, max_source_gap=pre.max_source_gap),
                  dependencies={k: versions[k] for k in ("mediapipe", "numpy", "opencv-python")},
                  implementation_sha256=source_sha256(Path(extract_continuous.__code__.co_filename)))
    cache_digest, reused = artifact_stage(
        cache_dir, inputs, lambda stage: np.savez_compressed(stage / "raw.npz", **extract()), {"raw.npz"}
    )
    verify_sources()
    return read_npz(cache_dir / "raw.npz"), dict(enabled=True, reused=reused, fingerprint=cache_digest)


def classify_events(events, processing, settings, readiness, context_frames):
    fps = float(processing["fps"])
    classified = []
    for index, event in enumerate(events):
        try:
            indices = candidate_frames(events, index, processing, context_frames)
            event["candidate"] = dict(start_processing_frame=int(indices[0]),
                                      end_processing_frame=int(indices[-1]) + 1,
                                      start_time_s=float(processing["timestamps"][indices[0]]),
                                      frame_count=len(indices), processing_fps=fps,
                                      duration_s=len(indices) / fps,
                                      stroke_to_processing=indices.tolist())
            if len(indices) < MIN_STROKE_FRAMES:
                raise ValueError(f"Only {len(indices)} compatible frames; Streams requires {MIN_STROKE_FRAMES}")
        except ValueError as error:
            event["reasons"]["classification"] = str(error)
            continue
        if not readiness["classification_ready"]:
            event["reasons"]["classification"] = readiness["assets"]["classifier"]["reason"]
            continue
        stroke = processing["landmarks"][indices]
        min_fps, max_fps = classifier.TRAINING_FPS_RANGE
        min_duration, max_duration = classifier.TRAINING_DURATION_RANGE_S
        duration = event["candidate"]["duration_s"]
        if not (min_fps <= fps <= max_fps and min_duration <= duration <= max_duration):
            event["classification_warnings"] = [
                f"Candidate is {duration:.2f} s at {fps:g} FPS, outside the Streams training range "
                f"({min_duration:g}–{max_duration:g} s at {min_fps:g}–{max_fps:g} FPS). "
                "The prediction may be unreliable."
            ]
        try:
            prediction = classifier.predict(stroke, fps, model="streams", device=settings.device,
                                            checkpoint_dir=settings.classifier_dir)
            probs = prediction["probabilities"]
            if set(probs) != set(CLASS_NAMES):
                raise ValueError("Classifier probabilities do not match the 12 canonical classes")
            vector = np.array([probs[label] for label in CLASS_NAMES], dtype=float)
            if not np.isfinite(vector).all() or np.any((vector < 0) | (vector > 1)) or not np.isclose(vector.sum(), 1):
                raise ValueError("Invalid classifier probability distribution")
            pf = family_probs(vector)
            family = FAMILIES[int(np.argmax(pf))]
            strict_json(prediction)
            class_family = family_of_class(prediction["stroke"])
        except Exception as error:
            event.update(classification_status="failed")
            event["reasons"]["classification"] = problem(error)
            continue
        event.update(classification_status="classified", prediction=prediction, family=family,
                     top_class_family=class_family, family_probabilities=dict(zip(FAMILIES, pf)))
        classified.append((event, stroke, indices))
    return classified


def missing_reference(error):
    if not error.filename:
        return None
    path = Path(error.filename).resolve()
    folder = references.references_dir().resolve()
    for kind in feedback.STROKES:
        if path == folder / f"{references.slug(kind)}.npz":
            return kind, path
    return None


def coach_event(event, stroke, indices, processing, readiness, stage, size, needs_mirror):
    fps = float(processing["fps"])
    result = None
    try:
        if not readiness["feedback_ready"]:
            raise RuntimeError(readiness["assets"]["feedback_statistics"]["reason"])
        result = feedback.feedback_from_prediction(stroke, fps, event["prediction"],
                                                   image_size=THETIS_IMAGE_SIZE, needs_mirror=needs_mirror)
    except FileNotFoundError as error:
        missing = missing_reference(error)
        if missing is not None:
            kind, asset = missing
            local = event["processing_start_frame"] - int(indices[0])
            result = dict(status="missing_reference", stroke_type=kind, sentence="Expert reference unavailable.",
                          player_pose=square_units(stroke, THETIS_IMAGE_SIZE)[local],
                          player_context_frame=local)
            event["reasons"]["feedback"] = f"Missing expert reference: {asset}"
        else:
            event["reasons"]["feedback"] = problem(error)
    except Exception as error:
        event["reasons"]["feedback"] = problem(error)
    if result is None:
        event["feedback_status"] = "failed" if readiness["feedback_ready"] else "unavailable"
        return

    try:
        if result["status"] not in {"ok", "no_major_difference", "insufficient_evidence",
                                    "uncertain_stroke", "missing_reference"}:
            raise ValueError(f"Unexpected feedback status: {result['status']!r}")
        reference = readiness["assets"]["references"].get(result.get("stroke_type"), {})
        if (result["status"] not in {"uncertain_stroke", "missing_reference"}
                and reference.get("status") == "incompatible"):
            raise ValueError(reference["reason"])
        arrays = {key: result[key] for key in ("player_pose", "reference_pose") if result.get(key) is not None}
        details = {key: value for key, value in result.items() if key not in ("player_pose", "reference_pose")}
        strict_json(details)
        event.update(feedback_status=result["status"], feedback=details)
    except Exception as error:
        event["feedback_status"] = "failed"
        event["reasons"]["feedback"] = problem(error)
        return

    relative = Path("visualizations") / f'{event["event_id"]}.png'
    try:
        if arrays:
            path = relative.with_suffix(".npz")
            np.savez_compressed(stage / path, **arrays)
            event["feedback_poses_path"] = path.as_posix()
        visual = render_feedback(result, stroke_frame_count=len(indices), stroke_label=event["prediction"]["stroke"],
                                 timeline=TimelineContext(indices, processing), size=size, output_path=stage / relative,
                                 prediction=event["prediction"])
    except Exception as error:
        event["visualization_status"] = "failed"
        event["reasons"]["visualization"] = problem(error)
        return
    event.update(visualization_status=visual.status, visualization_path=relative.as_posix(),
                 visualization=dict(frame=asdict(visual.frame) if visual.frame else None,
                                    player_context=asdict(visual.player_context) if visual.player_context else None,
                                    reference_frame=visual.reference_frame, contact_frame=visual.contact_frame,
                                    highlighted_landmarks=visual.highlighted_landmarks))
    if visual.reasons:
        event["reasons"]["visualization"] = list(visual.reasons)


def execute(stage, video, settings, metadata, context_frames, size, cache_dir, verified_player_id):
    readiness, loaded = inspect_assets(settings, video)
    metadata["readiness"] = readiness
    if not readiness["detection_ready"]:
        return [], "missing_or_incompatible_assets"
    assets = readiness["assets"]
    model, detector_manifest, pre, window = loaded
    try:
        timeline = probe_video(video, assets["ffprobe"]["path"])
        metadata["timeline"] = dict(fingerprint=timeline.fingerprint, frame_count=len(timeline.timestamps),
                                    first_pts_s=timeline.timestamps[0], end_pts_s=timeline.end_time,
                                    stream_start_s=timeline.stream_start, average_fps=timeline.fps,
                                    duration_s=timeline.end_time - timeline.timestamps[0])
    except Exception as error:
        metadata["failure"] = problem(error)
        return [], "video_validation_failed"
    try:
        raw, cache = raw_landmarks(video, timeline, settings, pre, assets["video"], assets["pose_model"],
                                   metadata["dependencies"], cache_dir)
        detection = raw["detected"]
        metadata["landmark_cache"] = cache
        metadata["timeline"]["dimensions"] = raw["image_size"].tolist()
        processing = preprocess_continuous(raw, pre)
        np.savez_compressed(stage / "timeline.npz",
                            **{key: processing[key] for key in (
                                "source_pts", "source_end", "timestamps", "source_left", "source_right",
                                "span_id", "span_end", "fps",
                            )})
        metadata["pose_coverage"] = dict(source_detected=int(detection.sum()), source_frames=len(detection),
                                        source_detection_fraction=float(detection.mean()),
                                        processing_frames=len(processing["valid"]),
                                        processing_any_valid=int(processing["valid"].any(axis=1).sum()),
                                        processing_fully_valid=int(processing["valid"].all(axis=1).sum()),
                                        usable_spans=int(len(set(processing["span_id"]) - {-1})),
                                        tracking_reset_source_frames=raw["cut_frames"].tolist())
    except Exception as error:
        metadata["failure"] = problem(error)
        return [], "extraction_or_preprocessing_failed"
    try:
        detection = infer_for_detector(model, processing, detector_manifest, preprocessing=pre, window=window,
                                       pose_model_sha256=assets["pose_model"]["sha256"], recording_id=video.stem)
        metadata["detector_configuration"] = detection["configuration"]
        events = event_records(detection["events"], processing)
    except Exception as error:
        metadata["failure"] = problem(error)
        return [], "detection_failed"

    metadata["scored_windows"] = sum(row["score"] is not None for row in detection["windows"])
    if not events:
        return events, "zero_events" if metadata["scored_windows"] else "no_usable_detection_windows"
    classified = classify_events(events, processing, settings, readiness, context_frames)
    # Part C caches successful reference loads in-process. Never retain them across runs.
    feedback._reference.cache_clear()
    needs_mirror = None
    suitable = [(event, stroke) for event, stroke, _ in classified
                if event["family_probabilities"][event["family"]] >= feedback.MIN_CONFIDENCE]
    if verified_player_id and len(suitable) >= 2:
        fps = float(processing["fps"])
        try:
            needs_mirror = detect_racket_side_multi([(square_units(stroke, THETIS_IMAGE_SIZE), fps)
                                                    for _, stroke in suitable])
        except (ValueError, FloatingPointError) as error:
            metadata["feedback_configuration"]["handedness_fallback"] = problem(error)
    metadata["feedback_configuration"]["needs_mirror_override"] = needs_mirror
    for event, stroke, indices in classified:
        coach_event(event, stroke, indices, processing, readiness, stage, size, needs_mirror)
    incomplete = any(
        event["classification_status"] != "classified"
        or event["feedback_status"] in {"missing_reference", "unavailable", "failed"}
        or event["visualization_status"] == "failed"
        or (event["feedback_status"] != "uncertain_stroke" and event["visualization_status"] != "comparison")
        for event in events
    )
    return events, "partial" if incomplete else "complete"


def run_demo(settings, video, output_dir, run_id, *, context_frames=4, size=(960, 600),
             cache_dir=None, verified_player_id=None, browser_preview=False, ffmpeg=None):
    """Run offline inference on an unseen recording and publish an immutable report."""
    identifier(run_id, "Demo run ID")
    if type(context_frames) is not int or context_frames < 0:
        raise ValueError("context_frames must be a nonnegative integer")
    video = Path(video).resolve()
    target = Path(output_dir).resolve() / run_id
    if target.exists():
        raise FileExistsError(f"Demo run already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    metadata = dict(schema=1, video_path=str(video), dataset_version=settings.dataset_version,
                    detector_run=settings.detector_run, detector_kind=settings.detector_kind,
                    device=settings.device, dependencies=dependency_versions(),
                    inference_requires_split_membership=False,
                    candidate_configuration=dict(context_frames=context_frames, minimum_frames=MIN_STROKE_FRAMES),
                    feedback_configuration=dict(spread="single", allow_low_evidence=False,
                                                min_window_coverage=feedback.MIN_WINDOW_COVERAGE,
                                                min_family_confidence=feedback.MIN_CONFIDENCE,
                                                nominal_image_size=THETIS_IMAGE_SIZE,
                                                verified_player_id=verified_player_id),
                    visualization_configuration=dict(size=size))
    with TemporaryDirectory(prefix=".d7-", dir=target.parent) as temporary:
        stage = Path(temporary) / run_id
        (stage / "visualizations").mkdir(parents=True)
        events, status = execute(stage, video, settings, metadata, context_frames, size, cache_dir, verified_player_id)
        source = metadata["readiness"]["assets"]["video"]
        if browser_preview and "timeline" in metadata:
            metadata["playback"] = prepare_preview(video, stage, settings.ffprobe, ffmpeg)
        if source["status"] == "available" and source_sha256(video) != source["sha256"]:
            raise ValueError("Source video changed before demo publication")
        summary = publish_report(stage, target, video, metadata, events, status)
    return summary

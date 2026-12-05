"""D7 software checks with synthetic input and disposable detector artifacts."""

import errno
import json
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pytest

from analysis import feedback, references
from demo import demo_assets, pipeline
from demo.annotation_session import VideoTimeline, source_sha256
from demo.demo_assets import Settings
from demo.demo_output import report_page, strict_json, validate_report
from detector.cnn_detector import CNNConfig, CNNDetector
from detector.continuous import PreprocessConfig, media_timestamps
from detector.inference import PostprocessConfig
from detector.make_windows import WindowConfig
from detector.motion_baseline import MotionDetector
from detector.run_detector import approve_detector, save_detector
from models.dataset import CLASS_NAMES
from models.families import FAMILIES


def write_detector(settings, threshold, *, approved=True):
    model = (MotionDetector() if settings.detector_kind == "motion"
             else CNNDetector(CNNConfig((4,), (3,), 0.0)))
    provenance = dict(dataset_version=settings.dataset_version, split_fingerprint="a" * 64,
                      window_fingerprint="b" * 64, pose_model_sha256=source_sha256(settings.pose_model),
                      preprocessing=asdict(PreprocessConfig(fps=10)),
                      window=asdict(WindowConfig(.5, .2)))
    post = PostprocessConfig(threshold, smoothing_seconds=0, min_duration=.1, merge_gap=0)
    calibration = dict(scope="development_validation_windows", objective="f1",
                       threshold=threshold, window_metrics={})
    destination = settings.detector_dir
    source = destination.with_name(f"{destination.name}-draft") if approved else destination
    save_detector(source, model, provenance, post, development={}, calibration=calibration)
    if approved:
        approve_detector(source, destination, post, basis="development_window")


def raw_fixture():
    n = 51
    pts = 5 + np.arange(n) / 10
    pts[1::2] += .013
    landmarks = np.full((n, 33, 3), .5, dtype=np.float32)
    landmarks[:, (11, 12), 1] = .24
    landmarks[:, 15, 0] += .02 * np.arange(n)
    return dict(raw_landmarks=landmarks, source_pts=pts, source_frames=np.arange(n), source_end=np.array(10.08),
                mediapipe_ms=media_timestamps(pts), visibility=np.ones((n, 33), dtype=np.float32),
                detected=np.ones(n, dtype=bool), cut_frames=np.array([24]), image_size=np.array([800, 600]))


def prediction():
    # The top class belongs to serve, whereas the summed forehand mass is larger.
    probs = dict.fromkeys(CLASS_NAMES, 0.0)
    probs.update({"Forehand flat": .30, "Forehand open stance": .18, "Forehand slice": .11,
                  "Service flat": .41})
    return dict(stroke="Service flat", probability=.41, probabilities=probs,
                top3=[{"stroke": "Service flat", "probability": .41}], model="streams",
                mirrored=True, members=["synthetic"], commit="synthetic")


@pytest.fixture
def demo(tmp_path, monkeypatch):
    root = tmp_path / "data"
    root.mkdir()
    pose = root / "pose.task"
    pose.write_bytes(b"synthetic asset identity")
    video = root / "unseen.mp4"
    video.write_bytes(b"synthetic source identity")
    settings = Settings(root, "v1_final", "motion-approved", "motion", pose, root / "checkpoints", "ffprobe")
    raw = raw_fixture()
    reference_dir = root / "references"
    reference_dir.mkdir()
    monkeypatch.setattr(references, "REFERENCES", str(reference_dir))
    monkeypatch.setattr(demo_assets, "inspect_pose_model", demo_assets.nonempty_file)
    monkeypatch.setattr(demo_assets, "inspect_ffprobe", lambda _: dict(path="fixture-probe", version="fixture"))
    monkeypatch.setattr(demo_assets, "inspect_statistics", lambda: dict(files=[]))
    monkeypatch.setattr(demo_assets, "inspect_classifier", lambda _: dict(commit="synthetic", members=[]))
    monkeypatch.setattr(pipeline, "probe_video",
                        lambda *_: VideoTimeline(tuple(raw["source_pts"]), float(raw["source_end"]), 10, 5))
    calls = []

    def extract(*_, **kwargs):
        assert kwargs["max_source_gap"] == .25
        calls.append("extract")
        return raw

    def predict(stroke, fps, **kwargs):
        assert stroke.shape[1:] == (23, 3) and len(stroke) >= 8
        assert np.isfinite(stroke).all() and fps == 10 and kwargs["model"] == "streams"
        return prediction()

    def coach(stroke, fps, pred, **kwargs):
        assert fps == 10 and pred["stroke"] == "Service flat"
        assert kwargs["needs_mirror"] is None and kwargs["image_size"] == (640, 480)
        pose = stroke[3].copy()
        return dict(status="ok", frame=3, reference_frame=1, contact_frame=2, player_pose=pose,
                    reference_pose=pose.copy(), stroke_type="Forehand flat",
                    feedback=[dict(feature="racket_elbow_at_contact", frame=3)], mirrored=False,
                    sentence="Synthetic integration feedback.")

    monkeypatch.setattr(pipeline, "extract_continuous", extract)
    monkeypatch.setattr(pipeline.classifier, "predict", predict)
    monkeypatch.setattr(feedback, "feedback_from_prediction", coach)

    def run(name, current=settings, **kwargs):
        summary = pipeline.run_demo(current, video, tmp_path / "outputs", name, **kwargs)
        folder = tmp_path / "outputs" / name
        manifest = validate_report(folder)
        return summary, json.loads((folder / "events.json").read_text(encoding="utf-8")), manifest, folder

    return settings, run, calls, reference_dir


def test_real_motion_preprocessing_detector_and_overlay_orchestration(demo):
    settings, run, _, _ = demo
    write_detector(settings, .1)
    summary, events, manifest, folder = run("complete")
    assert summary["status"] == "complete" and summary["classified_events"] == 2
    assert summary["expert_comparisons"] == 2 and summary["technique_feedback"] == 2
    assert manifest["detector_configuration"]["postprocess"] == manifest["readiness"]["assets"][
        "detector"]["manifest"]["postprocess"]
    assert manifest["inference_requires_split_membership"] is False
    assert manifest["timeline"]["dimensions"] == [800, 600]
    assert manifest["timeline"]["first_pts_s"] == 5
    assert manifest["readiness"]["assets"]["detector"]["manifest"]["approval"]
    assert {"timeline.npz", "manifest.json", "summary.json", "events.csv", "events.json", "index.html"} <= {
        p.name for p in folder.iterdir()
    }
    for event in events:
        assert event["score_type"] == "motion_units_per_second"
        assert event["source_start_frame"] < event["source_end_frame"]
        assert event["feedback"]["sentence"] == "Synthetic integration feedback."
        assert event["family"] == "forehand" and event["top_class_family"] == "serve"
        assert set(event["family_probabilities"]) == set(FAMILIES)
        assert event["family_probabilities"]["forehand"] == pytest.approx(.59)
        assert event["prediction"]["mirrored"] is True
        assert event["visualization"]["highlighted_landmarks"] == [13]
        assert (folder / event["visualization_path"]).is_file()
        assert (folder / event["feedback_poses_path"]).is_file()
        frame = event["visualization"]["frame"]
        assert frame["processing_frame"] == event["candidate"]["stroke_to_processing"][3]
        assert frame["source_bracket_pts_s"][0] <= frame["timestamp_s"] <= frame["source_bracket_pts_s"][1]
    report = (folder / "index.html").read_text(encoding="utf-8")
    assert "<video" in report and "Seek to feedback moment" in report and "Synthetic integration feedback." in report
    assert "Seek to candidate start" in report and "Browser seeking is approximate" in report
    with pytest.raises(FileExistsError, match="already exists"):
        run("complete")
    (folder / "events.csv").write_text("corrupted", encoding="utf-8")
    with pytest.raises(ValueError, match="checksum"):
        validate_report(folder)


def test_cnn_selection_zero_events_and_detector_inventory(demo):
    settings, run, _, _ = demo
    cnn = replace(settings, detector_run="cnn-approved", detector_kind="cnn")
    write_detector(cnn, 1.0)
    summary, events, manifest, _ = run("zero", cnn)
    assert summary["status"] == "zero_events" and events == []
    assert manifest["scored_windows"] > 0
    assert manifest["readiness"]["assets"]["detector"]["manifest"]["detector_type"] == "cnn"
    inventory = demo_assets.detector_inventory(cnn, manifest["readiness"]["assets"]["pose_model"])
    assert inventory["cnn-approved"]["kind"] == "cnn"
    assert inventory["cnn-approved-draft"]["status"] == "incompatible"
    (cnn.detector_dir / "weights.pt").write_bytes(b"corrupted")
    rejected, _, bad, _ = run("corrupted-cnn", cnn)
    assert rejected["status"] == "missing_or_incompatible_assets"
    assert "weight checksum mismatch" in bad["readiness"]["assets"]["detector"]["reason"]


def test_preflight_rejects_missing_unapproved_and_incompatible_assets(demo):
    settings, run, calls, _ = demo
    summary, _, manifest, _ = run("missing-detector")
    assert summary["status"] == "missing_or_incompatible_assets"
    assert manifest["readiness"]["assets"]["detector"]["status"] == "missing"
    write_detector(settings, .1, approved=False)
    _, _, manifest, _ = run("unapproved")
    assert "approved, frozen" in manifest["readiness"]["assets"]["detector"]["reason"]
    approved = replace(settings, detector_run="another")
    write_detector(approved, .1)
    _, _, manifest, _ = run("wrong-kind", replace(approved, detector_kind="cnn"))
    assert "detector type" in manifest["readiness"]["assets"]["detector"]["reason"]
    settings.pose_model.write_bytes(b"wrong model")
    _, _, manifest, _ = run("wrong-pose", approved)
    assert "Incompatible preprocessing" in manifest["readiness"]["assets"]["detector"]["reason"]
    settings.pose_model.unlink()
    _, _, manifest, _ = run("missing-pose", approved)
    assert manifest["readiness"]["assets"]["pose_model"]["status"] == "missing"
    assert not calls


def test_bad_input_and_extraction_failure_are_distinct(demo, monkeypatch):
    settings, run, _, _ = demo
    write_detector(settings, .1)
    probe = pipeline.probe_video

    def broken(*_, **__):
        raise ValueError("synthetic invalid decoder PTS")

    monkeypatch.setattr(pipeline, "probe_video", broken)
    assert run("bad-video")[0]["status"] == "video_validation_failed"
    monkeypatch.setattr(pipeline, "probe_video", probe)
    infer = pipeline.infer_for_detector
    monkeypatch.setattr(pipeline, "infer_for_detector", broken)
    assert run("detector-error")[0]["status"] == "detection_failed"
    monkeypatch.setattr(pipeline, "infer_for_detector", infer)
    monkeypatch.setattr(pipeline, "extract_continuous", broken)
    assert run("decode-error")[0]["status"] == "extraction_or_preprocessing_failed"


def test_candidate_context_is_bounded_and_keeps_detection_coordinates():
    processing = dict(timestamps=5 + np.arange(20) / 10, span_id=np.r_[np.zeros(14), np.ones(6)],
                      landmarks=np.zeros((20, 23, 3)), valid=np.ones((20, 23), dtype=bool))
    processing["landmarks"][2, 0, 0] = np.nan
    raw = [dict(start_time_s=5.4, end_time_s=5.7), dict(start_time_s=5.9, end_time_s=6.1)]
    events = pipeline.event_records(raw, processing)
    np.testing.assert_array_equal(pipeline.candidate_frames(events, 0, processing, 9), np.arange(3, 9))
    np.testing.assert_array_equal(pipeline.candidate_frames(events, 1, processing, 9), np.arange(7, 14))
    assert [(e["start_time_s"], e["end_time_s"]) for e in events] == [(5.4, 5.7), (5.9, 6.1)]
    processing["valid"][5, 8] = False
    with pytest.raises(ValueError, match="invalid pose"):
        pipeline.candidate_frames(events, 0, processing, 9)


def test_short_candidate_is_retained_without_classification(demo):
    settings, _, _, _ = demo
    processing = dict(timestamps=np.arange(6) / 10, span_id=np.zeros(6, dtype=int), fps=10.,
                      landmarks=np.zeros((6, 23, 3)), valid=np.ones((6, 23), dtype=bool))
    events = pipeline.event_records([dict(start_time_s=.1, end_time_s=.5)], processing)
    assert not pipeline.classify_events(events, processing, settings, {"classification_ready": True}, 1)
    assert events[0]["candidate"]["frame_count"] == 6
    assert events[0]["classification_status"] == "unavailable"
    assert "requires 8" in events[0]["reasons"]["classification"]


def test_missing_classifier_and_per_event_failure(demo, monkeypatch):
    settings, run, _, _ = demo
    write_detector(settings, .1)
    monkeypatch.setattr(demo_assets, "inspect_classifier", lambda s: demo_assets.nonempty_file(
        s.classifier_dir / "manifest.json"))
    summary, events, manifest, _ = run("no-classifier")
    assert summary["status"] == "partial" and summary["unclassified_events"] == 2
    assert manifest["readiness"]["assets"]["classifier"]["status"] == "missing"
    assert all(e["classification_status"] == "unavailable" for e in events)
    monkeypatch.setattr(demo_assets, "inspect_classifier", lambda _: {})
    results = iter([None, prediction()])

    def classify(*_, **__):
        current = next(results)
        if current is None:
            raise RuntimeError("synthetic classification failure")
        return current

    monkeypatch.setattr(pipeline.classifier, "predict", classify)
    summary, events, _, _ = run("classify-failure")
    assert summary["status"] == "partial" and summary["classified_events"] == 1
    assert [e["classification_status"] for e in events] == ["failed", "classified"]


def test_feedback_failures_isolate_events_and_render_context(demo, monkeypatch):
    settings, run, _, ref_dir = demo
    write_detector(settings, .1)
    # Emulate the exact missing NPZ exception raised by Part C versus an unrelated file.
    files = iter([ref_dir / "forehand_flat.npz", ref_dir / "unrelated.json"])

    def missing(*_, **__):
        raise FileNotFoundError(errno.ENOENT, "synthetic missing file", str(next(files)))

    monkeypatch.setattr(feedback, "feedback_from_prediction", missing)
    summary, events, _, folder = run("missing-ref")
    assert summary["status"] == "partial" and summary["classified_events"] == 2
    assert summary["missing_references"] == 1 and summary["expert_comparisons"] == 0
    missing_event, failure = events
    assert missing_event["feedback_status"] == "missing_reference"
    assert missing_event["visualization"]["frame"] is None
    assert missing_event["visualization"]["player_context"]["stroke_frame"] == 0
    assert missing_event["visualization_status"] == "partial"
    assert (folder / missing_event["visualization_path"]).exists()
    assert failure["feedback_status"] == "failed" and "unrelated.json" in failure["reasons"]["feedback"]


@pytest.mark.parametrize("status", ["uncertain_stroke", "insufficient_evidence", "no_major_difference"])
def test_feedback_gate_statuses_are_preserved(demo, monkeypatch, status):
    settings, run, _, _ = demo
    write_detector(settings, .1)
    sentence = f"Synthetic exact sentence for {status}."

    def coach(stroke, *_args, **_kwargs):
        result = dict(status=status, sentence=sentence, feedback=[])
        if status != "uncertain_stroke":
            result.update(frame=2, contact_frame=1, reference_frame=1, player_pose=stroke[2],
                          reference_pose=stroke[2].copy())
        return result

    monkeypatch.setattr(feedback, "feedback_from_prediction", coach)
    summary, events, _, _ = run(status)
    assert summary["status"] == "complete" and summary["technique_feedback"] == 0
    for event in events:
        assert event["feedback_status"] == status and event["feedback"]["sentence"] == sentence
        assert event["visualization"]["highlighted_landmarks"] == []


def test_raw_cache_staleness_and_reference_readiness_refresh(demo, tmp_path, monkeypatch):
    settings, run, calls, ref_dir = demo
    write_detector(settings, .1)
    cache = tmp_path / "cache"
    asset = ref_dir / "forehand_flat.npz"
    coach = feedback.feedback_from_prediction
    reference_available = False

    def reference_dependent(*args, **kwargs):
        if reference_available:
            return coach(*args, **kwargs)
        raise FileNotFoundError(errno.ENOENT, "synthetic missing asset", str(asset))

    monkeypatch.setattr(feedback, "feedback_from_prediction", reference_dependent)
    before, _, initial, _ = run("cache-initial", cache_dir=cache)
    assert before["missing_references"] == 2
    assert initial["landmark_cache"]["reused"] is False
    reference_available = True
    inspect_reference = demo_assets.inspect_reference

    def new_inventory(kind, folder):
        if kind == "Forehand flat":
            return dict(path=str(asset), sha256="a" * 64, bytes=12)
        return inspect_reference(kind, folder)

    monkeypatch.setattr(demo_assets, "inspect_reference", new_inventory)
    after, _, refreshed, _ = run("cache-reuse", cache_dir=cache)
    assert after["expert_comparisons"] == 2
    assert refreshed["landmark_cache"]["reused"] is True and calls == ["extract"]
    assert refreshed["readiness"]["assets"]["references"]["Forehand flat"]["status"] == "available"
    (settings.data_root / "unseen.mp4").write_bytes(b"changed source")
    failed, _, stale, _ = run("stale-cache", cache_dir=cache)
    assert failed["status"] == "extraction_or_preprocessing_failed"
    assert "Stale artifacts" in stale["failure"]


def test_json_rejects_nonfinite_values():
    with pytest.raises(ValueError, match="Out of range"):
        strict_json({"values": np.array([np.nan])})
    assert json.loads(strict_json({"value": np.int64(12)})) == {"value": 12}


@pytest.mark.parametrize("changed", ["timeline", "pose_model", "settings", "raw_bytes"])
def test_raw_cache_rejects_changed_inputs(demo, tmp_path, changed):
    settings, _, calls, _ = demo
    video = settings.data_root / "unseen.mp4"
    cache = tmp_path / "raw-cache"
    raw = raw_fixture()
    timeline = VideoTimeline(tuple(raw["source_pts"]), float(raw["source_end"]), 10, 5)
    pre = PreprocessConfig(fps=10)
    versions = {name: "test" for name in ("numpy", "mediapipe", "opencv-python")}
    source = demo_assets.file_identity(video)
    pose = demo_assets.file_identity(settings.pose_model)
    pipeline.raw_landmarks(video, timeline, settings, pre, source, pose, versions, cache)
    if changed == "timeline":
        timeline = replace(timeline, end_time=timeline.end_time + .1)
    elif changed == "pose_model":
        settings.pose_model.write_bytes(b"different model")
        pose = demo_assets.file_identity(settings.pose_model)
    elif changed == "settings":
        pre = replace(pre, cut_threshold=.4)
    else:
        (cache / "raw.npz").write_bytes(b"corrupted raw cache")
    with pytest.raises(ValueError, match="Artifact checksum mismatch|Stale artifacts"):
        pipeline.raw_landmarks(video, timeline, settings, pre, source, pose, versions, cache)
    assert calls == ["extract"]


def test_corrupted_reference_is_not_missing(demo, monkeypatch):
    settings, run, _, reference_dir = demo
    write_detector(settings, .1)
    original = demo_assets.inspect_reference

    def inspect(kind, folder):
        if kind == "Forehand flat":
            raise ValueError(f"Corrupted expert reference: {reference_dir}")
        return original(kind, folder)

    monkeypatch.setattr(demo_assets, "inspect_reference", inspect)
    summary, events, manifest, _ = run("corrupted-reference")
    assert summary["status"] == "partial" and summary["missing_references"] == 0
    assert all(event["feedback_status"] == "failed" for event in events)
    assert manifest["readiness"]["assets"]["references"]["Forehand flat"]["status"] == "incompatible"


def test_browser_output_distinguishes_exact_and_context_navigation(demo, tmp_path, monkeypatch):
    settings, run, _, _ = demo
    write_detector(settings, .1)
    calls = iter([0, -1])

    def coach(stroke, *_, **__):
        selected = next(calls) % len(stroke)
        return dict(status="no_major_difference", sentence="<script>bad()</script>", feedback=[],
                    frame=selected, reference_frame=0, player_pose=stroke[selected],
                    reference_pose=stroke[selected])

    monkeypatch.setattr(feedback, "feedback_from_prediction", coach)
    _, events, manifest, folder = run("endpoints", context_frames=7)
    frames = [event["visualization"]["frame"] for event in events]
    assert frames[0]["stroke_frame"] == 0
    assert frames[1]["stroke_frame"] == events[1]["candidate"]["frame_count"] - 1
    assert frames[0]["source_mapping"] == "exact"
    assert frames[1]["source_mapping"] in {"exact", "bracket"}
    assert [frame["processing_frame"] for frame in frames] == [
        events[0]["candidate"]["stroke_to_processing"][0],
        events[1]["candidate"]["stroke_to_processing"][-1],
    ]
    video = tmp_path / "rallé space & clip.mp4"
    report = report_page(video, folder, manifest, events, {"status": "complete"})
    assert quote(video.name) in report and "rallé space &amp; clip.mp4" in report
    assert "<script>bad()</script>" not in report and "&lt;script&gt;bad()&lt;/script&gt;" in report
    for frame in frames:
        assert f'data-seek="{frame["timestamp_s"] - 5:.9f}">Seek to feedback moment' in report


def test_short_but_classifiable_candidate_surfaces_training_range_warning(demo):
    settings, _, _, _ = demo
    processing = dict(timestamps=np.arange(8) / 10, span_id=np.zeros(8, dtype=int), fps=10.,
                      landmarks=np.zeros((8, 23, 3)), valid=np.ones((8, 23), dtype=bool))
    row = dict(start_time_s=0., end_time_s=.8, score=.6, score_type="motion_units_per_second",
               detector="motion")
    events = pipeline.event_records([row], processing)
    assert pipeline.classify_events(events, processing, settings, {"classification_ready": True}, 0)
    report = report_page(settings.data_root / "unseen.mp4", settings.data_root, {}, events, {"status": "partial"})
    assert "outside the Streams training range" in report


def test_render_error_leaves_other_events_and_detection_intact(demo, monkeypatch):
    settings, run, _, _ = demo
    write_detector(settings, .1)
    render = pipeline.render_feedback

    def render_one(*args, **kwargs):
        if kwargs["output_path"].name == "S0001.png":
            raise OSError("synthetic output error")
        return render(*args, **kwargs)

    monkeypatch.setattr(pipeline, "render_feedback", render_one)
    summary, events, _, _ = run("render-error")
    assert summary["status"] == "partial" and summary["classified_events"] == 2
    assert [e["visualization_status"] for e in events] == ["failed", "comparison"]
    assert [e["feedback_status"] for e in events] == ["ok", "ok"]


def test_verified_single_player_opt_in_controls_handedness(demo, monkeypatch):
    settings, run, _, _ = demo
    write_detector(settings, .1)
    calls = []

    def pool(strokes):
        calls.append(("pool", len(strokes)))
        assert all(fps == 10 for _, fps in strokes)
        return False

    def coach(*_, **kwargs):
        calls.append(("coach", kwargs["needs_mirror"]))
        return dict(status="uncertain_stroke", sentence="Synthetic suppressed feedback.")

    monkeypatch.setattr(pipeline, "detect_racket_side_multi", pool)
    monkeypatch.setattr(feedback, "feedback_from_prediction", coach)
    run("unknown-player")
    assert calls == [("coach", None), ("coach", None)]
    calls.clear()
    _, _, manifest, _ = run("verified-player", verified_player_id="verified-test-player")
    assert calls == [("pool", 2), ("coach", False), ("coach", False)]
    assert manifest["feedback_configuration"]["needs_mirror_override"] is False


def test_disposable_vfr_video_uses_real_cli_detection(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    bin_dir = next((repo / ".venv/tools/ffmpeg").glob("*/bin"), None)
    model = repo.parent / "AI-Tennis-Coach-Data/models/pose_landmarker_lite.task"
    if bin_dir is None or not model.is_file():
        pytest.skip("Local FFmpeg tools or MediaPipe pose model unavailable")
    video = tmp_path / "synthetic.mp4"
    subprocess.run([str(bin_dir / "ffmpeg.exe"), "-nostdin", "-v", "error", "-f", "lavfi", "-i",
                    "color=blue:size=320x240:rate=20:duration=0.8", "-vf", "setpts=PTS+floor(N/3)+3",
                    "-fps_mode", "passthrough", "-c:v", "libx264", str(video)], check=True)
    root = tmp_path / "external"
    settings = Settings(root, "synthetic", "motion-test", "motion", model, root / "checkpoints",
                        str(bin_dir / "ffprobe.exe"))
    write_detector(settings, .1)
    (root / "references").mkdir()
    options = ["--data-root", str(root), "--dataset-version", "synthetic",
               "--detector-run", "motion-test", "--detector", "motion", "--pose-model", str(model),
               "--classifier-dir", str(settings.classifier_dir), "--ffprobe", settings.ffprobe]
    ready = subprocess.run([sys.executable, "-m", "demo.run_demo", "readiness", *options],
                           cwd=repo, capture_output=True, text=True)
    assert ready.returncode == 1, ready.stderr
    readiness = json.loads(ready.stdout)
    assert readiness["detection_ready"] and not readiness["classification_ready"]
    assert readiness["feedback_ready"] and len(readiness["unavailable_references"]) == 12
    result = subprocess.run([sys.executable, "-m", "demo.run_demo", "run", *options,
                             "--video", str(video), "--run-id", "blank"],
                            cwd=repo, capture_output=True, text=True)
    assert result.returncode == 1, result.stderr
    report = json.loads(result.stdout)
    assert report["status"] == "no_usable_detection_windows" and report["detected_events"] == 0
    folder = Path(report["output_path"])
    manifest = validate_report(folder)
    assert manifest["timeline"]["dimensions"] == [320, 240]
    assert manifest["timeline"]["frame_count"] == 16 and manifest["pose_coverage"]["source_detected"] == 0
    with np.load(folder / "timeline.npz", allow_pickle=False) as data:
        assert len(set(np.round(np.diff(data["source_pts"]), 3))) > 1

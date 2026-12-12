"""Presentation checks for controlled reports and optional playback proxies."""

import json
import subprocess
from pathlib import Path

import pytest

from demo.annotation_session import VideoTimeline
from demo.demo_output import publish_report, report_page, validate_report
from demo import playback
from evaluation.evaluate_automatic_strokes import verify_report


def report_event(name, start, end, frame=None):
    event = dict(event_id=name, start_time_s=start, end_time_s=end, score=None,
                 classification_status="unavailable", feedback_status="unavailable",
                 visualization_status="unavailable", reasons={})
    if frame is not None:
        event["visualization"] = {"frame": {"timestamp_s": frame, "source_mapping": "bracket"}}
    return event


def test_frozen_report_can_be_verified_with_relocated_source(tmp_path):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"original")
    stage = tmp_path / "staging"
    stage.mkdir()
    target = tmp_path / "report"
    metadata = {"readiness": {"assets": {"video": {
        "status": "available", "path": str(source),
        "sha256": playback.source_sha256(source),
    }}}}
    publish_report(stage, target, source, metadata, [], "zero_events")
    original = validate_report(target)
    relocated = tmp_path / "relocated.mp4"
    source.rename(relocated)
    assert verify_report(target, relocated) == original
    relocated.write_bytes(b"different recording")
    with pytest.raises(ValueError, match="source checksum"):
        verify_report(target, relocated)


def test_proportional_long_timeline_controlled_offsets_and_empty_page(tmp_path):
    video = tmp_path / "rallé & clip.mp4"
    timeline = dict(stream_start_s=20., first_pts_s=20.01, end_pts_s=1020.)
    meta = dict(timeline=timeline, automatic_detection=False)
    events = [report_event("A", 120., 220., 170.), report_event("<B>", 920., 1020.)]
    page = report_page(video, tmp_path, meta, events, {"status": "complete"})
    assert "left:10.00000000%;width:10.00000000%" in page
    assert "left:90.00000000%;width:10.00000000%" in page
    assert 'data-moment="0" style="left:15.00000000%"' in page and 'data-moment="1"' not in page
    assert 'data-seek="150.000000000">Seek to feedback moment' in page
    assert "supplied intervals, no automatic detection" in page
    assert "rall%C3%A9%20%26%20clip.mp4" in page and "&lt;B&gt;" in page
    assert 'data-panel="1" hidden' in page
    assert "select(selected + 1, true)" in page
    assert "No stroke events" in report_page(video, tmp_path, meta, [], {"status": "zero_events"})


@pytest.fixture
def probe_stream(monkeypatch):
    codec = {"codec_name": "mpeg4", "pix_fmt": "yuv420p", "time_base": "1/90000"}
    monkeypatch.setattr(playback.subprocess, "check_output",
                        lambda *a, **k: json.dumps({"streams": [codec]}))
    return codec


def test_missing_ffmpeg_and_compatible_source(probe_stream, tmp_path, monkeypatch):
    monkeypatch.setattr(playback.shutil, "which", lambda _: None)
    monkeypatch.setattr(playback, "probe_video", lambda *_: pytest.fail("No encoding requested"))
    path = tmp_path / "source.mp4"
    assert playback.prepare_preview(path, tmp_path, "ffprobe")["status"] == "unavailable"
    probe_stream["codec_name"] = "h264"
    assert playback.prepare_preview(path, tmp_path, "ffprobe")["status"] == "original_compatible"


@pytest.mark.parametrize("outcome", ["match", "timing", "ffmpeg"])
def test_preview_validation_and_manifest(probe_stream, tmp_path, monkeypatch, outcome):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"source")
    stage = tmp_path / "stage"
    stage.mkdir()
    source = VideoTimeline((2., 2.04, 2.1), 2.14, 25., 2.)
    changed = VideoTimeline((2., 2.05, 2.1), 2.14, 25., 2.)
    monkeypatch.setattr(playback.shutil, "which", lambda _: "ffmpeg")
    monkeypatch.setattr(playback, "probe_video",
                        lambda src, _: changed if Path(src).name == "preview.mp4" and outcome == "timing" else source)

    def encode(command, **kwargs):
        Path(command[-1]).write_bytes(b"encoded preview")
        if outcome == "ffmpeg":
            raise subprocess.CalledProcessError(1, command, stderr="encoder failed")

    monkeypatch.setattr(playback.subprocess, "run", encode)
    preview = playback.prepare_preview(video, stage, "ffprobe")
    assert video.read_bytes() == b"source"
    if outcome != "match":
        assert preview["status"] == "unavailable" and not (stage / "preview.mp4").exists()
        assert ("differs from source" if outcome == "timing" else "encoder failed") in preview["reason"]
        return
    target = tmp_path / "report"
    publish_report(stage, target, video, dict(timeline={"fingerprint": source.fingerprint},
                   readiness={"assets": {}}, playback=preview), [], "zero_events")
    assert validate_report(target)["outputs"]["preview.mp4"] == preview["sha256"]
    assert 'src="preview.mp4"' in (target / "index.html").read_text(encoding="utf-8")
    (target / "preview.mp4").write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum mismatch"):
        validate_report(target)

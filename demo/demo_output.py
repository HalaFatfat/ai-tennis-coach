"""Portable report artifacts and a browser-based source-video event inspector."""

import csv
import json
import os
from html import escape
from pathlib import Path
from urllib.parse import quote

import numpy as np

from demo.annotation_session import source_sha256
from detector.dataset import fingerprint


def _numpy(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Unsupported JSON value: {type(value).__name__}")


def strict_json(value):
    return json.dumps(value, default=_numpy, ensure_ascii=False, indent=2, allow_nan=False)


def summarize(events, status):
    return dict(
        status=status, detected_events=len(events),
        classified_events=sum(e["classification_status"] == "classified" for e in events),
        unclassified_events=sum(e["classification_status"] != "classified" for e in events),
        technique_feedback=sum(e["feedback_status"] == "ok" for e in events),
        suppressed_feedback=sum(e["feedback_status"] in {"uncertain_stroke", "insufficient_evidence"} for e in events),
        missing_references=sum(e["feedback_status"] == "missing_reference" for e in events),
        expert_comparisons=sum(e["visualization_status"] == "comparison" for e in events),
        partial_or_unavailable_visualizations=sum(e["visualization_status"] != "comparison" for e in events),
        detection_completed=status in {"complete", "partial", "zero_events", "no_usable_detection_windows"},
    )


def csv_event(event):
    candidate, prediction, feedback = (event.get(k, {}) for k in ("candidate", "prediction", "feedback"))
    base = {key: event.get(key) for key in (
        "event_id", "detector", "score_type", "score", "start_time_s", "end_time_s", "source_start_frame",
        "source_end_frame", "processing_start_frame", "processing_end_frame", "processing_span",
        "classification_status", "family", "feedback_status", "visualization_status", "visualization_path",
    )}
    frame = event.get("visualization", {}).get("frame") or {}
    return dict(base, candidate_start=candidate.get("start_processing_frame"),
                candidate_end=candidate.get("end_processing_frame"), candidate_frames=candidate.get("frame_count"),
                candidate_start_pts_s=candidate.get("start_time_s"), candidate_duration_s=candidate.get("duration_s"),
                stroke=prediction.get("stroke"), class_probability=prediction.get("probability"),
                sentence=feedback.get("sentence"), feedback_processing_frame=frame.get("processing_frame"),
                feedback_pts_s=frame.get("timestamp_s"), feedback_source_frame=frame.get("source_frame"),
                feedback_source_frame_pts_s=frame.get("source_frame_pts_s"),
                classification_warnings=" ".join(event.get("classification_warnings", [])),
                reasons=strict_json(event.get("reasons", {})))


def _video_link(video, directory):
    try:
        return quote(Path(os.path.relpath(video, directory)).as_posix())
    except ValueError:  # Different Windows drives.
        return video.as_uri()


def _seek_button(time, start, label):
    return f'<button type="button" data-seek="{max(0, time - start):.9f}">{escape(label)}</button>'


def _event_card(event, stream_start):
    e = escape
    prediction = event.get("prediction", {})
    classification = event["classification_status"]
    if prediction:
        classification = f'{prediction["stroke"]} ({prediction["probability"]:.1%})'
        family = event["family"]
        classification += f' | Family: {family.replace("_", " ")} ({event["family_probabilities"][family]:.1%})'
    feedback = event.get("feedback", {}).get("sentence", "")
    visual = event.get("visualization", {})
    frame = visual.get("frame")
    seek = _seek_button(event["start_time_s"], stream_start, "Seek to event start")
    candidate = event.get("candidate")
    if candidate:
        seek += _seek_button(candidate["start_time_s"], stream_start, "Seek to candidate start")
    if frame and frame["timestamp_s"] is not None:
        seek += _seek_button(frame["timestamp_s"], stream_start, "Seek to feedback moment")
    context = visual.get("player_context")
    if context and context["timestamp_s"] is not None:
        seek += _seek_button(context["timestamp_s"], stream_start, "Seek to player context")
    comparison = ""
    if event.get("visualization_path"):
        comparison = (f'<img loading="lazy" src="{e(event["visualization_path"], quote=True)}" '
                      'alt="Player and expert visualization">')
    return f"""<article>
<h2>{e(event["event_id"])} · {event["start_time_s"]:.3f}–{event["end_time_s"]:.3f} s PTS</h2>
<p>Detection · {e(event["detector"])} · {event["score"]:.4g} {e(event["score_type"])}</p>
<p>Classification · {e(classification)}<br>Feedback · {e(event["feedback_status"])}
<br>Visualization · {e(event["visualization_status"])}</p>
<p>{e(feedback)}</p><p>{e(" ".join(event.get("classification_warnings", [])))}</p>{seek}
<details><summary>Event details</summary><pre>{e(strict_json(event))}</pre></details>
{comparison}</article>"""


def report_page(video, target, metadata, events, summary):
    src = escape(_video_link(video, target), quote=True)
    start = metadata.get("timeline", {}).get("stream_start_s", 0)
    cards = "\n".join(_event_card(event, start) for event in events)
    details = {key: metadata[key] for key in ("failure", "readiness") if key in metadata}
    return f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Tennis stroke review</title>
<style>
body {{margin: 2rem auto; padding: 0 1rem; max-width: 70rem; background: #111820; color: #edf3f4;
font: 1rem/1.5 system-ui, sans-serif}} a {{color: #a4e4ee}}
video, img {{display: block; max-width: 100%; margin: 1rem 0}} video {{max-height: 55vh}}
article {{background: #1e2a34; padding: 1rem; margin: 1rem 0; border-radius: .5rem}}
button {{margin: .25rem; padding: .45rem; cursor: pointer}} pre {{white-space: pre-wrap; overflow-wrap: anywhere}}
</style>
<h1>Tennis stroke review</h1>
<p>{escape(video.name)} · {escape(summary["status"].replace("_", " "))} · {len(events)} detected events</p>
<video id="source" controls preload="metadata" src="{src}"></video>
<p>Browser seeking is approximate. See the exported timestamps and frame indices for precise source timing.</p>
<p id="seek-status" aria-live="polite"></p>
<p><a href="{src}">Open source video</a> · <a href="events.csv">Events CSV</a> ·
<a href="manifest.json">Run manifest</a></p>
<details><summary>Runtime assets and status</summary><pre>{escape(strict_json(details))}</pre></details>
{cards}
<script>
const video = document.getElementById('source');
const status = document.getElementById('seek-status');
document.querySelectorAll('[data-seek]').forEach(button => {{
  button.addEventListener('click', () => {{
    const seek = () => {{
      video.currentTime = Number(button.dataset.seek);
      status.textContent = 'Approximate playback position: ' + video.currentTime.toFixed(3) + ' s.';
      video.scrollIntoView({{block: 'center'}});
    }};
    if (video.readyState >= 1) seek();
    else {{
      status.textContent = 'Waiting for source metadata. Open the source directly if playback is unavailable.';
      video.addEventListener('loadedmetadata', seek, {{once: true}});
    }}
  }});
}});
</script></html>"""


def publish_report(stage, target, video, metadata, events, status):
    summary = summarize(events, status)
    if "scored_windows" in metadata:
        summary["scored_windows"] = metadata["scored_windows"]
    if "failure" in metadata:
        summary["failure"] = metadata["failure"]
    if status == "missing_or_incompatible_assets":
        assets = metadata["readiness"]["assets"]
        summary["detection_asset_issues"] = {
            name: assets[name]["reason"] for name in ("video", "pose_model", "detector", "ffprobe")
            if assets[name]["status"] != "available"
        }
    (stage / "events.json").write_text(strict_json(events), encoding="utf-8")
    (stage / "summary.json").write_text(strict_json(summary), encoding="utf-8")
    with (stage / "events.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(csv_event({})))
        writer.writeheader()
        writer.writerows(csv_event(event) for event in events)
    (stage / "index.html").write_text(report_page(video, target, metadata, events, summary), encoding="utf-8")
    outputs = {path.relative_to(stage).as_posix(): source_sha256(path)
               for path in sorted(stage.rglob("*")) if path.is_file()}
    manifest = json.loads(strict_json(dict(metadata, status=status, outputs=outputs)))
    (stage / "manifest.json").write_text(strict_json(dict(manifest, fingerprint=fingerprint(manifest))),
                                         encoding="utf-8")
    stage.rename(target)
    return dict(summary, output_path=str(target), report=str(target / "index.html"))


def validate_report(directory):
    directory = Path(directory).resolve()
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    digest = manifest.pop("fingerprint")
    if fingerprint(manifest) != digest:
        raise ValueError("Demo manifest fingerprint mismatch")
    files = {path.relative_to(directory).as_posix(): path
             for path in directory.rglob("*") if path.is_file() and path != directory / "manifest.json"}
    if set(files) != set(manifest["outputs"]):
        raise ValueError("Unexpected demo output inventory")
    for name, path in files.items():
        if not path.resolve().is_relative_to(directory) or source_sha256(path) != manifest["outputs"][name]:
            raise ValueError(f"Demo artifact checksum mismatch: {name}")
    source = manifest["readiness"]["assets"].get("video", {})
    if source.get("status") == "available" and source_sha256(source["path"]) != source["sha256"]:
        raise ValueError("Demo source checksum mismatch")
    return dict(manifest, fingerprint=digest)

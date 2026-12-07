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


def _caption(value):
    return str(value).replace("_", " ").strip().capitalize()


def _percent(value):
    return "Unavailable" if value is None else f"{value:.1%}"


def _event_card(event, start, index, contact):
    pred, feedback = event.get("prediction", {}), event.get("feedback", {})
    family = event.get("family", "")
    visual = event.get("visualization", {})
    frame = visual.get("frame") or {}
    classified = ""
    if pred:
        family_p = event.get("family_probabilities", {}).get(family)
        top = "".join(f'<li>{escape(row["stroke"])} <b>{_percent(row["probability"])}</b></li>'
                      for row in pred.get("top3", []))
        distribution = "".join(f'<li>{escape(name)} <b>{_percent(value)}</b></li>'
                               for name, value in pred.get("probabilities", {}).items())
        classified = f"""
        <div class="prediction"><div><span>Predicted family</span><strong>{escape(_caption(family))}</strong>
        <small>Family confidence {_percent(family_p)}</small></div><div><span>Detailed stroke</span>
        <strong>{escape(pred["stroke"])}</strong><small>Class confidence {_percent(pred.get("probability"))}</small></div></div>
        <ul class="probabilities">{top}</ul>
        <details><summary>Full class probability distribution</summary><ul class="probabilities">{distribution}</ul></details>"""
    compares = event.get("visualization_path")
    image = (f'<img src="{escape(quote(compares), quote=True)}" alt="Player and expert skeleton panel">'
             if compares else '<p class="muted">Skeleton comparison unavailable.</p>')
    seek = _seek_button(event["start_time_s"], start, "Seek to event start")
    candidate = event.get("candidate")
    if candidate:
        seek += _seek_button(candidate["start_time_s"], start, "Seek to candidate start")
    if contact is not None:
        seek += _seek_button(contact, start, "Seek to estimated contact")
    if frame.get("timestamp_s") is not None:
        seek += _seek_button(frame["timestamp_s"], start, "Seek to feedback moment")
    context = visual.get("player_context") or {}
    if context.get("timestamp_s") is not None:
        seek += _seek_button(context["timestamp_s"], start, "Seek to player context")
    reason = event.get("reasons", {})
    warning = " ".join(event.get("classification_warnings", []))
    feedback_status = _caption(event["feedback_status"])
    evidence = feedback.get("evidence")
    items = feedback.get("feedback", [])
    if items and items[0].get("evidence") == "exploratory":
        evidence = "exploratory"
    explanation = {"uncertain_stroke": "Technique feedback withheld because the stroke family is uncertain.",
                   "insufficient_evidence": "The poses may be shown while technique advice is withheld.",
                   "missing_reference": "The expert reference is unavailable.",
                   "no_major_difference": "No major difference was reported on the measures assessed."}
    details = [f'Estimated contact {contact:.3f} s PTS'] if contact is not None else []
    if frame.get("timestamp_s") is not None:
        details.append(f'Feedback {frame["timestamp_s"]:.3f} s PTS')
        details.append(f'Source mapping: {_caption(frame.get("source_mapping", "unavailable"))}')
    note = explanation.get(event["feedback_status"], reason.get("feedback", ""))
    if evidence == "exploratory":
        note = "Exploratory evidence · interpret this cue with caution."
    interval = f'{event["start_time_s"]:.3f}–{event["end_time_s"]:.3f} s PTS'
    return f"""<article class="event-panel" data-panel="{index}" {'hidden' if index else ''}>
    <div class="section-heading"><h2>{escape(event["event_id"])} · {interval}</h2>
    <span class="pill">{escape(_caption(event["classification_status"]))}</span></div>
    {classified}<p class="muted">{escape(reason.get("classification", ""))}</p>
    {'<p class="notice">'+escape(warning)+'</p>' if warning else ''}
    <div class="feedback"><h3>Technique feedback</h3><span class="pill">{escape(feedback_status)}</span>
    {'<p class="muted">Evidence · '+escape(_caption(evidence))+'</p>' if evidence else ''}
    <p>{escape(feedback.get("sentence", ""))}</p><p class="muted">{escape(note)}</p>
    <p class="muted">{escape(" · ".join(details))}</p><div class="seeks">{seek}</div></div>
    <div class="skeleton"><h3>Skeleton comparison</h3><span class="pill">{escape(_caption(event["visualization_status"]))}</span>{image}</div>
    <details><summary>Event details and source mapping</summary><pre>{escape(strict_json(event))}</pre></details></article>"""


def _timeline_markup(events, first, end, controlled):
    duration = max(0.0, end - first)
    def position(pts):
        return 100 * max(0.0, min(duration, pts - first)) / duration if duration else 0

    bars, rows = [], []
    for i, event in enumerate(events):
        lo, hi = position(event["start_time_s"]), position(event["end_time_s"])
        title = escape(event["event_id"], quote=True)
        bars.append(f'<button type="button" data-select="{i}" aria-label="Select {title}" '
                    f'style="left:{lo:.8f}%;width:{hi-lo:.8f}%" title="{title}"></button>')
        frame = event.get("visualization", {}).get("frame") or {}
        if frame.get("timestamp_s") is not None:
            pos = position(frame["timestamp_s"])
            bars.append(f'<span class="moment" data-moment="{i}" style="left:{pos:.8f}%" hidden></span>')
        pred = event.get("prediction", {})
        text = pred.get("stroke") or _caption(event["classification_status"])
        confidence = _percent(event.get("family_probabilities", {}).get(event.get("family")))
        rows.append(f'<button type="button" class="event-row" data-select="{i}"><b>{title}</b>'
                    f'<span>{event["start_time_s"]:.3f}–{event["end_time_s"]:.3f} s PTS</span>'
                    f'<span>{escape(text)}</span><span>Family {confidence}</span>'
                    f'<span>{escape(_caption(event["feedback_status"]))}</span></button>')
    label = "Supplied intervals" if controlled else "Stroke events"
    return f"""<section class="card timeline"><div class="section-heading"><h2>{label}</h2>
      <div class="nav"><button type="button" id="previous" disabled>Previous</button>
      <button type="button" id="next" disabled>Next</button></div></div>
      <div class="track" aria-label="Full video stroke timeline">{"".join(bars)}</div>
      <div class="ruler"><span>0.000 s</span><span>{duration:.3f} s</span></div>
      <div class="event-list">{"".join(rows) or "<p class='muted'>No stroke events in this recording.</p>"}</div></section>"""


def report_page(video, target, metadata, events, summary):
    original = escape(_video_link(video, target), quote=True)
    playback = metadata.get("playback", {})
    src = escape(quote(playback["path"]), quote=True) if playback.get("status") == "verified" else original
    timeline = metadata.get("timeline", {})
    start = timeline.get("stream_start_s", 0)
    end = timeline.get("end_pts_s", start + timeline.get("duration_s", 0))
    controlled = metadata.get("automatic_detection") is False or "supplied_intervals" in summary
    mode = "Controlled validation · supplied intervals, no automatic detection" if controlled else "Automatic detection"
    contacts = metadata.get("presentation_contacts", {})
    cards = "".join(_event_card(event, start, i, contacts.get(event["event_id"]))
                    for i, event in enumerate(events))
    counters = (("Supplied intervals" if controlled else "Stroke events", len(events)),
                ("Classified", summary.get("classified_events", 0)), ("Unclassified", summary.get("unclassified_events", 0)),
                ("Technique feedback", summary.get("technique_feedback", 0)),
                ("Expert comparisons", summary.get("expert_comparisons", 0)))
    metrics = "".join(f'<div><strong>{value}</strong><span>{label}</span></div>' for label, value in counters)
    css = Path(__file__).with_name("dashboard.css").read_text(encoding="utf-8")
    js = Path(__file__).with_name("dashboard.js").read_text(encoding="utf-8")
    playback_note = ("Playing a timeline-verified H.264 preview. Source mappings refer to the original."
                     if playback.get("status") == "verified" else playback.get("reason", "Playing the original source."))
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>AI Tennis Coach</title><style>{css}</style></head><body><main>
<header><div><h1>AI Tennis Coach</h1><p>Stroke analysis and technique feedback</p></div>
<div class="run"><span class="pill">{escape(_caption(summary["status"]))}</span><p>{mode}</p></div></header>
<section class="metrics" aria-label="Run summary">{metrics}</section>
{_timeline_markup(events, start, end, controlled)}
<div class="workspace"><section class="card video"><div class="section-heading"><h2>Video</h2></div>
<p class="filename">{escape(video.name)}</p><video id="source" controls playsinline preload="metadata" src="{src}"></video>
<p class="muted">{escape(playback_note)}</p>
<p class="muted">Browser seeking is approximate. Exported timestamps and frame indices preserve source timing.</p>
<p id="seek-status" role="status"></p></section>
<section class="card analysis" aria-label="Selected stroke">{cards or '<h2>No stroke selected</h2><p class="muted">There are no events to review.</p>'}</section></div>
<footer class="card"><nav aria-label="Run exports"><a href="{original}">Original video</a><a href="events.csv">Events CSV</a>
<a href="events.json">Events JSON</a><a href="manifest.json">Run manifest</a></nav>
<details><summary>Runtime assets and technical metadata</summary><pre>{escape(strict_json(metadata))}</pre></details></footer>
</main><script>{js}</script></body></html>"""

def publish_report(stage, target, video, metadata, events, status):
    metadata = dict(metadata)
    summary = summarize(events, status)
    if metadata.get("automatic_detection") is False:
        summary.update(detected_events=0, detection_completed=False, supplied_intervals=len(events))
    timeline_path = stage / "timeline.npz"
    if timeline_path.is_file():
        with np.load(timeline_path, allow_pickle=False) as timeline:
            pts = timeline["timestamps"]
            contacts = {}
            for event in events:
                frame = event.get("visualization", {}).get("contact_frame")
                mapping = event.get("candidate", {}).get("stroke_to_processing", [])
                if type(frame) is int and 0 <= frame < len(mapping) and 0 <= mapping[frame] < len(pts):
                    contacts[event["event_id"]] = float(pts[mapping[frame]])
            metadata["presentation_contacts"] = contacts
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
    playback = manifest.get("playback", {})
    if playback.get("status") == "verified" and (
        playback.get("path") not in files
        or manifest["outputs"][playback["path"]] != playback.get("sha256")
        or playback.get("timeline_fingerprint") != manifest.get("timeline", {}).get("fingerprint")
    ):
        raise ValueError("Demo preview provenance mismatch")
    for name, path in files.items():
        if not path.resolve().is_relative_to(directory) or source_sha256(path) != manifest["outputs"][name]:
            raise ValueError(f"Demo artifact checksum mismatch: {name}")
    source = manifest["readiness"]["assets"].get("video", {})
    if source.get("status") == "available" and source_sha256(source["path"]) != source["sha256"]:
        raise ValueError("Demo source checksum mismatch")
    return dict(manifest, fingerprint=digest)

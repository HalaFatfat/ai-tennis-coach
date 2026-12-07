"""Read and validate versioned exports from the D1 annotation tool."""

import csv
import hashlib
import json
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

from demo.annotation_session import (
    AnnotationSession, Interval, Recording, TABLES, VideoTimeline, consolidate_recordings,
    identifier, probe_video, source_sha256,
)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode('utf-8')).hexdigest()


def known(value):
    return value.strip().casefold() not in ('', 'unknown', 'unverified', 'pending', 'tbd', 'n/a')


def reviewed_remainder(tables, *, remove_strokes=False):
    """Subtract excluded intervals, optionally also removing annotated strokes."""
    blocked = tables['excluded'] + (tables['strokes'] if remove_strokes else [])
    blocked = sorted(blocked, key=lambda row: row.start_frame)
    for reviewed in tables['reviewed']:
        cursor = reviewed.start_frame
        for row in blocked:
            if row.end_frame <= cursor:
                continue
            if row.start_frame >= reviewed.end_frame:
                break
            if cursor < row.start_frame:
                yield Interval(cursor, row.start_frame)
            cursor = max(cursor, row.end_frame)
            if cursor >= reviewed.end_frame:
                break
        if cursor < reviewed.end_frame:
            yield Interval(cursor, reviewed.end_frame)


@dataclass
class DatasetEntry:
    recording: Recording
    timeline: VideoTimeline | None
    tables: dict | None
    reasons: list

    @property
    def eligible(self):
        return not self.reasons


@dataclass
class Dataset:
    version: str
    entries: list
    evidence: dict

    @property
    def eligible(self):
        return [entry for entry in self.entries if entry.eligible]

    @property
    def fingerprint(self):
        return fingerprint({'version': self.version, 'inputs': self.evidence})


def read_recording(folder, version):
    with (folder / 'recordings.csv').open(encoding='utf-8-sig', newline='') as source:
        rows = list(csv.DictReader(source))
    if len(rows) != 1:
        raise ValueError(f'{folder.name}: recordings.csv must contain exactly one recording')
    row = rows[0]
    try:
        row['fps'] = float(row['fps'])
        row['frame_count'] = int(row['frame_count'])
        record = Recording(**row)
        for key in ('player_id', 'camera_angle', 'source_url', 'source_group_id', 'reuse_permission'):
            value = getattr(record, key)
            if not value or value.strip() != value:
                raise ValueError(f'{key} must be explicit and have no surrounding spaces')
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise ValueError(f'{folder.name}: invalid recordings.csv: {exc}') from exc
    if record.dataset_version != version or record.recording_id != folder.name:
        raise ValueError(f'{folder.name}: recording ID or dataset version disagrees with directory')
    identifier(record.recording_id, 'Recording ID')
    return record


def input_checksums(folder):
    names = ['recordings.csv', *TABLES.values(), 'session.json']
    hashes = {name: source_sha256(folder / name) if (folder / name).is_file() else None for name in names}
    if hashes['session.json']:
        try:
            state = json.loads((folder / 'session.json').read_text(encoding='utf-8'))
            state.pop('frame', None)  # Navigation alone must not make a split stale.
            hashes['session.json'] = fingerprint(state)
        except (ValueError, TypeError, AttributeError):
            pass  # The loader diagnoses malformed sessions and retains their raw hash.
    return hashes


def inspect_recording(root, folder, record, ffprobe):
    checksums = input_checksums(folder)
    evidence = dict(checksums=checksums, source_sha256=None)
    reasons = []
    if not known(record.player_id):
        reasons.append('verified player ID missing')
    if record.reuse_permission != 'confirmed':
        reasons.append(f'reuse permission is {record.reuse_permission!r}, expected confirmed')
    if not known(record.source_group_id):
        reasons.append('source group ID missing')

    timeline = tables = None
    try:
        relative = Path(record.video_path)
        video = (root / relative).resolve()
        if relative.is_absolute() or '..' in relative.parts or not video.is_relative_to(root / 'raw'):
            raise ValueError('video path must resolve to a relative path beneath raw/')
        if not video.is_file():
            raise ValueError(f'source video missing: {record.video_path}')
        before = video.stat()
        evidence['source_sha256'] = source_sha256(video)
        if evidence['source_sha256'] != record.sha256:
            raise ValueError('source video checksum mismatch')
        timeline = probe_video(video, ffprobe)
        if timeline.fps != record.fps:
            raise ValueError('source FPS differs from recording metadata')
        session = AnnotationSession(folder, record, timeline)
        if not session.restore():
            raise ValueError('session.json missing; cannot verify export freshness')
        tables = session.read_csv()
        for key, rows in session.tables.items():
            if tables[key] != sorted(rows, key=lambda row: row.start_frame):
                raise ValueError(f'stale CSV export: {TABLES[key]} differs from session.json')
        if input_checksums(folder) != checksums:
            raise ValueError('session or exports changed while being read')
        after = video.stat()
        if (before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
            raise ValueError('source video changed while being read')
        if not any(reviewed_remainder(tables)):
            reasons.append('no eligible reviewed footage after exclusions')
    except (KeyError, OSError, ValueError, TypeError, subprocess.CalledProcessError) as exc:
        detail = (exc.stderr or str(exc)).strip() if isinstance(exc, subprocess.CalledProcessError) else str(exc)
        reasons.append(detail)
        tables = None
    return DatasetEntry(record, timeline, tables, reasons), evidence


def load_dataset(collection_root, version, ffprobe='ffprobe'):
    root = Path(collection_root).resolve()
    identifier(version, 'Dataset version')
    annotations = root / 'datasets' / version / 'annotations'
    if not annotations.is_dir():
        raise ValueError(f'Annotation directory missing: {annotations}')
    folders = sorted((path for path in annotations.iterdir() if path.is_dir()), key=lambda path: path.name)
    if not folders:
        raise ValueError('No recording sessions found')

    records, entries, evidence = [], [], {}
    for folder in folders:
        try:
            record = read_recording(folder, version)
        except FileNotFoundError:
            evidence[folder.name] = {'checksums': input_checksums(folder),
                                     'reasons': ['recordings.csv missing; export the session from D1']}
            continue
        records.append(record)
    if len(consolidate_recordings(records)) != len(records):
        raise ValueError('Duplicate recording IDs in annotation directories')
    for record in records:
        entry, checks = inspect_recording(root, annotations / record.recording_id, record, ffprobe)
        entries.append(entry)
        evidence[record.recording_id] = dict(recording=asdict(record), reasons=entry.reasons, **checks)
    return Dataset(version, entries, evidence)

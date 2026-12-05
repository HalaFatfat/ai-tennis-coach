"""Frame intervals and on-disk state for the manual D1 annotator."""

import csv
import hashlib
import json
import math
import os
import re
import subprocess
import tempfile
from bisect import bisect_right
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path

from models.families import FAMILIES


@dataclass(frozen=True)
class VideoTimeline:
    timestamps: tuple
    end_time: float
    fps: float
    stream_start: float = 0.0

    def __post_init__(self):
        if (not self.timestamps or not all(map(math.isfinite, self.timestamps))
                or any(a >= b for a, b in zip(self.timestamps, self.timestamps[1:]))
                or not math.isfinite(self.end_time) or self.end_time <= self.timestamps[-1]
                or not math.isfinite(self.stream_start) or not math.isfinite(self.fps) or self.fps < 0):
            raise ValueError('Video needs strictly increasing presentation timestamps and a valid end time')

    @property
    def fingerprint(self):
        encoded = json.dumps([self.timestamps, self.end_time, self.stream_start], allow_nan=False)
        return hashlib.sha256(encoded.encode('ascii')).hexdigest()

    def boundary_time(self, frame):
        return self.end_time if frame == len(self.timestamps) else self.timestamps[frame]

    def frame_at(self, timestamp):
        if not math.isfinite(timestamp):
            raise ValueError('Timestamp must be finite')
        return max(0, bisect_right(self.timestamps, timestamp) - 1)


def probe_video(path, ffprobe):
    result = subprocess.run(
        [str(ffprobe), '-v', 'error', '-select_streams', 'v:0', '-show_streams',
         '-show_frames', '-show_entries',
         'stream=time_base,avg_frame_rate,start_pts,duration_ts:frame=best_effort_timestamp,duration,pkt_duration',
         '-of', 'json', str(path)], capture_output=True, text=True, check=True,
    )
    data = json.loads(result.stdout)
    if result.stderr.strip():
        raise ValueError(f'FFprobe reported decoding errors: {result.stderr.strip()}')
    try:
        stream = data['streams'][0]
        frames = data['frames']
        base = Fraction(stream['time_base'])
        ticks = [int(frame['best_effort_timestamp']) for frame in frames]
        start = int(stream.get('start_pts', ticks[0]))
        duration = int(frames[-1].get('duration') or frames[-1].get('pkt_duration') or 0)
        end = ticks[-1] + duration
        if not duration and 'duration_ts' in stream:
            end = start + int(stream['duration_ts'])
        rate = Fraction(stream['avg_frame_rate']) if stream['avg_frame_rate'] != '0/0' else 0
    except (KeyError, IndexError, ValueError, ZeroDivisionError) as exc:
        raise ValueError('FFprobe could not establish the video frame timeline') from exc
    return VideoTimeline(tuple(float(tick * base) for tick in ticks), float(end * base),
                         float(rate), float(start * base))


@dataclass(frozen=True)
class Recording:
    dataset_version: str
    recording_id: str
    video_path: str
    player_id: str
    camera_angle: str
    source_url: str
    source_group_id: str
    reuse_permission: str
    fps: float
    frame_count: int
    sha256: str
    timeline_sha256: str


def identifier(value, label):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', value):
        raise ValueError(f'{label} must contain only letters, digits, underscores, and hyphens')
    return value


def session_directory(collection_root, dataset_version, recording_id):
    version = identifier(dataset_version, 'Dataset version')
    name = identifier(recording_id, 'Recording ID')
    return Path(collection_root).resolve() / 'datasets' / version / 'annotations' / name


def source_sha256(path):
    with Path(path).open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def recording_for(path, collection_root, dataset_version, recording_id, timeline, *,
                  player_id='', camera_angle='', source_url='', source_group_id='', reuse_permission='unknown'):
    path = Path(path).resolve()
    try:
        relative = path.relative_to(Path(collection_root).resolve()).as_posix()
    except ValueError as exc:
        raise ValueError('Video must be inside the collection root') from exc
    version = identifier(dataset_version, 'Dataset version')
    recording_id = identifier(recording_id, 'Recording ID')
    if reuse_permission not in ('unknown', 'pending', 'confirmed', 'denied'):
        raise ValueError('Invalid reuse permission status')
    metadata = [value.strip() or 'unknown' for value in (player_id, camera_angle, source_url, source_group_id)]
    return Recording(version, recording_id, relative, *metadata, reuse_permission,
                     timeline.fps, len(timeline.timestamps), source_sha256(path), timeline.fingerprint)


def consolidate_recordings(recordings):
    """Return unique manifest records for one version, rejecting inconsistent identities."""
    by_id, by_source, by_path = {}, {}, {}
    version = None
    for record in recordings:
        version = record.dataset_version if version is None else version
        if record.dataset_version != version:
            raise ValueError('Cannot consolidate different dataset versions')
        key = record.recording_id.casefold()
        if ((key in by_id and by_id[key] != record)
                or by_source.get(record.sha256, key) != key
                or by_path.get(record.video_path.casefold(), key) != key):
            raise ValueError(f'Conflicting or duplicate recording identity: {record.recording_id}')
        by_id[key] = record
        by_source[record.sha256] = key
        by_path[record.video_path.casefold()] = key
    return [by_id[key] for key in sorted(by_id)]


@dataclass(frozen=True)
class Interval:
    start_frame: int
    end_frame: int
    stroke_type: str = ''


TABLES = {'strokes': 'strokes.csv', 'reviewed': 'reviewed_intervals.csv',
          'excluded': 'excluded_intervals.csv'}
INTERVAL_FIELDS = ['recording_id', 'start_frame', 'end_frame', 'start_time_s', 'end_time_s']


def overlaps(a, b):
    return a.start_frame < b.end_frame and b.start_frame < a.end_frame


def validate(tables, frame_count):
    if set(tables) != set(TABLES):
        raise ValueError('Expected strokes, reviewed intervals, and excluded intervals')
    for kind, entries in tables.items():
        for item in entries:
            if (type(item.start_frame) is not int or type(item.end_frame) is not int
                    or not 0 <= item.start_frame < item.end_frame <= frame_count):
                raise ValueError(f'Interval must satisfy 0 ≤ start < end ≤ {frame_count}')
            if kind == 'strokes' and item.stroke_type not in FAMILIES:
                raise ValueError('Select one of the six stroke families')
            if kind != 'strokes' and item.stroke_type:
                raise ValueError('Only stroke intervals can have a stroke label')
        ordered = sorted(entries, key=lambda item: item.start_frame)
        if any(overlaps(a, b) for a, b in zip(ordered, ordered[1:])):
            raise ValueError(f'Overlapping {kind} intervals are not allowed')
    if any(overlaps(a, b) for a in tables['strokes'] for b in tables['excluded']):
        raise ValueError('A stroke cannot overlap an excluded interval')


def validate_for_export(tables, frame_count):
    validate(tables, frame_count)
    reviewed = sorted(tables['reviewed'], key=lambda item: item.start_frame)
    for stroke in tables['strokes']:
        covered = stroke.start_frame
        for interval in reviewed:
            if interval.start_frame > covered:
                break
            covered = max(covered, interval.end_frame)
            if covered >= stroke.end_frame:
                break
        if covered < stroke.end_frame:
            raise ValueError(f'Stroke [{stroke.start_frame}, {stroke.end_frame}) needs complete reviewed coverage before export')


def atomic_write(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    dest = tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', newline='',
                                       dir=path.parent, delete=False)
    temp = Path(dest.name)
    try:
        with dest:
            write(dest)
            dest.flush()
            os.fsync(dest.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


class AnnotationSession:
    def __init__(self, folder, recording, timeline):
        self.folder = Path(folder)
        self.recording = recording
        self.timeline = timeline
        if (recording.frame_count != len(timeline.timestamps)
                or recording.timeline_sha256 != timeline.fingerprint):
            raise ValueError('Recording and presentation timestamp mapping disagree')
        self.tables = {kind: [] for kind in TABLES}
        self.frame = 0

    @property
    def recovery_path(self):
        return self.folder / 'session.json'

    @contextmanager
    def writer_lock(self):
        """Hold one OS file lock per session. The OS releases it after a crash."""
        self.folder.mkdir(parents=True, exist_ok=True)
        with (self.folder / '.session.lock').open('a+b') as lock:
            try:
                if os.name == 'nt':
                    import msvcrt
                    lock.seek(0)
                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise ValueError('Session already has an active writer or cannot be locked') from exc
            yield

    def save(self, tables=None, frame=None):
        tables = self.tables if tables is None else tables
        frame = self.frame if frame is None else frame
        validate(tables, self.recording.frame_count)
        if type(frame) is not int or not 0 <= frame < self.recording.frame_count:
            raise ValueError('Invalid recovery frame')
        state = {'version': 2, 'recording': asdict(self.recording), 'frame': frame,
                 'intervals': {kind: [asdict(item) for item in entries]
                               for kind, entries in tables.items()}}
        atomic_write(self.recovery_path, lambda dest: json.dump(state, dest, indent=2))
        self.tables, self.frame = tables, frame

    def restore(self):
        if not self.recovery_path.exists():
            return False
        data = json.loads(self.recovery_path.read_text(encoding='utf-8'))
        if data['version'] != 2:
            raise ValueError('Unsupported session schema. Preserve the original session before migration')
        if data['recording'] != asdict(self.recording):
            raise ValueError('Saved session belongs to a different recording, timeline, version, or metadata')
        tables = {kind: [Interval(**item) for item in rows]
                  for kind, rows in data['intervals'].items()}
        validate(tables, self.recording.frame_count)
        if type(data['frame']) is not int or not 0 <= data['frame'] < self.recording.frame_count:
            raise ValueError('Invalid recovery frame')
        self.tables, self.frame = tables, data['frame']
        return True

    def change(self, kind, item=None, index=None, frame=None):
        tables = {name: rows.copy() for name, rows in self.tables.items()}
        rows = tables[kind]
        if index is None:
            rows.append(item)
        elif item is None:
            del rows[index]
        else:
            rows[index] = item
        rows.sort(key=lambda entry: entry.start_frame)
        self.save(tables, frame=frame)

    def export_csv(self):
        def write_table(path, fields, rows):
            def write(dest):
                writer = csv.DictWriter(dest, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
            atomic_write(path, write)

        validate_for_export(self.tables, self.recording.frame_count)
        for kind, name in TABLES.items():
            rows = []
            for interval in self.tables[kind]:
                row = dict(recording_id=self.recording.recording_id,
                           start_frame=interval.start_frame, end_frame=interval.end_frame,
                           start_time_s=self.timeline.boundary_time(interval.start_frame),
                           end_time_s=self.timeline.boundary_time(interval.end_frame))
                if kind == 'strokes':
                    row['stroke_type'] = interval.stroke_type
                rows.append(row)
            fields = INTERVAL_FIELDS + (['stroke_type'] if kind == 'strokes' else [])
            write_table(self.folder / name, fields, rows)
        recording = asdict(self.recording)
        write_table(self.folder / 'recordings.csv', list(recording), [recording])

    def read_csv(self, folder=None):
        source = self.folder if folder is None else Path(folder)

        def read(name, fields):
            with (source / name).open(encoding='utf-8-sig', newline='') as file:
                reader = csv.DictReader(file)
                if not reader.fieldnames or len(reader.fieldnames) != len(fields) or set(reader.fieldnames) != set(fields):
                    raise ValueError(f'Unexpected columns in {name}')
                return list(reader)

        recording = asdict(self.recording)
        expected = {key: str(value) for key, value in recording.items()}
        if read('recordings.csv', recording) != [expected]:
            raise ValueError('CSV recording metadata does not match the current recording')
        tables = {}
        for kind, name in TABLES.items():
            fields = INTERVAL_FIELDS + (['stroke_type'] if kind == 'strokes' else [])
            entries = []
            for row in read(name, fields):
                if row['recording_id'] != self.recording.recording_id:
                    raise ValueError(f'Recording ID mismatch in {name}')
                start, end = int(row['start_frame']), int(row['end_frame'])
                if not 0 <= start < end <= self.recording.frame_count:
                    raise ValueError(f'Invalid frame bounds in {name}')
                for key, frame in [('start_time_s', start), ('end_time_s', end)]:
                    if not math.isclose(float(row[key]), self.timeline.boundary_time(frame), abs_tol=1e-6, rel_tol=0):
                        raise ValueError(f'Timestamp does not match its frame in {name}')
                entries.append(Interval(start, end, row.get('stroke_type', '')))
            tables[kind] = sorted(entries, key=lambda entry: entry.start_frame)
        validate_for_export(tables, self.recording.frame_count)
        return tables

    def reload_csv(self, folder=None):
        self.save(self.read_csv(folder))

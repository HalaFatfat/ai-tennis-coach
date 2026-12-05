"""Build binary training windows on a uniform grid without crossing source boundaries."""

import csv
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from detector.dataset import fingerprint
from models.families import FAMILIES

WINDOW_FIELDS = ('window_id', 'dataset_version', 'split_fingerprint', 'recording_id', 'player_id',
                 'source_group_id', 'source_start_frame', 'source_end_frame', 'start_time_s', 'end_time_s',
                 'resampled_start', 'resampled_end', 'label', 'overlap_fraction', 'contributing_strokes',
                 'stroke_family', 'joint_valid_fraction', 'fully_valid_frame_fraction')


@dataclass(frozen=True)
class WindowConfig:
    duration: float = 1.0
    stride: float = 0.25
    positive_overlap: float = 0.5
    min_joint_validity: float = 1.0

    def __post_init__(self):
        if not all(math.isfinite(value) and value > 0 for value in (self.duration, self.stride)):
            raise ValueError('Window duration and stride must be finite and positive')
        if not 0 < self.positive_overlap <= 1 or not 0 < self.min_joint_validity <= 1:
            raise ValueError('Overlap and minimum joint validity must lie in (0, 1]')

    def grid(self, fps):
        # Round half up: the default stride at 18 FPS is 5 samples, not 4.
        size, step = (max(1, math.floor(value * fps + 0.5)) for value in (self.duration, self.stride))
        return dict(window_samples=size, stride_samples=step,
                    effective_duration=size / fps, effective_stride=step / fps)


def time_ranges(intervals, timeline):
    return [(timeline.boundary_time(row.start_frame), timeline.boundary_time(row.end_frame)) for row in intervals]


def merged_ranges(ranges):
    merged = []
    for a, b in sorted(ranges):
        if merged and a <= merged[-1][1]:
            merged[-1] = merged[-1][0], max(b, merged[-1][1])
        else:
            merged.append((a, b))
    return merged


def overlap(a, b, c, d):
    duration = min(b, d) - max(a, c)
    return duration if duration > 1e-9 else 0.0


def build_windows(entry, poses, split_fingerprint, config=WindowConfig()):
    """Return tensors, aligned metadata, and mutually exclusive rejection counts."""
    record, timeline, tables = entry.recording, entry.timeline, entry.tables
    fps = float(poses['fps'])
    grid = config.grid(fps)
    size, step = grid['window_samples'], grid['stride_samples']
    all_pts = poses['timestamps']
    source = poses['source_pts']
    reviewed = merged_ranges(time_ranges(tables['reviewed'], timeline))
    excluded = time_ranges(tables['excluded'], timeline)
    strokes = list(zip(tables['strokes'], time_ranges(tables['strokes'], timeline)))
    selected, metadata, counts = [], [], Counter()
    for start in range(0, len(all_pts), step):
        stop = start + size
        a, b = all_pts[start], all_pts[0] + stop / fps
        if stop > len(all_pts) or b > timeline.end_time + 1e-9:
            counts['recording_boundary'] += 1
            continue
        if any(overlap(a, b, c, d) for c, d in excluded):
            counts['excluded'] += 1
            continue
        if not any(a >= c - 1e-9 and b <= d + 1e-9 for c, d in reviewed):
            counts['unreviewed'] += 1
            continue
        spans = poses['span_id'][start:stop]
        if spans[0] < 0 or (spans != spans[0]).any() or b > poses['span_end'][start] + 1e-9:
            counts['discontinuity_or_missing_span'] += 1
            continue
        mask = poses['valid'][start:stop]
        quality = float(mask.mean())
        if quality < config.min_joint_validity or not mask.any(axis=1).all():
            counts['landmark_quality'] += 1
            continue
        contributions = [(item, overlap(a, b, c, d)) for item, (c, d) in strokes]
        contributions = [(item, seconds) for item, seconds in contributions if seconds]
        fraction = min(1.0, sum(seconds for _, seconds in contributions) / (b - a))
        if 0 < fraction < config.positive_overlap - 1e-9:
            counts['ambiguous'] += 1
            continue
        label = int(bool(contributions))
        counts['positive' if label else 'negative'] += 1
        families = sorted({item.stroke_type for item, _ in contributions})
        selected.append(np.arange(start, stop))
        key = [record.dataset_version, split_fingerprint, record.recording_id, start, stop, fps]
        metadata.append(dict(window_id=fingerprint(key), dataset_version=record.dataset_version,
                             split_fingerprint=split_fingerprint, recording_id=record.recording_id,
                             player_id=record.player_id, source_group_id=record.source_group_id,
                             source_start_frame=int(np.searchsorted(source, a + 1e-9, side='right') - 1),
                             source_end_frame=int(np.searchsorted(source, b - 1e-9, side='left')),
                             start_time_s=float(a), end_time_s=float(b), resampled_start=start,
                             resampled_end=stop, label=label, overlap_fraction=fraction,
                             contributing_strokes=[dict(start_frame=item.start_frame, end_frame=item.end_frame,
                                                        stroke_type=item.stroke_type, overlap_seconds=seconds)
                                                   for item, seconds in contributions],
                             stroke_family=families[0] if len(contributions) == 1 else '',
                             joint_valid_fraction=quality,
                             fully_valid_frame_fraction=float(mask.all(axis=1).mean())))
    indices = np.asarray(selected, dtype=np.int64).reshape(-1, size)
    tensors = dict(landmarks=poses['landmarks'][indices], valid=poses['valid'][indices],
                   timestamps=all_pts[indices], source_left=poses['source_left'][indices],
                   source_right=poses['source_right'][indices],
                   labels=np.asarray([row['label'] for row in metadata], dtype=np.uint8),
                   window_ids=np.asarray([row['window_id'] for row in metadata], dtype='U64'))
    return tensors, metadata, counts


def family_coverage(metadata):
    coverage = Counter(family for row in metadata if row['label']
                       for family in {item['stroke_type'] for item in row['contributing_strokes']})
    return {family: coverage[family] for family in FAMILIES}


def load_window_bundle(folder):
    """Read the D3 tensor and metadata contract after run-manifest validation."""
    folder = Path(folder)
    with np.load(folder / 'windows.npz', allow_pickle=False) as archive:
        names = ('landmarks', 'valid', 'timestamps', 'source_left', 'source_right', 'labels', 'window_ids')
        if set(archive.files) != set(names):
            raise ValueError('Unexpected window tensor fields')
        tensors = {name: archive[name] for name in names}
    with (folder / 'windows.csv').open(encoding='utf-8', newline='') as file:
        reader = csv.DictReader(file)
        if tuple(reader.fieldnames or ()) != WINDOW_FIELDS:
            raise ValueError('Unexpected window metadata columns')
        rows = list(reader)

    poses = tensors['landmarks']
    if poses.ndim != 4 or poses.shape[1] < 1 or poses.shape[2:] != (23, 3) or poses.dtype != np.float32:
        raise ValueError('Expected float32 landmarks of shape (N, W, 23, 3)')
    n, width = poses.shape[:2]
    valid = tensors['valid']
    if (valid.dtype != np.bool_ or valid.shape != poses.shape[:-1]
            or not np.array_equal(valid, np.isfinite(poses).all(axis=-1))):
        raise ValueError('Landmark validity mask disagrees with coordinates')
    pts, left, right = (tensors[field] for field in ('timestamps', 'source_left', 'source_right'))
    if (any(arr.shape != (n, width) for arr in (pts, left, right))
            or not np.issubdtype(pts.dtype, np.floating) or not np.isfinite(pts).all()
            or (np.diff(pts, axis=1) <= 0).any()
            or any(arr.dtype.kind not in 'iu' for arr in (left, right))
            or (left < 0).any() or (left > right).any()):
        raise ValueError('Invalid window timestamps or source frame brackets')
    labels, ids = tensors['labels'], tensors['window_ids']
    if (labels.shape != (n,) or labels.dtype.kind not in 'iu' or not np.isin(labels, [0, 1]).all()
            or ids.shape != (n,) or ids.dtype.kind != 'U' or len(set(ids)) != n
            or len(rows) != n):
        raise ValueError('Invalid window labels, IDs, or metadata row count')
    for i, row in enumerate(rows):
        if row['window_id'] != ids[i] or row['label'] != str(labels[i]):
            raise ValueError(f'Window metadata does not match tensor row {i}')
    return tensors, rows

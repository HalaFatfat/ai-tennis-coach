"""Annotation-free sliding-window scoring and shared temporal segmentation."""

import math
from dataclasses import asdict, dataclass

import numpy as np

from data_pipeline.clean import JOINT_IDS
from detector.make_windows import WindowConfig


@dataclass(frozen=True)
class PostprocessConfig:
    threshold: float
    smoothing_seconds: float = 0.15
    min_duration: float = 0.2
    merge_gap: float = 0.15
    release_threshold: float | None = None

    def __post_init__(self):
        if not math.isfinite(self.threshold) or self.threshold < 0:
            raise ValueError('Threshold must be finite and nonnegative')
        if not all(math.isfinite(x) and x >= 0 for x in (self.smoothing_seconds, self.min_duration, self.merge_gap)):
            raise ValueError('Postprocessing durations must be finite and nonnegative')
        if self.release_threshold is not None and not 0 <= self.release_threshold <= self.threshold:
            raise ValueError('Release threshold must be between zero and the detection threshold')


def source_bounds(source, start, end):
    """Half-open original frame bounds covering the timestamp interval."""
    return (max(0, int(np.searchsorted(source, start + 1e-9, side='right') - 1)),
            int(np.searchsorted(source, end - 1e-9, side='left')))


def aggregate_scores(count, windows, scores):
    """Uniformly assign each finite window score to its covered processing cells."""
    sums, support = np.zeros(count + 1), np.zeros(count + 1, dtype=np.int64)
    for (a, b), score in zip(windows, scores, strict=True):
        if not 0 <= a < b <= count:
            raise ValueError('Window bounds are outside the processing grid')
        if np.isfinite(score):
            sums[a] += score
            sums[b] -= score
            support[a] += 1
            support[b] -= 1
    weights = np.cumsum(support[:-1])
    return np.divide(np.cumsum(sums[:-1]), weights, out=np.full(count, np.nan), where=weights > 0)


def supported_runs(scores, spans):
    start = None
    for i in range(len(scores) + 1):
        valid = i < len(scores) and spans[i] >= 0 and np.isfinite(scores[i])
        if start is not None and (not valid or spans[i] != spans[start]):
            yield start, i
            start = None
        if valid and start is None:
            start = i


def temporal_events(poses, scores, config):
    """Smooth, apply hysteresis, merge and filter within each supported span."""
    pts, spans = poses['timestamps'], poses['span_id']
    if scores.shape != pts.shape or spans.shape != pts.shape:
        raise ValueError('Scores and span IDs must align with processing timestamps')
    if 'valid' in poses:
        scores = np.where(poses['valid'].any(axis=1), scores, np.nan)
    fps = float(poses['fps'])
    release = config.threshold if config.release_threshold is None else config.release_threshold
    smoothed = np.full(len(scores), np.nan)
    output = []
    for first, stop in supported_runs(scores, spans):
        times, values = pts[first:stop], scores[first:stop]
        half = config.smoothing_seconds / 2
        lo = np.searchsorted(times, times - half, side='left')
        hi = np.searchsorted(times, times + half, side='right')
        cumulative = np.r_[0.0, np.cumsum(values)]
        smoothed[first:stop] = (cumulative[hi] - cumulative[lo]) / (hi - lo)

        runs = []
        onset = None
        for i in range(first, stop):
            if onset is None and smoothed[i] >= config.threshold:
                onset = i
            elif onset is not None and smoothed[i] < release:
                runs.append((onset, i))
                onset = None
        if onset is not None:
            runs.append((onset, stop))

        merged = []
        for a, b in runs:
            if merged and pts[a] - (pts[merged[-1][1] - 1] + 1 / fps) <= config.merge_gap + 1e-9:
                merged[-1] = merged[-1][0], b
            else:
                merged.append((a, b))
        for a, b in merged:
            end = min(pts[b - 1] + 1 / fps, poses['span_end'][a], float(poses['source_end']))
            if end - pts[a] >= config.min_duration - 1e-9:
                output.append((float(pts[a]), float(end), float(smoothed[a:b].max())))
    return output, smoothed


def infer_continuous(detector, poses, postprocess, window=WindowConfig(), *, recording_id=None,
                     window_threshold=None):
    """Return source-timed window scores and half-open events without annotations."""
    fps = float(poses['fps'])
    pts, spans, valid = poses['timestamps'], poses['span_id'], poses['valid']
    source = poses['source_pts']
    window_threshold = postprocess.threshold if window_threshold is None else window_threshold
    if not math.isfinite(window_threshold) or window_threshold < 0:
        raise ValueError('Window threshold must be finite and nonnegative')
    if not np.array_equal(poses['joint_ids'], JOINT_IDS):
        raise ValueError('Continuous poses use an incompatible landmark ordering')
    if (not math.isfinite(fps) or fps <= 0 or pts.ndim != 1 or not len(pts)
            or not np.isfinite(pts).all() or not np.allclose(np.diff(pts), 1 / fps, rtol=0, atol=1e-8)
            or source.ndim != 1 or not len(source) or not np.isfinite(source).all()
            or (np.diff(source) <= 0).any() or abs(pts[0] - source[0]) > 1e-8
            or not math.isfinite(float(poses['source_end']))
            or float(poses['source_end']) <= max(pts[-1], source[-1])):
        raise ValueError('Invalid processing grid or source presentation timeline')
    if (spans.shape != pts.shape or poses['span_end'].shape != pts.shape
            or not np.isfinite(poses['span_end'][spans >= 0]).all()
            or (poses['span_end'][spans >= 0] <= pts[spans >= 0]).any()
            or valid.shape != (len(pts), 23) or valid.dtype != np.bool_
            or poses['landmarks'].shape != (len(pts), 23, 3)):
        raise ValueError('Continuous landmark, validity, or span arrays do not match the processing grid')
    grid = window.grid(fps)
    size, step = grid['window_samples'], grid['stride_samples']
    if size < 2:
        raise ValueError('Detector windows require at least two processing samples')
    windows = []
    for a in range(0, len(pts) - size + 1, step):
        b = a + size
        end = pts[0] + b / fps
        if spans[a] < 0 or (spans[a:b] != spans[a]).any() or end > poses['span_end'][a] + 1e-9:
            continue
        mask = valid[a:b]
        if mask.any(axis=1).all() and mask.mean() >= window.min_joint_validity:
            windows.append((a, b))
    indices = np.asarray([np.arange(a, b) for a, b in windows], dtype=np.int64).reshape(-1, size)
    scores = detector.score(poses['landmarks'][indices], valid[indices], pts[indices])
    timeline = aggregate_scores(len(pts), windows, scores)
    timeline[~valid.any(axis=1)] = np.nan
    events, _ = temporal_events(poses, timeline, postprocess)

    def result(start, end, score):
        lo, hi = source_bounds(poses['source_pts'], start, end)
        return dict(recording_id=recording_id, start_time_s=float(start), end_time_s=float(end),
                    source_start_frame=lo, source_end_frame=hi, score=float(score) if np.isfinite(score) else None,
                    detector=detector.detector_type, score_type=detector.score_type)

    return dict(configuration=dict(window=asdict(window), **grid, window_threshold=window_threshold,
                                   postprocess=asdict(postprocess),
                                   detector=asdict(detector.config)),
                windows=[dict(result(pts[a], pts[0] + b / fps, score), resampled_start=a, resampled_end=b,
                              stroke=bool(score >= window_threshold) if np.isfinite(score) else None)
                         for (a, b), score in zip(windows, scores, strict=True)],
                events=[result(start, end, score) for start, end, score in events])

"""Source-aligned pose extraction and preprocessing for continuous videos."""

from dataclasses import dataclass

import cv2
import numpy as np

from data_pipeline.clean import JOINT_IDS, MAX_GAP, VISIBILITY_THRESHOLD, clean_landmarks


@dataclass(frozen=True)
class PreprocessConfig:
    fps: float = 18.0
    max_source_gap: float = 0.25
    cut_threshold: float = 0.22

    def __post_init__(self):
        if not all(np.isfinite(v) and v > 0 for v in (self.fps, self.max_source_gap)):
            raise ValueError('Processing FPS and maximum source gap must be finite and positive')
        if not np.isfinite(self.cut_threshold) or not 0 < self.cut_threshold <= 1:
            raise ValueError('Cut threshold must lie in (0, 1]')


def media_timestamps(timestamps):
    """Use relative milliseconds and advance ties without altering source PTS."""
    result = np.rint((timestamps - timestamps[0]) * 1000).astype(np.int64)
    for i in range(1, len(result)):
        result[i] = max(result[i], result[i - 1] + 1)
    return result


def extract_continuous(video, timeline, model_path, *, cut_threshold=0.22,
                       reset_frames=(), max_source_gap=0.25):
    import mediapipe as mp

    timestamps = np.asarray(timeline.timestamps, dtype=np.float64)
    count = len(timestamps)
    ms = media_timestamps(timestamps)
    landmarks = np.full((count, 33, 3), np.nan, dtype=np.float32)
    visibility = np.zeros((count, 33), dtype=np.float32)
    detected = np.zeros(count, dtype=bool)
    cuts = []
    resets = set(reset_frames)
    cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG)
    previous = detector = None
    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path), delegate=mp.tasks.BaseOptions.Delegate.CPU),
        running_mode=mp.tasks.vision.RunningMode.VIDEO, num_poses=1,
    )
    try:
        if not cap.isOpened():
            raise ValueError(f'Cannot open {video}')
        for frame in range(count):
            ok, pixels = cap.read()
            if not ok:
                raise ValueError(f'Decoder stopped at source frame {frame} of {count}')
            actual = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            expected = timestamps[frame] - timeline.stream_start
            if not abs(actual - expected) <= 1e-6:
                raise ValueError(f'Decoder PTS mismatch at frame {frame}: {actual} vs {expected}')
            if frame == 0:
                height, width = pixels.shape[:2]
            elif pixels.shape[:2] != (height, width):
                raise ValueError('Video dimensions changed mid-recording')
            preview = cv2.resize(pixels, (48, 36), interpolation=cv2.INTER_AREA).astype(np.float32)
            if previous is not None and (frame in resets or timestamps[frame] - timestamps[frame - 1] > max_source_gap
                                         or np.mean(np.abs(preview - previous)) / 255 >= cut_threshold):
                cuts.append(frame)
                detector.close()
                detector = None
            previous = preview
            if detector is None:
                detector = mp.tasks.vision.PoseLandmarker.create_from_options(options)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB))
            pose = detector.detect_for_video(image, int(ms[frame])).pose_landmarks
            if pose:
                landmarks[frame] = [(p.x, p.y, p.z) for p in pose[0]]
                visibility[frame] = [p.visibility for p in pose[0]]
                detected[frame] = True
        if cap.grab():
            raise ValueError('Decoder produced more frames than the FFprobe timeline')
    finally:
        if detector is not None:
            detector.close()
        cap.release()
    return dict(source_frames=np.arange(count), source_pts=timestamps, source_end=np.array(timeline.end_time),
                mediapipe_ms=ms, raw_landmarks=landmarks, visibility=visibility, detected=detected,
                cut_frames=np.asarray(cuts, dtype=np.int64), image_size=np.array([width, height]))


def source_spans(raw, config, excluded, cut_frames):
    pts = raw['source_pts']
    count = len(pts)
    blocked = np.zeros(count, dtype=bool)
    boundaries = {0, count, *raw['cut_frames'].tolist(), *cut_frames}
    boundaries.update((np.flatnonzero(np.diff(pts) > config.max_source_gap) + 1).tolist())
    source_boundaries = np.r_[pts, float(raw['source_end'])]
    missing = np.flatnonzero(~raw['detected'])
    for gap in np.split(missing, np.flatnonzero(np.diff(missing) != 1) + 1):
        if len(gap) and source_boundaries[gap[-1] + 1] - pts[gap[0]] > MAX_GAP / config.fps + 1e-9:
            blocked[gap] = True
            boundaries.update((int(gap[0]), int(gap[-1]) + 1))
    for interval in excluded:
        if not 0 <= interval.start_frame < interval.end_frame <= count:
            raise ValueError('Excluded frame bounds are outside the source timeline')
        blocked[interval.start_frame:interval.end_frame] = True
        boundaries.update((interval.start_frame, interval.end_frame))
    if any(type(frame) not in (int, np.int64) or not 0 <= frame <= count for frame in boundaries):
        raise ValueError('Discontinuity frame is outside the source timeline')
    bounds = sorted(boundaries)
    return [(a, b) for a, b in zip(bounds, bounds[1:]) if not blocked[a:b].any()]


def preprocess_continuous(raw, config=PreprocessConfig(), *, excluded=(), cut_frames=()):
    """Resample on the original PTS clock, then run the A3 cleaner within safe spans."""
    source = raw['source_pts']
    end = float(raw['source_end'])
    grid = source[0] + np.arange(int(np.ceil((end - source[0]) * config.fps))) / config.fps
    grid = grid[grid < end - 1e-10]
    if not len(grid):
        raise ValueError('Source interval is too short for the processing grid')
    right = np.minimum(np.searchsorted(source, grid, side='left'), len(source) - 1)
    exact = np.isclose(source[right], grid, rtol=0, atol=1e-9)
    left = np.where(exact, right, np.maximum(0, np.searchsorted(source, grid, side='right') - 1))
    poses = np.full((len(grid), len(JOINT_IDS), 3), np.nan, dtype=np.float32)
    spans = np.full(len(grid), -1, dtype=np.int64)
    limits = np.full(len(grid), np.nan)
    width, height = raw['image_size']
    factor = (width / height) / (640 / 480)  # Same x/z correction as A8, before A3 centering.
    for span_id, (start, stop) in enumerate(source_spans(raw, config, excluded, cut_frames)):
        stop_time = min(end, source[stop - 1] + config.max_source_gap)
        if stop < len(source):
            stop_time = min(stop_time, source[stop])
        at = np.flatnonzero((grid >= source[start] - 1e-9) & (grid < stop_time - 1e-9))
        if not len(at):
            continue
        lo, hi = left[at], right[at]
        within = (lo >= start) & (hi < stop) & (grid[at] <= source[stop - 1] + 1e-9)
        sel = np.flatnonzero(within)
        l, h = lo[sel], hi[sel]
        alpha = np.divide(grid[at[sel]] - source[l], source[h] - source[l],
                          out=np.zeros(len(sel)), where=h != l)
        a, b = raw['raw_landmarks'][l], raw['raw_landmarks'][h]
        values = np.full((len(at), 33, 3), np.nan, dtype=np.float32)
        scores = np.zeros((len(at), 33), dtype=np.float32)
        values[sel] = a + alpha[:, None, None] * (b - a)
        scores[sel] = np.minimum(raw['visibility'][l], raw['visibility'][h])
        values[..., [0, 2]] *= factor
        cleaned, _, _ = clean_landmarks(values, scores)
        if cleaned is not None:
            poses[at] = cleaned
        spans[at], limits[at] = span_id, stop_time
    valid = np.isfinite(poses).all(axis=-1)
    return dict(landmarks=poses, valid=valid, timestamps=grid, source_left=left, source_right=right,
                span_id=spans, span_end=limits, source_pts=source, source_end=raw['source_end'],
                joint_ids=np.asarray(JOINT_IDS), fps=np.array(config.fps),
                visibility_threshold=np.array(VISIBILITY_THRESHOLD))

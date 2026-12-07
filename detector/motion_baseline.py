"""Interpretable torso-relative arm motion, in normalized units per second."""

from dataclasses import dataclass

import numpy as np

from data_pipeline.clean import JOINT_IDS


@dataclass(frozen=True)
class MotionConfig:
    quantile: float = 0.9
    wrist_weight: float = 0.75
    min_transitions: int = 2

    def __post_init__(self):
        if not 0 <= self.quantile <= 1 or not 0 <= self.wrist_weight <= 1:
            raise ValueError('Quantile and wrist weight must lie in [0, 1]')
        if type(self.min_transitions) is not int or self.min_transitions < 1:
            raise ValueError('Minimum transitions must be a positive integer')


def check_windows(landmarks, valid, timestamps):
    if (landmarks.ndim != 4 or landmarks.shape[2:] != (23, 3) or landmarks.shape[1] < 2
            or not np.issubdtype(landmarks.dtype, np.floating)):
        raise ValueError('Expected floating point landmarks shaped (batch, time >= 2, 23, 3)')
    if (valid.shape != landmarks.shape[:-1] or valid.dtype != np.bool_
            or np.any(valid & ~np.isfinite(landmarks).all(axis=-1))):
        raise ValueError('Invalid landmark validity mask')
    if (timestamps.shape != landmarks.shape[:2] or not np.isfinite(timestamps).all()
            or np.any(np.diff(timestamps, axis=1) <= 0)):
        raise ValueError('Expected finite strictly increasing timestamps for each window')


ARM_INDICES = tuple(tuple(JOINT_IDS.index(joint) for joint in ids) for ids in ((11, 13, 15), (12, 14, 16)))


def motion_scores(landmarks, valid, timestamps, config=MotionConfig(), *, span_ids=None):
    """Score the faster arm using a quantile of shoulder-relative XY speed.

    NaN means neither arm had enough valid adjacent pairs. The score is not
    a probability. Span IDs, when supplied, prevent differences across cuts.
    """
    check_windows(landmarks, valid, timestamps)
    if span_ids is not None and span_ids.shape != timestamps.shape:
        raise ValueError('Span IDs must match window timestamps')
    dt = np.diff(timestamps, axis=1)
    within = np.ones(dt.shape, dtype=bool) if span_ids is None else (
        (span_ids[:, :-1] >= 0) & (span_ids[:, :-1] == span_ids[:, 1:]))
    scores = np.full(len(landmarks), np.nan)
    for shoulder, elbow, wrist in ARM_INDICES:
        joint_ids = (shoulder, elbow, wrist)
        observed = valid[:, :, joint_ids].all(axis=-1)
        pairs = within & observed[:, 1:] & observed[:, :-1]
        # Zeroing here is only to keep invalid arithmetic out of the reduction.
        arm = np.where(observed[:, :, None, None], landmarks[:, :, joint_ids, :2], 0)
        speed = np.linalg.norm(np.diff(arm[:, :, 1:] - arm[:, :, :1], axis=1), axis=-1) / dt[..., None]
        speed = (1 - config.wrist_weight) * speed[:, :, 0] + config.wrist_weight * speed[:, :, 1]
        for i in np.flatnonzero(pairs.sum(axis=1) >= config.min_transitions):
            score = np.quantile(speed[i, pairs[i]], config.quantile)
            scores[i] = np.fmax(scores[i], score)
    return scores


class MotionDetector:
    score_type = 'motion_units_per_second'
    detector_type = 'motion'

    def __init__(self, config=MotionConfig()):
        self.config = config

    def score(self, landmarks, valid, timestamps):
        return motion_scores(landmarks, valid, timestamps, self.config)

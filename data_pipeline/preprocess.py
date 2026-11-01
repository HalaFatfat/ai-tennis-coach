
# A4 - Sequence Preprocessing

import numpy as np

NUM_FRAMES = 64
NUM_JOINTS = 23


def preprocess_full(landmarks):
    """Preserve a full-length cleaned landmark sequence."""

    points = np.asarray(landmarks, dtype=np.float32)

    if points.ndim != 3 or points.shape[1:] != (NUM_JOINTS, 3):
        raise ValueError("Expected shape (T, 23, 3)")

    if len(points) < 2 or not np.isfinite(points).all():
        raise ValueError("Invalid or incomplete landmark sequence")

    return points.copy()


def prepare_stroke(landmarks, num_frames=NUM_FRAMES):
    """Resample a cleaned stroke to a fixed number of frames."""

    points = preprocess_full(landmarks)

    if num_frames < 2:
        raise ValueError("num_frames must be at least 2")

    original_time = np.linspace(0, 1, len(points))
    target_time = np.linspace(0, 1, num_frames)

    flattened = points.reshape(len(points), -1)

    resampled = np.empty(
        (num_frames, flattened.shape[1]),
        dtype=np.float32
    )

    for feature in range(flattened.shape[1]):
        resampled[:, feature] = np.interp(
            target_time,
            original_time,
            flattened[:, feature]
        )

    return resampled.reshape(num_frames, NUM_JOINTS, 3)

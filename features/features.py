
# A6 - Tennis Movement Feature Extraction

from pathlib import Path

import numpy as np
import pandas as pd

from config import CLEANED

JOINT_IDS = [0] + list(range(11, 33))
JOINT_INDEX = {joint: i for i, joint in enumerate(JOINT_IDS)}


def joint_angle(points, a, b, c):
    """Calculate the 2D angle at joint b in degrees."""

    a = points[:, JOINT_INDEX[a], :2]
    b = points[:, JOINT_INDEX[b], :2]
    c = points[:, JOINT_INDEX[c], :2]

    v1 = a - b
    v2 = c - b

    dot = np.sum(v1 * v2, axis=1)
    lengths = np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1)

    cosine = np.clip(dot / np.maximum(lengths, 1e-8), -1, 1)

    return np.degrees(np.arccos(cosine))


def movement_stats(values, name, fps):
    """Summarize an angle and its angular velocity."""

    velocity = np.diff(values) * fps

    return {
        f"{name}_mean": float(np.mean(values)),
        f"{name}_std": float(np.std(values)),
        f"{name}_min": float(np.min(values)),
        f"{name}_max": float(np.max(values)),
        f"{name}_rom": float(np.ptp(values)),
        f"{name}_angular_velocity_mean": float(
            np.mean(np.abs(velocity))
        ),
        f"{name}_angular_velocity_max": float(
            np.max(np.abs(velocity))
        ),
    }


def wrist_features(points, joint, name, fps):
    """Calculate wrist speed and its peak timing."""

    wrist = points[:, JOINT_INDEX[joint], :2]
    displacement = np.diff(wrist, axis=0)

    speed = np.linalg.norm(displacement, axis=1) * fps
    peak_index = int(np.argmax(speed))

    return {
        f"{name}_speed_mean": float(np.mean(speed)),
        f"{name}_speed_max": float(np.max(speed)),
        f"{name}_peak_time": float((peak_index + 1) / fps),
        f"{name}_peak_relative_time": float(
            (peak_index + 1) / (len(points) - 1)
        ),
    }


def extract_features(landmarks, fps):
    """Extract movement features from a cleaned tennis stroke."""

    points = np.asarray(landmarks, dtype=np.float32)
    fps = float(fps)

    if points.ndim != 3 or points.shape[1:] != (23, 3):
        raise ValueError("Expected landmarks shape (T, 23, 3)")

    if len(points) < 2 or fps <= 0 or not np.isfinite(fps):
        raise ValueError("Invalid frame count or FPS")

    if not np.isfinite(points).all():
        raise ValueError("Landmarks contain invalid values")

    features = {
        "duration": float((len(points) - 1) / fps),
        "frame_count": len(points),
    }

    angles = {
        "left_elbow": (11, 13, 15),
        "right_elbow": (12, 14, 16),
        "left_shoulder": (13, 11, 23),
        "right_shoulder": (14, 12, 24),
        "left_knee": (23, 25, 27),
        "right_knee": (24, 26, 28),
    }

    for name, (a, b, c) in angles.items():
        values = joint_angle(points, a, b, c)
        features.update(movement_stats(values, name, fps))

    left_shoulder = points[:, JOINT_INDEX[11], :2]
    right_shoulder = points[:, JOINT_INDEX[12], :2]
    left_hip = points[:, JOINT_INDEX[23], :2]
    right_hip = points[:, JOINT_INDEX[24], :2]

    shoulder_axis = right_shoulder - left_shoulder
    hip_axis = right_hip - left_hip

    cross = (
        shoulder_axis[:, 0] * hip_axis[:, 1]
        - shoulder_axis[:, 1] * hip_axis[:, 0]
    )
    dot = np.sum(shoulder_axis * hip_axis, axis=1)

    trunk_angle = np.degrees(np.arctan2(cross, dot))
    trunk_angle = np.degrees(
        np.unwrap(np.radians(trunk_angle))
    )

    features.update(
        movement_stats(trunk_angle, "trunk_orientation", fps)
    )

    features.update(wrist_features(points, 15, "left_wrist", fps))
    features.update(wrist_features(points, 16, "right_wrist", fps))

    return features


def main():
    metadata = pd.read_csv("data/metadata.csv")

    metadata["npz_path"] = metadata["relative_path"].apply(
        lambda p: Path(str(p).replace("\\", "/"))
        .with_suffix(".npz").as_posix()
    )

    if metadata["npz_path"].duplicated().any():
        raise ValueError("Duplicate paths in metadata")

    lookup = metadata.set_index("npz_path")

    records = []
    files = sorted(Path(CLEANED).rglob("*.npz"))

    for path in files:
        relative = path.relative_to(CLEANED).as_posix()

        if relative not in lookup.index:
            raise ValueError(f"Missing metadata: {relative}")

        info = lookup.loc[relative]

        with np.load(path) as data:
            points = data["landmarks"]
            fps = float(data["fps"])

            if not np.array_equal(data["joint_ids"], JOINT_IDS):
                raise ValueError(f"Wrong joint order: {relative}")

        features = extract_features(points, fps)

        records.append({
            "video": relative,
            "participant_id": info["participant_id"],
            "stroke_type": info["stroke_type"],
            "skill_level": info["skill_level"],
            **features,
        })

    result = pd.DataFrame(records)

    if not records or result.isna().any().any():
        raise ValueError("Missing features or empty dataset")

    output = Path("data/features.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)

    print("FEATURE EXTRACTION")
    print("Videos:", len(result))
    print("Features:", len(result.columns) - 4)
    print("Missing values:", int(result.isna().sum().sum()))
    print("Saved:", output)


if __name__ == "__main__":
    main()

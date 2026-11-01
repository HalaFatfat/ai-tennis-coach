
# A3 - Landmark Cleaning

from pathlib import Path
import numpy as np
import pandas as pd

from config import LANDMARKS, CLEANED

JOINT_IDS = [0] + list(range(11, 33))

MAX_GAP = 3
VISIBILITY_THRESHOLD = 0.1


def clean_landmarks(landmarks, visibility):
    """Clean and normalize MediaPipe pose landmarks."""

    points = np.asarray(landmarks, dtype=np.float32).copy()
    scores = np.asarray(visibility, dtype=np.float32)

    if points.ndim != 3 or points.shape[1:] != (33, 3):
        raise ValueError("Invalid landmark shape")

    if scores.shape != points.shape[:2] or len(points) == 0:
        raise ValueError("Invalid visibility or empty video")

    # 1. Mark missing or unreliable joints
    valid = (
        np.isfinite(points).all(axis=2)
        & np.isfinite(scores)
        & (scores >= VISIBILITY_THRESHOLD)
    )
    points[~valid] = np.nan

    # 2. Interpolate short internal gaps
    for joint in JOINT_IDS:
        indices = np.where(
            np.isfinite(points[:, joint]).all(axis=1)
        )[0]

        for start, end in zip(indices[:-1], indices[1:]):
            gap = end - start - 1

            if 0 < gap <= MAX_GAP:
                for frame in range(start + 1, end):
                    alpha = (frame - start) / (end - start)

                    points[frame, joint] = (
                        (1 - alpha) * points[start, joint]
                        + alpha * points[end, joint]
                    )

    # 3. Smooth coordinates using a 3-frame window
    original = points.copy()

    for frame in range(len(points)):
        window = original[max(0, frame - 1):frame + 2]
        window_valid = np.isfinite(window).all(axis=2)

        counts = window_valid.sum(axis=0)
        totals = np.where(
            window_valid[:, :, None], window, 0
        ).sum(axis=0)

        averages = totals / np.maximum(counts[:, None], 1)

        current_valid = np.isfinite(
            original[frame]
        ).all(axis=1)

        points[frame, current_valid] = averages[current_valid]

    # 4. Calculate hip and shoulder centers
    hips = (points[:, 23] + points[:, 24]) / 2
    shoulders = (points[:, 11] + points[:, 12]) / 2

    # 5. Calculate torso size
    torso = np.linalg.norm(
        shoulders[:, :2] - hips[:, :2],
        axis=1
    )

    valid_torso = (
        np.isfinite(torso)
        & (torso > 1e-6)
    )

    torso_coverage = float(valid_torso.mean())

    if not valid_torso.any():
        return None, 0.0, 1.0

    scale = np.median(torso[valid_torso])

    # 6. Center on hips and normalize
    points = (points - hips[:, None, :]) / scale

    # 7. Keep nose and body landmarks
    cleaned = points[:, JOINT_IDS, :]

    missing_fraction = float(
        (~np.isfinite(cleaned).all(axis=2)).mean()
    )

    return (
        cleaned.astype(np.float32),
        torso_coverage,
        missing_fraction
    )


def main():
    input_root = Path(LANDMARKS)
    output_root = Path(CLEANED)

    files = sorted(input_root.rglob("*.npz"))

    if not files:
        raise FileNotFoundError("No landmark files found")

    report = []

    for index, path in enumerate(files, 1):
        relative = path.relative_to(input_root)
        output = output_root / relative

        try:
            with np.load(path) as data:
                cleaned, coverage, missing = clean_landmarks(
                    data["landmarks"],
                    data["visibility"]
                )

                timestamps = data["timestamps"].copy()
                fps = data["fps"].copy()

            usable = (
                cleaned is not None
                and coverage >= 0.90
                and missing == 0.0
                and np.isfinite(cleaned).all()
            )

            if usable:
                output.parent.mkdir(
                    parents=True, exist_ok=True
                )

                np.savez_compressed(
                    output,
                    landmarks=cleaned,
                    timestamps=timestamps,
                    fps=fps,
                    joint_ids=np.array(JOINT_IDS)
                )

            elif output.exists():
                output.unlink()

            report.append({
                "video": relative.as_posix(),
                "torso_coverage": coverage,
                "missing_fraction": missing,
                "usable": bool(usable),
                "error": ""
            })

        except Exception as error:
            if output.exists():
                output.unlink()

            report.append({
                "video": relative.as_posix(),
                "torso_coverage": 0.0,
                "missing_fraction": 1.0,
                "usable": False,
                "error": str(error)
            })

            print(f"FAILED: {relative}: {error}")

        if index % 100 == 0 or index == len(files):
            print(f"Progress: {index}/{len(files)}")

    Path("results").mkdir(exist_ok=True)

    result = pd.DataFrame(report)
    result.to_csv(
        "results/cleaning_report.csv",
        index=False
    )

    print("\nA3 CLEANING RESULTS")
    print("Total:", len(result))
    print("Usable:", int(result["usable"].sum()))
    print("Unusable:", int((~result["usable"]).sum()))


if __name__ == "__main__":
    main()

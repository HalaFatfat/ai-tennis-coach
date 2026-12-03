
# A8 - Process External Tennis Videos - Person A

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from config import DATA_ROOT
from data_pipeline.extract_landmarks import extract_video
from data_pipeline.clean import clean_landmarks, JOINT_IDS
from data_pipeline.preprocess import preprocess_full


ROOT = Path(DATA_ROOT) / "own_videos"

VIDEO_DIR = ROOT / "cropped"
RESAMPLED_DIR = ROOT / "resampled"
LANDMARK_DIR = ROOT / "landmarks"
CLEANED_DIR = ROOT / "cleaned"

TARGET_FPS = 18.0
THETIS_RATIO = 640 / 480


def convert_fps(video_path, output_path):
    """Resample a video to 18 FPS without changing playback speed."""

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise ValueError(f"Cannot open: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if fps <= 0 or width <= 0 or height <= 0 or frame_count <= 0:
        cap.release()
        raise ValueError("Invalid video metadata")

    # Keep videos already within the THETIS range (8-19 FPS);
    # resample everything faster to 18 FPS.
    if fps <= 19:
        cap.release()
        return video_path

    output_path.parent.mkdir(parents=True, exist_ok=True)

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        TARGET_FPS,
        (width, height),
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Cannot create resampled video")

    # Choose frames at regular time intervals.
    output_count = max(1, round(frame_count * TARGET_FPS / fps))

    target_indices = np.rint(
        np.arange(output_count) * fps / TARGET_FPS
    ).astype(int)

    target_indices = np.clip(
        target_indices, 0, frame_count - 1
    )

    next_output = 0

    try:
        for index in range(frame_count):
            success, frame = cap.read()

            if not success:
                break

            while (
                next_output < output_count
                and index == target_indices[next_output]
            ):
                writer.write(frame)
                next_output += 1

    finally:
        cap.release()
        writer.release()

    if next_output != output_count:
        raise RuntimeError(
            f"Resampling incomplete: {next_output}/{output_count} frames"
        )

    print(
        f"RESAMPLED: {video_path.name} "
        f"({fps:.2f} -> {TARGET_FPS:.0f} FPS, "
        f"{frame_count} -> {output_count} frames)"
    )

    return output_path


def process_video(video_path):
    """Extract, clean and save one external tennis video."""

    name = video_path.stem

    resampled_path = RESAMPLED_DIR / video_path.name
    raw_path = LANDMARK_DIR / f"{name}.npz"
    cleaned_path = CLEANED_DIR / f"{name}.npz"

    # Remove outdated accepted output before processing.
    if cleaned_path.exists():
        cleaned_path.unlink()

    # 1. Temporal resampling
    input_path = convert_fps(video_path, resampled_path)

    # 2. MediaPipe landmark extraction (A2)
    extract_video(input_path, raw_path)

    with np.load(raw_path) as data:
        landmarks = data["landmarks"].copy()
        visibility = data["visibility"].copy()
        timestamps = data["timestamps"].copy()
        fps = float(data["fps"])

    # 3. Read actual processed video dimensions
    cap = cv2.VideoCapture(str(input_path))

    if not cap.isOpened():
        raise ValueError(f"Cannot open: {input_path}")

    width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    cap.release()

    if width <= 0 or height <= 0:
        raise ValueError("Invalid video dimensions")

    # 4. Match THETIS coordinate proportions
    factor = (width / height) / THETIS_RATIO

    landmarks[:, :, 0] *= factor
    landmarks[:, :, 2] *= factor

    # 5. Shared cleaning (A3)
    cleaned, coverage, missing = clean_landmarks(
        landmarks, visibility
    )

    usable = (
        cleaned is not None
        and coverage >= 0.90
        and missing == 0.0
        and np.isfinite(cleaned).all()
    )

    result = {
        "video": video_path.name,
        "frames": len(landmarks),
        "fps": round(fps, 2),
        "torso_coverage": round(coverage, 4),
        "missing_fraction": round(missing, 4),
        "usable": bool(usable),
    }

    if not usable:
        print(
            f"REJECTED: {video_path.name} "
            f"(coverage={coverage:.2%}, missing={missing:.2%})"
        )
        return result

    # 6. Validate full-length sequence (A4)
    cleaned = preprocess_full(cleaned)

    # 7. Save accepted landmarks
    CLEANED_DIR.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        cleaned_path,
        landmarks=cleaned,
        timestamps=timestamps,
        fps=np.float32(fps),
        joint_ids=np.array(JOINT_IDS),
    )

    print(
        f"SAVED: {cleaned_path.name}, "
        f"shape={cleaned.shape}, fps={fps:.2f}"
    )

    return result


def main():
    videos = sorted(VIDEO_DIR.glob("*.mp4"))

    if not videos:
        raise FileNotFoundError(
            f"No MP4 videos found in {VIDEO_DIR}"
        )

    report = []

    for video in videos:
        try:
            result = process_video(video)
            report.append(result)

        except Exception as error:
            print(f"FAILED: {video.name}: {error}")

            report.append({
                "video": video.name,
                "frames": 0,
                "fps": None,
                "torso_coverage": 0.0,
                "missing_fraction": 1.0,
                "usable": False,
                "error": str(error),
            })

    # 8. Save quality report
    report_path = ROOT / "processing_report.csv"

    pd.DataFrame(report).to_csv(
        report_path, index=False
    )

    print("\nA8 PROCESSING RESULTS")
    print("Total videos:", len(report))
    print("Accepted:", sum(r["usable"] for r in report))
    print("Rejected:", sum(not r["usable"] for r in report))
    print("Report:", report_path)


if __name__ == "__main__":
    main()

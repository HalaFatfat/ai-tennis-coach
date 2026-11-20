
# A8 - Process external tennis videos

from pathlib import Path

import cv2
import numpy as np

from config import DATA_ROOT
from data_pipeline.extract_landmarks import extract_video
from data_pipeline.clean import clean_landmarks, JOINT_IDS
from data_pipeline.preprocess import preprocess_full


ROOT = Path(DATA_ROOT) / "own_videos"
VIDEO_DIR = ROOT / "cropped"
LANDMARK_DIR = ROOT / "landmarks"
CLEANED_DIR = ROOT / "cleaned"

THETIS_RATIO = 640 / 480


def process_video(video_path):
    # A2: Extract 33 MediaPipe landmarks
    raw_path = LANDMARK_DIR / f"{video_path.stem}.npz"
    extract_video(video_path, raw_path)

    with np.load(raw_path) as data:
        landmarks = data["landmarks"].copy()
        visibility = data["visibility"].copy()
        timestamps = data["timestamps"].copy()
        fps = float(data["fps"])

    # Get the original video dimensions
    cap = cv2.VideoCapture(str(video_path))
    width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    cap.release()

    if width <= 0 or height <= 0:
        raise ValueError("Invalid video dimensions")

    # Match THETIS aspect-ratio coordinate proportions
    factor = (width / height) / THETIS_RATIO
    landmarks[:, :, 0] *= factor
    landmarks[:, :, 2] *= factor

    # A3: Clean and normalize
    cleaned, coverage, missing = clean_landmarks(
        landmarks, visibility
    )

    usable = (
        cleaned is not None
        and coverage >= 0.90
        and missing == 0.0
        and np.isfinite(cleaned).all()
    )

    if not usable:
        print(f"REJECTED: {video_path.name}")
        print(f"Coverage: {coverage:.2%}, Missing: {missing:.2%}")
        return

    # A4: Verify full-length sequence
    cleaned = preprocess_full(cleaned)

    # Save for classification and feedback
    CLEANED_DIR.mkdir(parents=True, exist_ok=True)
    output = CLEANED_DIR / f"{video_path.stem}.npz"

    np.savez_compressed(
        output,
        landmarks=cleaned,
        timestamps=timestamps,
        fps=np.float32(fps),
        joint_ids=np.array(JOINT_IDS),
    )

    print(f"SAVED: {output.name}")
    print(f"Shape: {cleaned.shape}, FPS: {fps:.2f}")


def main():
    videos = sorted(VIDEO_DIR.glob("*.mp4"))

    if not videos:
        raise FileNotFoundError(
            f"No MP4 videos found in {VIDEO_DIR}"
        )

    for video in videos:
        try:
            process_video(video)
        except Exception as error:
            print(f"FAILED: {video.name}: {error}")


if __name__ == "__main__":
    main()

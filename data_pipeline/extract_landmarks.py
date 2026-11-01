# A2 - MediaPipe Pose Landmark Extraction

import argparse
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from config import THETIS_RAW, LANDMARKS, DATA_ROOT


MODEL_PATH = Path(DATA_ROOT) / "models/pose_landmarker_lite.task"
VIDEO_ROOT = Path(THETIS_RAW) / "VIDEO_RGB"
OUTPUT_ROOT = Path(LANDMARKS)

def extract_video(video_path, output_path):
    """Extract 33 pose landmarks from every video frame."""

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise ValueError(f"Cannot open: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        cap.release()
        raise ValueError(f"Invalid FPS: {video_path}")

    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(MODEL_PATH)
        ),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_poses=1
    )

    landmarks = []
    visibility = []
    timestamps = []

    try:
        with mp.tasks.vision.PoseLandmarker.create_from_options(
            options
        ) as detector:

            frame_index = 0

            while True:
                success, frame = cap.read()

                if not success:
                    break

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=np.ascontiguousarray(rgb)
                )

                timestamp = round(frame_index * 1000 / fps)

                result = detector.detect_for_video(
                    image, timestamp
                )

                points = np.full(
                    (33, 3), np.nan, dtype=np.float32
                )

                scores = np.zeros(33, dtype=np.float32)

                if result.pose_landmarks:
                    pose = result.pose_landmarks[0]

                    points = np.array(
                        [[p.x, p.y, p.z] for p in pose],
                        dtype=np.float32
                    )

                    scores = np.array(
                        [p.visibility for p in pose],
                        dtype=np.float32
                    )

                landmarks.append(points)
                visibility.append(scores)
                timestamps.append(timestamp)

                frame_index += 1

    finally:
        cap.release()

    if not landmarks:
        raise ValueError(f"No readable frames: {video_path}")

    output_path.parent.mkdir(
        parents=True, exist_ok=True
    )

    np.savez_compressed(
        output_path,
        landmarks=np.stack(landmarks),
        visibility=np.stack(visibility),
        timestamps=np.array(timestamps, dtype=np.int64),
        fps=np.float32(fps)
    )

    detected = np.isfinite(
        np.stack(landmarks)[:, 0, 0]
    ).sum()

    print(
        f"{video_path.name}: "
        f"{detected}/{len(landmarks)} frames detected"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--video",
        help="Single video filename for testing"
    )
    args = parser.parse_args()

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"MediaPipe model missing: {MODEL_PATH}"
        )

    videos = sorted(VIDEO_ROOT.rglob("*.avi"))

    if args.video:
        videos = [
            path for path in videos
            if path.name == args.video
        ]

        if not videos:
            raise FileNotFoundError(
                f"Video not found: {args.video}"
            )

    for index, video_path in enumerate(videos, 1):
        output_path = (
            OUTPUT_ROOT
            / video_path.parent.name
            / f"{video_path.stem}.npz"
        )

        if output_path.is_file():
            print(f"Skipping: {video_path.name}")
            continue

        try:
            extract_video(video_path, output_path)
        except Exception as error:
            print(f"FAILED: {video_path.name}: {error}")

        print(f"Progress: {index}/{len(videos)}")


if __name__ == "__main__":
    main()

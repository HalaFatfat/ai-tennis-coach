
# A8 - Automatically crop tennis videos around the player

from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from config import DATA_ROOT


ROOT = Path(DATA_ROOT) / "own_videos"
INPUT_DIR = ROOT / "raw"
OUTPUT_DIR = ROOT / "cropped"

model = YOLO("yolo11n.pt")

# Relative difference above which the reported FPS is treated as wrong
FPS_TOLERANCE = 0.01


def true_average_fps(reported_fps, frames_read, first_ms, last_ms, name):
    """Average FPS from the frame timestamps; falls back to the reported FPS."""

    if (
        frames_read >= 2
        and first_ms is not None
        and last_ms is not None
        and np.isfinite(first_ms)
        and np.isfinite(last_ms)
        and last_ms > first_ms
    ):
        measured = (frames_read - 1) * 1000.0 / (last_ms - first_ms)

        if 1.0 <= measured <= 240.0:
            if (
                reported_fps <= 0
                or abs(measured - reported_fps) / reported_fps > FPS_TOLERANCE
            ):
                print(
                    f"FPS CORRECTED: {name} "
                    f"({reported_fps:.2f} -> {measured:.2f})"
                )
                return measured

            return reported_fps

    print(
        f"FPS FALLBACK: {name} "
        f"(timestamps unusable, using reported {reported_fps:.2f})"
    )
    return reported_fps


def crop_video(video_path):
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise ValueError(f"Cannot open {video_path.name}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    boxes = []
    frame_index = 0
    first_ms = None
    last_ms = None

    # Detect the player in sampled frames
    while True:
        success, frame = cap.read()

        if not success:
            break

        # Timestamp of the frame just read (for the true average FPS)
        timestamp_ms = cap.get(cv2.CAP_PROP_POS_MSEC)

        if first_ms is None:
            first_ms = timestamp_ms

        last_ms = timestamp_ms

        if frame_index % 3 == 0:
            result = model.predict(
                frame,
                classes=[0],  # Person
                conf=0.20,
                verbose=False
            )[0]

            if len(result.boxes) > 0:
                detections = result.boxes.xyxy.cpu().numpy()

                # For single-player clips, choose the largest person
                areas = (
                    (detections[:, 2] - detections[:, 0])
                    * (detections[:, 3] - detections[:, 1])
                )

                boxes.append(detections[np.argmax(areas)])

        frame_index += 1

    if not boxes:
        cap.release()
        print(f"NO PERSON DETECTED: {video_path.name}")
        return

    output_fps = true_average_fps(
        fps, frame_index, first_ms, last_ms, video_path.name
    )

    boxes = np.array(boxes)

    # One crop covering detected movement across the video
    x1 = boxes[:, 0].min()
    y1 = boxes[:, 1].min()
    x2 = boxes[:, 2].max()
    y2 = boxes[:, 3].max()

    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2

    # Include room for arms, racket swing, and feet
    crop_w = (x2 - x1) * 1.8
    crop_h = (y2 - y1) * 1.8

    # Keep a 4:3 crop
    crop_w = max(crop_w, crop_h * 4 / 3)
    crop_h = crop_w * 3 / 4

    crop_w = min(crop_w, width)
    crop_h = min(crop_h, height)

    left = int(np.clip(cx - crop_w / 2, 0, width - crop_w))
    top = int(np.clip(cy - crop_h / 2, 0, height - crop_h))

    right = int(left + crop_w)
    bottom = int(top + crop_h)

    # Even dimensions for video encoding
    right = left + ((right - left) // 2) * 2
    bottom = top + ((bottom - top) // 2) * 2

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / video_path.name

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        output_fps,
        (right - left, bottom - top)
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Cannot create output video")

    while True:
        success, frame = cap.read()

        if not success:
            break

        crop = frame[top:bottom, left:right]
        writer.write(crop)

    writer.release()
    cap.release()

    print(f"SAVED: {output_path.name}")
    print(f"Crop: {right-left} x {bottom-top}")


def main():
    videos = sorted(INPUT_DIR.glob("*.mp4"))

    if not videos:
        raise FileNotFoundError("No input MP4 videos found")

    for video in videos:
        try:
            crop_video(video)
        except Exception as error:
            print(f"FAILED: {video.name}: {error}")


if __name__ == "__main__":
    main()

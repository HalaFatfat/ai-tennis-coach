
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


def crop_video(video_path):
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise ValueError(f"Cannot open {video_path.name}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    boxes = []
    frame_index = 0

    # Detect the player in sampled frames
    while True:
        success, frame = cap.read()

        if not success:
            break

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
        fps,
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

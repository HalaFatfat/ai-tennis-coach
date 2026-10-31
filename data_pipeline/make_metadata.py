
# Person A - Data Preparation

import argparse
import re
from pathlib import Path

import cv2
import pandas as pd


# 1. THETIS tennis stroke classes
STROKES = {
    "backhand": "Backhand",
    "backhand2h": "Backhand with two hands",
    "backhand2hands": "Backhand with two hands",
    "backhand_2hands": "Backhand with two hands",
    "bslice": "Backhand slice",
    "backhand_slice": "Backhand slice",
    "bvolley": "Backhand volley",
    "backhand_volley": "Backhand volley",
    "foreflat": "Forehand flat",
    "forehand_flat": "Forehand flat",
    "foreopen": "Forehand open stance",
    "forehand_openstands": "Forehand open stance",
    "fslice": "Forehand slice",
    "forehand_slice": "Forehand slice",
    "fvolley": "Forehand volley",
    "forehand_volley": "Forehand volley",
    "serflat": "Service flat",
    "flat_service": "Service flat",
    "serkick": "Service kick",
    "kick_service": "Service kick",
    "serslice": "Service slice",
    "slice_service": "Service slice",
    "smash": "Smash",
}

FILENAME_PATTERN = re.compile(
    r"^p(\d+)_(.+)_s(\d+)$",
    flags=re.IGNORECASE,
)


# 2. Extract labels from filename
def parse_filename(video_path):
    video_path = Path(video_path)

    match = FILENAME_PATTERN.fullmatch(video_path.stem)

    if match is None:
        raise ValueError(
            f"Invalid filename format: {video_path.name}"
        )

    participant_num = int(match.group(1))
    action_code = match.group(2).lower()
    repetition = int(match.group(3))

    if not 1 <= participant_num <= 55:
        raise ValueError(
            f"Invalid participant: p{participant_num}"
        )

    if action_code not in STROKES:
        raise ValueError(
            f"Unknown stroke code: {action_code}"
        )

    skill_level = (
        "beginner" if participant_num <= 31 else "expert"
    )

    return {
        "participant_id": f"p{participant_num}",
        "stroke_code": action_code,
        "stroke_type": STROKES[action_code],
        "repetition": repetition,
        "skill_level": skill_level,
    }


# 3. Extract video properties
def get_video_info(video_path):
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise ValueError(
            f"Cannot open video: {video_path}"
        )

    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )
        width = int(
            cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        )
        height = int(
            cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )
    finally:
        cap.release()

    if fps <= 0 or frame_count <= 0:
        raise ValueError(
            f"Invalid FPS or frame count: {video_path}"
        )

    duration = frame_count / fps

    return {
        "fps": round(fps, 3),
        "frame_count": frame_count,
        "width": width,
        "height": height,
        "duration_seconds": round(duration, 3),
    }


# 4. Generate metadata.csv
def build_metadata(input_dir, output_csv):
    input_dir = Path(input_dir).resolve()
    output_csv = Path(output_csv)

    if not input_dir.is_dir():
        raise FileNotFoundError(
            f"Dataset folder not found: {input_dir}"
        )

    # Search all subfolders for RGB AVI videos
    video_files = sorted(
        path
        for path in input_dir.rglob("*")
        if path.is_file()
        and path.suffix.lower() == ".avi"
    )

    if not video_files:
        raise FileNotFoundError(
            "No AVI videos found in the dataset folder."
        )

    print(f"Found {len(video_files)} videos.")

    records = []
    errors = []
    seen = set()

    for index, video_path in enumerate(video_files, 1):
        try:
            labels = parse_filename(video_path)
            video_info = get_video_info(video_path)

            # Verify stroke agrees with its folder name,
            # when the folder name is recognized.
            folder_code = video_path.parent.name.lower()

            if folder_code in STROKES:
                if STROKES[folder_code] != labels["stroke_type"]:
                    raise ValueError(
                        "Filename and folder stroke mismatch"
                    )

            key = (
                labels["participant_id"],
                labels["stroke_type"],
                labels["repetition"],
            )

            if key in seen:
                raise ValueError(
                    f"Duplicate participant/stroke/repetition: {key}"
                )

            seen.add(key)

            record = {
                "video_file": video_path.name,
                "video_path": str(video_path),
                "relative_path": str(
                    video_path.relative_to(input_dir)
                ),
                **labels,
                **video_info,
            }

            records.append(record)

        except Exception as error:
            errors.append({
                "video_file": video_path.name,
                "video_path": str(video_path),
                "error": str(error),
            })

        if index % 100 == 0:
            print(
                f"Processed {index}/{len(video_files)} videos"
            )

    if not records:
        raise ValueError(
            "No valid videos found. Check filenames and files."
        )

    metadata = pd.DataFrame(records)

    metadata["participant_number"] = (
        metadata["participant_id"]
        .str.extract(r"p(\d+)")[0]
        .astype(int)
    )

    metadata = metadata.sort_values(
        by=["participant_number", "stroke_type", "repetition"]
    ).drop(columns=["participant_number"])

    output_csv.parent.mkdir(
        parents=True, exist_ok=True
    )

    metadata.to_csv(output_csv, index=False)

    error_path = output_csv.with_name(
        "metadata_errors.csv"
    )

    if errors:
        pd.DataFrame(errors).to_csv(
            error_path, index=False
        )
    elif error_path.exists():
        error_path.unlink()

    # 5. Display dataset summary
    print("\n========== DATASET SUMMARY ==========")
    print(f"Total AVI files: {len(video_files)}")
    print(f"Valid videos: {len(metadata)}")
    print(f"Errors: {len(errors)}")

    print(
        f"\nUnique participants: "
        f"{metadata['participant_id'].nunique()}"
    )

    print(
        f"Unique stroke classes: "
        f"{metadata['stroke_type'].nunique()}"
    )

    print("\nVideos per stroke:")
    print(metadata["stroke_type"].value_counts())

    print("\nVideos by experience level:")
    print(metadata["skill_level"].value_counts())

    print("\nFirst five records:")
    print(metadata.head())

    print(f"\nMetadata saved to: {output_csv}")

    if errors:
        print(f"Errors saved to: {error_path}")

    if len(metadata) != 1980:
        print(
            "\nWARNING: Expected approximately 1980 RGB "
            "videos. Check whether the dataset is complete."
        )

    return metadata


# 6. Run from terminal
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate THETIS RGB metadata"
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Path to the VIDEO_RGB directory",
    )

    parser.add_argument(
        "--output",
        default="data/metadata.csv",
        help="Output CSV file",
    )

    args = parser.parse_args()

    build_metadata(
        input_dir=args.input,
        output_csv=args.output,
    )

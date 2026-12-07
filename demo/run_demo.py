"""Offline AI Tennis Coach demo. Run from the repository root."""

import argparse
import json
import os
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("readiness", "run", "validate"))
    parser.add_argument("--video", type=Path)
    parser.add_argument("--data-root", type=Path, default=os.environ.get("TENNIS_DATA_ROOT"))
    parser.add_argument("--dataset-version")
    parser.add_argument("--detector-run")
    parser.add_argument("--detector", choices=("motion", "cnn"))
    parser.add_argument("--pose-model", type=Path)
    parser.add_argument("--classifier-dir", type=Path)
    parser.add_argument("--ffprobe", default="ffprobe")
    parser.add_argument("--ffmpeg", help="FFmpeg executable for browser preview generation")
    parser.add_argument("--browser-preview", action="store_true",
                        help="Create a timing-verified H.264 preview if the source needs one")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--run-id")
    parser.add_argument("--cache-dir", type=Path, help="Optional raw landmark cache for one video and asset identity")
    parser.add_argument("--context-frames", type=int, default=4, help="Maximum processing frames added per side")
    parser.add_argument("--size", type=int, nargs=2, metavar=("WIDTH", "HEIGHT"), default=(960, 600))
    parser.add_argument("--verified-player-id", help="Opt into handedness pooling only for a verified single-player recording")
    parser.add_argument("--report-dir", type=Path)
    args = parser.parse_args(argv)

    if args.action == "validate":
        if args.report_dir is None:
            parser.error("validate requires --report-dir")
        from demo.demo_output import validate_report

        result = validate_report(args.report_dir)
        print(json.dumps(dict(status=result["status"], fingerprint=result["fingerprint"]), indent=2))
        return 0

    for key in ("data_root", "dataset_version", "detector_run", "detector"):
        if not getattr(args, key):
            parser.error(f"{args.action} requires --{key.replace('_', '-')}")
    if args.action == "run" and not (args.video and args.run_id):
        parser.error("run requires --video and --run-id")
    if args.context_frames < 0:
        parser.error("--context-frames must be nonnegative")
    if args.size[0] < 640 or args.size[1] < 400:
        parser.error("--size must be at least 640 x 400")

    # Set before importing Part A/C configuration. Part C owns the repository
    # fallback when the external references directory has not been created.
    root = args.data_root.resolve()
    os.environ["TENNIS_DATA_ROOT"] = str(root)
    from demo.demo_assets import Settings, detector_inventory, inspect_assets
    from models.predict import default_streams_dir

    settings = Settings(root, args.dataset_version, args.detector_run, args.detector,
                        args.pose_model or root / "models" / "pose_landmarker_lite.task",
                        args.classifier_dir or default_streams_dir(), args.ffprobe, args.device)
    if args.action == "readiness":
        readiness, _ = inspect_assets(settings, args.video)
        readiness["detector_inventory"] = detector_inventory(settings, readiness["assets"]["pose_model"])
        print(json.dumps(readiness, indent=2, allow_nan=False))
        return 0 if all(readiness[key] for key in (
            "detection_ready", "classification_ready", "feedback_ready", "all_references_available"
        )) else 1

    from demo.pipeline import run_demo

    report = run_demo(settings, args.video, args.output_dir or root / "continuous_videos" / "demos", args.run_id,
                      context_frames=args.context_frames, size=tuple(args.size), cache_dir=args.cache_dir,
                      verified_player_id=args.verified_player_id, browser_preview=args.browser_preview,
                      ffmpeg=args.ffmpeg)
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["status"] in {"complete", "zero_events"} else 1


if __name__ == "__main__":
    raise SystemExit(main())

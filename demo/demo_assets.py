"""Inspect the frozen runtime assets used by the integrated demo."""

import importlib.metadata
import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from analysis import feedback, references
from demo.annotation_session import identifier, source_sha256
from detector.continuous import PreprocessConfig
from detector.make_windows import WindowConfig
from detector.run_detector import check_compatibility, load_detector, read_configuration
from models import predict as classifier


STATISTICAL_FILES = (
    "results/c1_player_features.csv",
    "results/c1_stroke_features.csv",
    "results/c2_selected_features.json",
)


@dataclass(frozen=True)
class Settings:
    data_root: Path
    dataset_version: str
    detector_run: str
    detector_kind: str
    pose_model: Path
    classifier_dir: Path
    ffprobe: str
    device: str = "cpu"

    @property
    def detector_dir(self):
        version = identifier(self.dataset_version, "Dataset version")
        run = identifier(self.detector_run, "Detector run ID")
        return self.data_root / "continuous_videos" / "datasets" / version / "detectors" / run


def file_identity(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=source_sha256(path), bytes=path.stat().st_size)


def problem(error):
    return f"{type(error).__name__}: {error}"


def inspected(check):
    try:
        return dict(status="available", **check())
    except FileNotFoundError as error:
        return dict(status="missing", reason=problem(error))
    except Exception as error:
        return dict(status="incompatible", reason=problem(error))


def nonempty_file(path):
    identity = file_identity(path)
    if not identity["bytes"]:
        raise ValueError(f"Empty asset: {path}")
    return identity


def dependency_versions():
    names = ("numpy", "opencv-python", "mediapipe", "torch", "scipy", "scikit-learn",
             "pandas", "matplotlib", "Pillow")
    versions = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def inspect_classifier(settings):
    manifest = nonempty_file(settings.classifier_dir / classifier.STREAMS_MANIFEST)
    # Part B owns the manifest, checkpoint checksums and model compatibility checks.
    classifier.clear_cache()
    try:
        bundle = classifier.get_model("streams", settings.device, settings.classifier_dir)
    except classifier.CheckpointError as error:
        if "found 0" in str(error):
            raise FileNotFoundError(str(error)) from error
        raise
    manifest_data = json.loads(Path(manifest["path"]).read_text(encoding="utf-8"))
    return dict(manifest=manifest, commit=bundle["commit"], members=bundle["names"],
                checkpoints=[nonempty_file(path) for path in bundle["paths"]],
                configuration=manifest_data)


def inspect_statistics():
    files = [nonempty_file(path) for path in STATISTICAL_FILES]
    feedback._expert_stats.cache_clear()
    feedback._selected.cache_clear()
    feedback._sources.cache_clear()
    statistics = feedback._expert_stats()
    feedback._selected()
    feedback._sources()
    if set(feedback.STROKES) - set(statistics):
        raise ValueError("Part C statistical resources lack one or more stroke classes")
    return dict(files=files)


def inspect_pose_model(path):
    identity = nonempty_file(path)
    import mediapipe as mp

    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(path), delegate=mp.tasks.BaseOptions.Delegate.CPU),
        running_mode=mp.tasks.vision.RunningMode.VIDEO, num_poses=1,
    )
    with mp.tasks.vision.PoseLandmarker.create_from_options(options):
        pass
    return identity


def inspect_ffprobe(command):
    executable = shutil.which(command)
    if executable is None:
        raise FileNotFoundError(f"FFprobe executable not found: {command}")
    version = subprocess.run([executable, "-version"], capture_output=True, text=True, check=True, timeout=15)
    banner = version.stdout.splitlines()[0]
    if not banner.startswith("ffprobe version "):
        raise ValueError(f"Executable did not report an FFprobe version: {executable}")
    return dict(path=str(Path(executable).resolve()), version=banner)


def inspect_reference(kind, directory):
    identity = nonempty_file(directory / f"{references.slug(kind)}.npz")
    ref = references.load_reference(kind, directory)
    pose, distances = np.asarray(ref["mean_pose"]), np.asarray(ref["expert_distances"])
    if (pose.ndim != 3 or pose.shape[1:] != (23, 3) or len(pose) < 2
            or distances.ndim != 1 or not len(distances)
            or not np.isfinite(pose).all() or not np.isfinite(distances).all()):
        raise ValueError(f"Incompatible expert reference: {identity['path']}")
    return identity


def detector_inventory(settings, pose_model):
    inventory = {}
    for folder in sorted(settings.detector_dir.parent.glob("*/manifest.json")):
        def inspect(run=folder.parent):
            _, _, manifest = load_detector(run, require_approved=True)
            provenance = manifest["provenance"]
            if provenance["dataset_version"] != settings.dataset_version:
                raise ValueError("Detector dataset version differs from its directory")
            digest = provenance["pose_model_sha256"]
            return dict(kind=manifest["detector_type"], fingerprint=manifest["fingerprint"],
                        pose_model_matches=None if pose_model["status"] != "available"
                        else pose_model["sha256"] == digest)
        inventory[folder.parent.name] = inspected(inspect)
    return inventory


def inspect_assets(settings, video=None):
    # Resolve asset paths exactly as their owning components do.
    assets = {
        "pose_model": inspected(lambda: inspect_pose_model(settings.pose_model)),
        "classifier": inspected(lambda: inspect_classifier(settings)),
        "feedback_statistics": inspected(inspect_statistics),
    }
    assets["ffprobe"] = inspected(lambda: inspect_ffprobe(settings.ffprobe))
    if video is not None:
        assets["video"] = inspected(lambda: nonempty_file(video))

    loaded = None

    def detector_asset():
        nonlocal loaded
        model, _, manifest = load_detector(settings.detector_dir, settings.device, require_approved=True)
        provenance = manifest["provenance"]
        if manifest["detector_type"] != settings.detector_kind:
            raise ValueError("Approved detector type differs from --detector")
        if provenance["dataset_version"] != settings.dataset_version:
            raise ValueError("Approved detector dataset version differs from --dataset-version")
        pre = read_configuration(PreprocessConfig, provenance["preprocessing"])
        window = read_configuration(WindowConfig, provenance["window"])
        pose = assets["pose_model"]
        if pose["status"] == "available":
            check_compatibility(manifest, preprocessing=pre, window=window, pose_model_sha256=pose["sha256"])
        loaded = (model, manifest, pre, window)
        return dict(path=str(settings.detector_dir.resolve()), manifest=manifest)

    assets["detector"] = inspected(detector_asset)
    directory = references.references_dir().resolve()
    assets["references"] = {
        kind: inspected(lambda kind=kind: inspect_reference(kind, directory))
        for kind in feedback.STROKES
    }
    missing = [kind for kind, item in assets["references"].items() if item["status"] != "available"]
    readiness = dict(assets=assets, unavailable_references=missing)
    for stage, keys in (
        ("detection", ("pose_model", "ffprobe", "detector", *(("video",) if video is not None else ()))),
        ("classification", ("classifier",)),
        ("feedback", ("feedback_statistics",)),
    ):
        readiness[f"{stage}_ready"] = all(assets[key]["status"] == "available" for key in keys)
    readiness["all_references_available"] = not missing
    return readiness, loaded

# B1 – PyTorch Dataset/DataLoader – Person B
"""
PyTorch dataset for THETIS stroke classification (B2-B5) plus clip-level
preprocessing that predict() (B7) can reuse on a single stroke.

Data flow
---------
cleaned/*.npz (Drive, slow)  --build_cache()-->  cache/cleaned_sequences.npz (local)
    full variable-length (T, 23, 3) sequences + labels, participant IDs,
    video paths and fps. Not resampled.

TennisStrokeDataset(split)  -->  preprocess_clip() per clip at load time:
    [optional handedness canonicalisation on the full clip]
    -> prepare_stroke() -> (64, 23, 3) -> [optional drop z] -> (64, 23, C)

Coordinates (from cleaned/): hip-centred per frame, scaled by the video's
median 2D torso length, +x = image right, +y = down, z = MediaPipe relative
depth (negative = closer to camera, 3-6x noisier than x/y).

Usage
-----
    python -m models.dataset --check            # build cache if missing + checks
    python -m models.dataset --check --rebuild-cache

    from models.dataset import get_dataloaders
    train_dl, val_dl, test_dl = get_dataloaders(batch_size=32, seed=42,
                                                use_z=False, handedness="per_clip")
"""

import argparse
import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from config import CHECKPOINTS, CLEANED  # noqa: E402
from data_pipeline.preprocess import prepare_stroke  # noqa: E402

# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------

METADATA_CSV = REPO_ROOT / "data" / "metadata.csv"
SPLITS_JSON = REPO_ROOT / "data" / "splits.json"  # read directly; never import make_splits
CACHE_DIR = Path(os.environ.get("TENNIS_CACHE", REPO_ROOT / "cache"))
CACHE_FILE = CACHE_DIR / "cleaned_sequences.npz"
RF_CHECKPOINT = Path(CHECKPOINTS) / "random_forest.joblib"

SPLITS = ("train", "val", "test")
NUM_FRAMES = 64
NUM_JOINTS = 23
EXPECTED_NUM_CLIPS = 1903

JOINT_IDS = [0] + list(range(11, 33))  # MediaPipe IDs; array index = ID - 10 (nose = 0)
LEFT_WRIST_IDX = 15 - 10
RIGHT_WRIST_IDX = 16 - 10

# Fixed class order shared by every model. Alphabetical, which is the order of
# classes_ in the Random Forest checkpoint (verified by check_rf_label_order()).
CLASS_NAMES = (
    "Backhand",
    "Backhand slice",
    "Backhand volley",
    "Backhand with two hands",
    "Forehand flat",
    "Forehand open stance",
    "Forehand slice",
    "Forehand volley",
    "Service flat",
    "Service kick",
    "Service slice",
    "Smash",
)
CLASS_TO_IDX = {name: i for i, name in enumerate(CLASS_NAMES)}
NUM_CLASSES = len(CLASS_NAMES)
assert list(CLASS_NAMES) == sorted(CLASS_NAMES)


def _mirror_permutation():
    """Array-index permutation that swaps MediaPipe left/right pairs (11-12 ... 31-32)."""
    perm = list(range(NUM_JOINTS))
    for left_id in range(11, 33, 2):
        a, b = left_id - 10, left_id + 1 - 10
        perm[a], perm[b] = b, a
    return np.array(perm)


MIRROR_PERM = _mirror_permutation()


# ----------------------------------------------------------------------------
# Clip-level functions (no labels / participant info; reusable by predict())
# ----------------------------------------------------------------------------

def mirror(seq):
    """Mirror a pose sequence horizontally.

    x -> -x and left/right joint pairs are swapped; the nose, y and z are
    unchanged. Works on any array shaped (..., 23, C) with C >= 1 and returns
    a new array. mirror(mirror(s)) == s exactly.
    """
    arr = np.asarray(seq)
    if arr.shape[-2] != NUM_JOINTS:
        raise ValueError(f"Expected {NUM_JOINTS} joints on axis -2, got shape {arr.shape}")
    out = arr[..., MIRROR_PERM, :].copy()
    out[..., 0] = -out[..., 0]
    return out


def wrist_peak_speeds(seq):
    """Peak 2D frame-to-frame displacement of joint 15 and joint 16.

    Returns (left_peak, right_peak) in torso units per frame. FPS is not
    needed: both wrists come from the same clip, so it cancels in the
    comparison.
    """
    arr = np.asarray(seq, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[1] != NUM_JOINTS or arr.shape[2] < 2 or len(arr) < 2:
        raise ValueError(f"Expected (T>=2, 23, C>=2), got shape {arr.shape}")
    left = np.linalg.norm(np.diff(arr[:, LEFT_WRIST_IDX, :2], axis=0), axis=1).max()
    right = np.linalg.norm(np.diff(arr[:, RIGHT_WRIST_IDX, :2], axis=0), axis=1).max()
    return float(left), float(right)


def canonicalize_handedness(seq):
    """Mirror the clip if joint 16's peak wrist speed is strictly higher than joint 15's.

    After this the faster wrist is always joint 15 (the majority in THETIS).
    Uses only the clip itself. Returns (sequence, was_mirrored).
    """
    left, right = wrist_peak_speeds(seq)
    if right > left:
        return mirror(seq), True
    return np.asarray(seq).copy(), False


def preprocess_clip(seq, use_z=True, handedness="none", num_frames=NUM_FRAMES):
    """Full cleaned clip (T, 23, 3) -> model input (num_frames, 23, C), float32.

    Steps: optional handedness canonicalisation on the full-length clip,
    prepare_stroke() resampling, then drop z if use_z is False.
    Returns (x, was_mirrored).
    """
    if handedness not in ("none", "per_clip"):
        raise ValueError(f"handedness must be 'none' or 'per_clip', got {handedness!r}")
    mirrored = False
    seq = np.asarray(seq, dtype=np.float32)
    if handedness == "per_clip":
        seq, mirrored = canonicalize_handedness(seq)
    x = prepare_stroke(seq, num_frames=num_frames)
    if not use_z:
        x = x[..., :2]
    return np.ascontiguousarray(x, dtype=np.float32), mirrored


# ----------------------------------------------------------------------------
# Train-only augmentations (B4)
# ----------------------------------------------------------------------------

SCALE_RANGE = 0.10          # scale factor in [0.9, 1.1]
ROTATION_DEG = 10.0         # rotation in the x-y plane in [-10, 10] degrees
TIME_JITTER_MAX = 0.10      # crop up to 10% of the clip in total (start + end)


def resample_window(seq, start_frac=0.0, end_frac=0.0, num_frames=NUM_FRAMES):
    """Resample the window [start_frac, 1 - end_frac] of a full clip to num_frames.

    Same steps as prepare_stroke() (linear interpolation over normalised frame
    index), so start_frac = end_frac = 0 reproduces prepare_stroke() exactly.
    One window for all joints and coordinates keeps the body synchronised.
    """
    points = np.asarray(seq, dtype=np.float32)
    if points.ndim != 3 or len(points) < 2:
        raise ValueError(f"Expected (T>=2, J, C), got {points.shape}")
    if not (0 <= start_frac and 0 <= end_frac and start_frac + end_frac < 1):
        raise ValueError("invalid crop window")
    original_time = np.linspace(0, 1, len(points))
    target_time = np.linspace(start_frac, 1 - end_frac, num_frames)
    flattened = points.reshape(len(points), -1)
    resampled = np.empty((num_frames, flattened.shape[1]), dtype=np.float32)
    for feature in range(flattened.shape[1]):
        resampled[:, feature] = np.interp(target_time, original_time, flattened[:, feature])
    return resampled.reshape(num_frames, *points.shape[1:])


def scale_rotate(x, scale=1.0, angle_deg=0.0):
    """Scale all coordinates by `scale`, then rotate x-y about the origin (hip centre).

    One scale and one angle for the whole clip: every joint and frame gets the
    same rigid transform (plus uniform scale), so the skeleton is not distorted.
    z (if present) is scaled but not rotated.
    """
    out = np.asarray(x, dtype=np.float32) * np.float32(scale)
    if angle_deg != 0.0:
        a = np.deg2rad(angle_deg)
        c, s = np.float32(np.cos(a)), np.float32(np.sin(a))
        xs, ys = out[..., 0].copy(), out[..., 1].copy()
        out[..., 0] = c * xs - s * ys
        out[..., 1] = s * xs + c * ys
    return out


# ----------------------------------------------------------------------------
# Input streams (joint / bone / motion)
# ----------------------------------------------------------------------------

STREAMS = ("joint", "bone", "motion")   # canonical channel order
DEFAULT_STREAMS = ("joint",)

# Bone parent by MediaPipe ID: the neighbour in the saved 28-edge ST-GCN skeleton
# with the smaller hop distance to the hips (same d as the spatial partitions;
# every joint below has exactly one such neighbour). Special cases, chosen to
# stay left/right symmetric: nose -> midpoint of shoulders 11/12; each hip ->
# midpoint of hips 23/24. models.streams_cv check re-derives this table from the
# saved edges and asserts it matches.
BONE_PARENT_IDS = {
    11: 23, 12: 24, 13: 11, 14: 12, 15: 13, 16: 14,
    17: 15, 18: 16, 19: 15, 20: 16, 21: 15, 22: 16,
    25: 23, 26: 24, 27: 25, 28: 26, 29: 27, 30: 28, 31: 27, 32: 28,
}
BONE_MIDPOINT_PARENTS = {0: (11, 12), 23: (23, 24), 24: (23, 24)}
_ID_TO_IDX = {jid: i for i, jid in enumerate(JOINT_IDS)}   # nose -> 0, ID k >= 11 -> k - 10
_BONE_CHILD_IDX = np.array([_ID_TO_IDX[j] for j in BONE_PARENT_IDS])
_BONE_PARENT_IDX = np.array([_ID_TO_IDX[p] for p in BONE_PARENT_IDS.values()])
assert sorted(list(BONE_PARENT_IDS) + list(BONE_MIDPOINT_PARENTS)) == JOINT_IDS


def bone_stream(x):
    """Each joint minus its parent (see BONE_PARENT_IDS). x: (..., 23, C) -> same shape."""
    x = np.asarray(x, dtype=np.float32)
    if x.shape[-2] != NUM_JOINTS:
        raise ValueError(f"Expected {NUM_JOINTS} joints on axis -2, got shape {x.shape}")
    out = np.empty_like(x)
    out[..., _BONE_CHILD_IDX, :] = x[..., _BONE_CHILD_IDX, :] - x[..., _BONE_PARENT_IDX, :]
    for jid, (a, b) in BONE_MIDPOINT_PARENTS.items():
        mid = np.float32(0.5) * (x[..., _ID_TO_IDX[a], :] + x[..., _ID_TO_IDX[b], :])
        out[..., _ID_TO_IDX[jid], :] = x[..., _ID_TO_IDX[jid], :] - mid
    return out


def motion_stream(x):
    """x[t+1] - x[t] along the time axis (-3); the last frame is zero."""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim < 3 or x.shape[-2] != NUM_JOINTS:
        raise ValueError(f"Expected (..., T, {NUM_JOINTS}, C), got shape {x.shape}")
    out = np.zeros_like(x)
    out[..., :-1, :, :] = x[..., 1:, :, :] - x[..., :-1, :, :]
    return out


def validate_streams(streams):
    """Non-empty, known, no duplicates, canonical order (joint, bone, motion). Returns a tuple."""
    streams = tuple(streams)
    if not streams:
        raise ValueError("streams must not be empty")
    unknown = [s for s in streams if s not in STREAMS]
    if unknown:
        raise ValueError(f"Unknown stream(s) {unknown}; choose from {STREAMS}")
    if len(set(streams)) != len(streams):
        raise ValueError(f"Duplicate stream in {streams}")
    if list(streams) != [s for s in STREAMS if s in streams]:
        raise ValueError(f"streams must be in the order {STREAMS}, got {streams}")
    return streams


def apply_streams(x, streams=DEFAULT_STREAMS):
    """(T, 23, C) model input -> (T, 23, C * len(streams)), streams stacked on the channel axis.

    Computed from the final input (after preprocessing and augmentation), so
    the bone/motion streams always match the joints the model sees.
    """
    streams = validate_streams(streams)
    if streams == DEFAULT_STREAMS:
        return x
    fn = {"joint": lambda a: np.asarray(a, dtype=np.float32), "bone": bone_stream, "motion": motion_stream}
    return np.ascontiguousarray(np.concatenate([fn[s](x) for s in streams], axis=-1), dtype=np.float32)


# ----------------------------------------------------------------------------
# Cache
# ----------------------------------------------------------------------------

def _metadata_lookup():
    meta = pd.read_csv(METADATA_CSV)
    meta["npz_path"] = (
        meta["relative_path"].str.replace("\\", "/", regex=False)
        .str.replace(r"\.avi$", ".npz", regex=True, case=False)
    )
    if meta["npz_path"].duplicated().any():
        raise ValueError("Duplicate video paths in metadata.csv")
    return meta.set_index("npz_path")


def build_cache(rebuild=False, cache_file=CACHE_FILE, cleaned_root=CLEANED,
                expected_num_clips=EXPECTED_NUM_CLIPS):
    """Read every cleaned .npz once and save full sequences + info to one local file.

    Skipped if the cache already exists, unless rebuild=True. The file holds
    no Python objects (no pickle): all frames are concatenated into one
    (sum T, 23, 3) array with per-clip offsets. Splits are NOT stored; they
    are read from data/splits.json whenever a dataset is built.
    """
    cache_file = Path(cache_file)
    if cache_file.exists() and not rebuild:
        return cache_file

    cleaned_root = Path(cleaned_root)
    files = sorted(cleaned_root.rglob("*.npz"))
    if not files:
        raise FileNotFoundError(f"No .npz files under {cleaned_root}")
    lookup = _metadata_lookup()

    sequences, fps, paths, pids, strokes = [], [], [], [], []
    for i, path in enumerate(files, 1):
        rel = path.relative_to(cleaned_root).as_posix()
        if rel not in lookup.index:
            raise ValueError(f"No metadata row for {rel}")
        with np.load(path) as data:
            seq = np.asarray(data["landmarks"], dtype=np.float32)
            clip_fps = float(data["fps"])
            joint_ids = data["joint_ids"]
        if seq.ndim != 3 or seq.shape[1:] != (NUM_JOINTS, 3) or len(seq) < 2:
            raise ValueError(f"{rel}: bad shape {seq.shape}")
        if not np.isfinite(seq).all():
            raise ValueError(f"{rel}: non-finite values")
        if not np.array_equal(joint_ids, JOINT_IDS):
            raise ValueError(f"{rel}: unexpected joint_ids {joint_ids}")
        if not (np.isfinite(clip_fps) and clip_fps > 0):
            raise ValueError(f"{rel}: bad fps {clip_fps}")
        info = lookup.loc[rel]
        if info["stroke_type"] not in CLASS_TO_IDX:
            raise ValueError(f"{rel}: unknown stroke {info['stroke_type']!r}")
        sequences.append(seq)
        fps.append(clip_fps)
        paths.append(rel)
        pids.append(str(info["participant_id"]))
        strokes.append(str(info["stroke_type"]))
        if i % 100 == 0 or i == len(files):
            print(f"  cache: read {i}/{len(files)}", flush=True)

    if expected_num_clips is not None and len(sequences) != expected_num_clips:
        raise ValueError(f"Expected {expected_num_clips} clips, found {len(sequences)}")

    lengths = np.array([len(s) for s in sequences], dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(lengths)])
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_file.with_name(cache_file.stem + ".tmp.npz")
    np.savez(
        tmp,
        frames=np.concatenate(sequences).astype(np.float32),
        offsets=offsets,
        fps=np.array(fps, dtype=np.float32),
        video_paths=np.array(paths),
        participant_ids=np.array(pids),
        stroke_names=np.array(strokes),
    )
    tmp.replace(cache_file)
    _CACHE_MEMO.pop(str(cache_file), None)
    print(f"  cache: saved {len(sequences)} clips to {cache_file}")
    return cache_file


_CACHE_MEMO = {}


def load_cache(cache_file=CACHE_FILE, rebuild=False):
    """Return dict with 'sequences' (list of (T, 23, 3)), 'fps', 'video_paths',
    'participant_ids', 'stroke_names'. Builds the cache first if needed."""
    cache_file = Path(cache_file)
    build_cache(rebuild=rebuild, cache_file=cache_file)
    key = str(cache_file)
    if key not in _CACHE_MEMO:
        with np.load(cache_file, allow_pickle=False) as d:
            frames, offsets = d["frames"], d["offsets"]
            _CACHE_MEMO[key] = {
                "sequences": [frames[offsets[i]:offsets[i + 1]] for i in range(len(offsets) - 1)],
                "fps": d["fps"].copy(),
                "video_paths": d["video_paths"].tolist(),
                "participant_ids": d["participant_ids"].tolist(),
                "stroke_names": d["stroke_names"].tolist(),
            }
    return _CACHE_MEMO[key]


# ----------------------------------------------------------------------------
# Splits and label checks
# ----------------------------------------------------------------------------

def load_splits(path=SPLITS_JSON):
    """Read data/splits.json and return {participant_id: split}. Asserts no overlap."""
    with open(path) as f:
        splits = json.load(f)
    if set(splits) != set(SPLITS):
        raise ValueError(f"splits.json keys {set(splits)} != {set(SPLITS)}")
    owner = {}
    for split in SPLITS:
        for pid in splits[split]:
            assert pid not in owner, f"Participant {pid} in both {owner[pid]} and {split}"
            owner[pid] = split
    return owner


def assert_disjoint(datasets):
    """No participant ID and no video path may appear in more than one split."""
    seen_pid, seen_path = {}, {}
    for ds in datasets:
        for pid in set(ds.participant_ids):
            assert pid not in seen_pid, f"Participant {pid} in both {seen_pid[pid]} and {ds.split}"
            seen_pid[pid] = ds.split
        for path in ds.video_paths:
            assert path not in seen_path, f"Video {path} in both {seen_path[path]} and {ds.split}"
            seen_path[path] = ds.split


def check_rf_label_order(checkpoint=RF_CHECKPOINT):
    """Assert CLASS_NAMES matches classes_ of the Random Forest checkpoint."""
    import joblib

    rf = joblib.load(checkpoint)["model"]
    rf_classes = [str(c) for c in rf.classes_]
    if rf_classes != list(CLASS_NAMES):
        raise AssertionError(f"Label order mismatch:\n RF: {rf_classes}\n us: {list(CLASS_NAMES)}")
    return rf_classes


# ----------------------------------------------------------------------------
# Dataset
# ----------------------------------------------------------------------------

class TennisStrokeDataset(Dataset):
    """THETIS strokes for one participant split.

    Returns (x, y): x float32 tensor (64, 23, C), y int64 class index into
    CLASS_NAMES. C = 3 if use_z else 2.

    Attributes for evaluation: participant_ids, video_paths, labels, fps,
    mirrored_mask (clips flipped by handedness="per_clip").

    handedness:   "none" | "per_clip" (see canonicalize_handedness).
    mirror_aug_p: probability of a random horizontal mirror per sample.
                  Train split only. With handedness="per_clip" it undoes
                  the canonicalisation for the augmented samples.
    aug_seed:     seed for the augmentation RNG (re-seeded per worker by
                  get_dataloaders()).
    scale_aug, rotate_aug, time_jitter_aug (train role only, off by default):
                  per-clip random scale (±10%), x-y rotation (±10°) and
                  temporal crop (up to 10% in total, split randomly between
                  start and end, resampled back to 64 frames). Applied after
                  mirror augmentation, in the order jitter -> scale -> rotate.
    participants: optional explicit list of participant IDs (e.g. a CV fold).
                  `split` is then the role ("train" or "val"), which decides
                  whether augmentation is allowed. Test players are refused
                  for the train and val roles.
    streams:      input streams, subset of ("joint", "bone", "motion") in that
                  order (default ("joint",) = unchanged behaviour). Computed per
                  sample in __getitem__ AFTER augmentation and stacked on the
                  channel axis, so C becomes C * len(streams).

    No normalisation statistics are computed: the cleaned data is already
    hip-centred and torso-scaled. If statistics are added later, compute
    them on this run's / fold's training participants only.
    """

    def __init__(self, split, use_z=True, handedness="none", mirror_aug_p=0.0,
                 aug_seed=0, cache_file=CACHE_FILE, rebuild_cache=False, *,
                 scale_aug=False, rotate_aug=False, time_jitter_aug=False, participants=None,
                 streams=DEFAULT_STREAMS):
        self.streams = validate_streams(streams)
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
        if not 0.0 <= mirror_aug_p <= 1.0:
            raise ValueError("mirror_aug_p must be in [0, 1]")
        if mirror_aug_p > 0 and split != "train":
            raise ValueError("mirror_aug_p only applies to the train split")
        if (scale_aug or rotate_aug or time_jitter_aug) and split != "train":
            raise ValueError("geometric augmentation only applies to the train split")
        if mirror_aug_p > 0 and handedness == "per_clip":
            warnings.warn("mirror_aug_p > 0 with handedness='per_clip' un-canonicalises "
                          "the augmented samples.", stacklevel=2)

        self.split = split
        self.use_z = use_z
        self.handedness = handedness
        self.mirror_aug_p = float(mirror_aug_p)
        self.scale_aug = bool(scale_aug)
        self.rotate_aug = bool(rotate_aug)
        self.time_jitter_aug = bool(time_jitter_aug)
        self._rng = torch.Generator().manual_seed(int(aug_seed))

        cache = load_cache(cache_file, rebuild=rebuild_cache)
        owner = load_splits()
        missing = sorted({p for p in cache["participant_ids"] if p not in owner})
        if missing:
            raise ValueError(f"Participants not in splits.json: {missing}")
        if participants is None:
            idx = [i for i, p in enumerate(cache["participant_ids"]) if owner[p] == split]
        else:
            wanted = set(participants)
            if not wanted:
                raise ValueError("participants must not be empty")
            unknown = sorted(wanted - set(owner))
            if unknown:
                raise ValueError(f"Unknown participants: {unknown}")
            if split != "test":
                test_players = sorted(p for p in wanted if owner[p] == "test")
                assert not test_players, f"Test players in {split} role: {test_players}"
            idx = [i for i, p in enumerate(cache["participant_ids"]) if p in wanted]

        xs, mirrored, full = [], [], []
        for i in idx:
            x, m = preprocess_clip(cache["sequences"][i], use_z=use_z, handedness=handedness)
            xs.append(x)
            mirrored.append(m)
            if self.time_jitter_aug:
                seq = np.asarray(cache["sequences"][i], dtype=np.float32)
                full.append(mirror(seq) if m else seq)

        self.full_sequences = full   # canonicalised full clips (only kept for time jitter)
        self.x = np.stack(xs)  # (N, 64, 23, C) float32
        self.labels = np.array([CLASS_TO_IDX[cache["stroke_names"][i]] for i in idx], dtype=np.int64)
        self.participant_ids = [cache["participant_ids"][i] for i in idx]
        self.video_paths = [cache["video_paths"][i] for i in idx]
        self.fps = cache["fps"][idx].copy()
        self.mirrored_mask = np.array(mirrored, dtype=bool)

    @property
    def num_channels(self):
        return self.x.shape[-1] * len(self.streams)

    def __len__(self):
        return len(self.labels)

    def _uniform(self, low, high):
        return low + (high - low) * torch.rand((), generator=self._rng, dtype=torch.float64).item()

    def __getitem__(self, i):
        x = self.x[i]
        do_mirror = (self.mirror_aug_p > 0
                     and torch.rand((), generator=self._rng).item() < self.mirror_aug_p)
        if self.time_jitter_aug:
            # Mirror the full clip (mirror commutes exactly with resampling), then crop.
            seq = self.full_sequences[i]
            if do_mirror:
                seq = mirror(seq)
            total = self._uniform(0.0, TIME_JITTER_MAX)
            share = self._uniform(0.0, 1.0)
            x = resample_window(seq, total * share, total * (1.0 - share))
            if not self.use_z:
                x = x[..., :2]
        elif do_mirror:
            x = mirror(x)
        if self.scale_aug or self.rotate_aug:
            scale = 1.0 + self._uniform(-SCALE_RANGE, SCALE_RANGE) if self.scale_aug else 1.0
            angle = self._uniform(-ROTATION_DEG, ROTATION_DEG) if self.rotate_aug else 0.0
            x = scale_rotate(x, scale, angle)
        if self.streams != DEFAULT_STREAMS:
            x = apply_streams(x, self.streams)   # after augmentation
        return torch.tensor(x, dtype=torch.float32), torch.tensor(self.labels[i], dtype=torch.int64)


def _validate_splits(splits):
    splits = tuple(splits)
    if not splits:
        raise ValueError("splits must not be empty")
    unknown = [s for s in splits if s not in SPLITS]
    if unknown:
        raise ValueError(f"Unknown split(s) {unknown}; choose from {SPLITS}")
    if len(set(splits)) != len(splits):
        raise ValueError(f"Duplicate split in {splits}")
    return splits


def build_datasets(use_z=True, handedness="none", mirror_aug_p=0.0, seed=42,
                   splits=SPLITS, scale_aug=False, rotate_aug=False, time_jitter_aug=False,
                   **kwargs):
    """Return a tuple of datasets, one per requested split, in the order given.

    Splits that are not requested are never created. Augmentation options go
    to train only. Asserts that no participant or video appears in more than
    one of the built splits.
    """
    splits = _validate_splits(splits)
    aug = dict(scale_aug=scale_aug, rotate_aug=rotate_aug, time_jitter_aug=time_jitter_aug)
    if (mirror_aug_p > 0 or any(aug.values())) and "train" not in splits:
        raise ValueError("augmentation requires the train split")
    datasets = []
    for split in splits:
        if split == "train":
            datasets.append(TennisStrokeDataset("train", use_z, handedness, mirror_aug_p,
                                                aug_seed=seed, **aug, **kwargs))
        else:
            datasets.append(TennisStrokeDataset(split, use_z, handedness, **kwargs))
    assert_disjoint(datasets)
    return tuple(datasets)


def build_participant_datasets(train_ids, val_ids, use_z=True, handedness="none",
                               mirror_aug_p=0.0, seed=42, scale_aug=False, rotate_aug=False,
                               time_jitter_aug=False, **kwargs):
    """(train, val) datasets from explicit participant lists (e.g. CV folds).

    Same preprocessing and no-overlap check as build_datasets(). Augmentation
    applies to the train participants only. Asserts that none of the test
    players from splits.json is in either list.
    """
    owner = load_splits()
    train_ids, val_ids = list(train_ids), list(val_ids)
    test_players = sorted(p for p in set(train_ids) | set(val_ids) if owner.get(p) == "test")
    assert not test_players, f"Test players must never be used here: {test_players}"
    overlap = sorted(set(train_ids) & set(val_ids))
    assert not overlap, f"Participants in both train and val: {overlap}"
    train = TennisStrokeDataset("train", use_z, handedness, mirror_aug_p, aug_seed=seed,
                                scale_aug=scale_aug, rotate_aug=rotate_aug,
                                time_jitter_aug=time_jitter_aug, participants=train_ids, **kwargs)
    val = TennisStrokeDataset("val", use_z, handedness, participants=val_ids, **kwargs)
    assert_disjoint([train, val])
    return train, val


def _seed_worker(worker_id):
    info = torch.utils.data.get_worker_info()
    seed = torch.initial_seed() % 2**63  # differs per worker, derived from the loader generator
    info.dataset._rng.manual_seed(seed)
    np.random.seed(seed % 2**32)


def get_dataloaders(batch_size=32, seed=42, num_workers=0, splits=SPLITS, **dataset_kwargs):
    """Return a tuple of DataLoaders, one per requested split, in the order given.

    Default splits=("train", "val", "test") -> (train_loader, val_loader, test_loader).
    Splits that are not requested get no Dataset and no DataLoader.
    Train is shuffled with a seeded generator; val/test keep a fixed order.
    dataset_kwargs: use_z, handedness, mirror_aug_p, scale_aug, rotate_aug,
    time_jitter_aug, streams, cache_file, rebuild_cache.
    """
    splits = _validate_splits(splits)
    datasets = build_datasets(seed=seed, splits=splits, **dataset_kwargs)
    return _make_loaders(datasets, batch_size, seed, num_workers)


def get_dataloaders_for_participants(train_ids, val_ids, batch_size=32, seed=42, num_workers=0,
                                     **dataset_kwargs):
    """(train_loader, val_loader) from explicit participant lists (CV folds).
    Refuses test players; augmentation applies to train_ids only."""
    datasets = build_participant_datasets(train_ids, val_ids, seed=seed, **dataset_kwargs)
    return _make_loaders(datasets, batch_size, seed, num_workers)


def _make_loaders(datasets, batch_size, seed, num_workers):
    common = dict(batch_size=batch_size, num_workers=num_workers,
                  worker_init_fn=_seed_worker if num_workers > 0 else None)
    loaders = []
    for ds in datasets:
        if ds.split == "train":
            loaders.append(DataLoader(ds, shuffle=True,
                                      generator=torch.Generator().manual_seed(seed), **common))
        else:
            loaders.append(DataLoader(ds, shuffle=False, **common))
    return tuple(loaders)


# ----------------------------------------------------------------------------
# Checks
# ----------------------------------------------------------------------------

def run_checks():
    print("== cache")
    cache = load_cache()
    print(f"clips in cache: {len(cache['sequences'])}  file: {CACHE_FILE}")

    print("\n== label order vs Random Forest checkpoint")
    rf_classes = check_rf_label_order()
    print("matches RF classes_:", True)
    for i, c in enumerate(rf_classes):
        print(f"  {i:2d} {c}")

    print("\n== splits (use_z=True, handedness='none')")
    datasets = build_datasets()
    print("assert_disjoint (participants + video paths): passed")
    for ds in datasets:
        n_cls = len(np.unique(ds.labels))
        print(f"{ds.split:5s}: {len(ds):5d} clips, {len(set(ds.participant_ids)):2d} participants, {n_cls} classes")
    assert [len(d) for d in datasets] == [1347, 284, 272]
    assert [len(set(d.participant_ids)) for d in datasets] == [39, 8, 8]
    assert all(len(np.unique(d.labels)) == NUM_CLASSES for d in datasets)

    print("\n== shapes / dtypes / NaN")
    for use_z in (True, False):
        for ds in build_datasets(use_z=use_z):
            x, y = ds[0]
            print(f"use_z={use_z!s:5s} {ds.split:5s}: x {tuple(x.shape)} {x.dtype}, y {y.dtype}, "
                  f"array {ds.x.shape} {ds.x.dtype}, all finite: {bool(np.isfinite(ds.x).all())}")
            assert x.shape == (NUM_FRAMES, NUM_JOINTS, 3 if use_z else 2)
            assert x.dtype == torch.float32 and y.dtype == torch.int64
            assert np.isfinite(ds.x).all()

    print("\n== labels vs metadata.csv (independent read)")
    meta = pd.read_csv(METADATA_CSV)
    meta["key"] = meta.relative_path.str.replace("\\", "/", regex=False).str[:-4] + ".npz"
    meta = meta.set_index("key")
    rng = np.random.default_rng(0)
    for ds in datasets:
        for i in rng.choice(len(ds), 3, replace=False):
            _, y = ds[i]
            row = meta.loc[ds.video_paths[i]]
            ok = CLASS_NAMES[y.item()] == row.stroke_type and ds.participant_ids[i] == row.participant_id
            print(f"  {ds.split:5s} {ds.video_paths[i]:45s} y={y.item():2d} {CLASS_NAMES[y.item()]:24s} "
                  f"meta={row.stroke_type:24s} pid={ds.participant_ids[i]:4s} ok={ok}")
            assert ok
    all_ok = all(CLASS_NAMES[l] == meta.loc[p].stroke_type for d in datasets for l, p in zip(d.labels, d.video_paths))
    print("all 1,903 labels match metadata:", all_ok)
    assert all_ok

    print("\n== mirror(mirror(x)) == x")
    for ds in datasets:
        exact = all(np.array_equal(mirror(mirror(x)), x) for x in ds.x)
        print(f"  {ds.split:5s}: exact on all {len(ds)} clips: {exact}")
        assert exact
    full_exact = all(np.array_equal(mirror(mirror(s)), s) for s in cache["sequences"])
    once_differs = all(not np.array_equal(mirror(s), s) for s in cache["sequences"])
    print(f"  full-length cached sequences: exact {full_exact}; mirror once changes every clip: {once_differs}")
    assert full_exact and once_differs

    print("\n== handedness='per_clip'")
    pc = build_datasets(handedness="per_clip")
    rows = []
    for ds in pc:
        print(f"  {ds.split:5s}: mirrored {int(ds.mirrored_mask.sum()):4d} / {len(ds)} "
              f"({ds.mirrored_mask.mean():.1%})")
        for lbl, m in zip(ds.labels, ds.mirrored_mask):
            rows.append((ds.split, CLASS_NAMES[lbl], m))
    df = pd.DataFrame(rows, columns=["split", "stroke", "mirrored"])
    table = df.pivot_table(index="stroke", columns="split", values="mirrored", aggfunc=["sum", "count"])
    out = pd.DataFrame({s: table[("sum", s)].astype(int).astype(str) + "/" + table[("count", s)].astype(str)
                        for s in SPLITS})
    print("  mirrored / total per class:")
    print(out.to_string())
    after = [wrist_peak_speeds(s) for ds in pc for s in ds.x]
    print("  after per_clip, clips with joint-16 peak > joint-15 peak (64-frame resampled):",
          sum(r > l for l, r in after))
    by_pid = pd.Series([m for ds in pc for m in ds.mirrored_mask],
                       index=[p for ds in pc for p in ds.participant_ids]).groupby(level=0).mean()
    top = by_pid.sort_values(ascending=False).head(10)
    print("  (reporting only) participants with highest mirrored fraction:",
          {p: round(v, 2) for p, v in top.items()})

    print("\n== mirror augmentation / DataLoader reproducibility")
    try:
        TennisStrokeDataset("val", mirror_aug_p=0.5)
        print("  ERROR: val accepted mirror_aug_p")
    except ValueError as e:
        print("  val with mirror_aug_p rejected:", e)

    def first_batches(seed):
        tl, vl, _ = get_dataloaders(batch_size=16, seed=seed, mirror_aug_p=0.5)
        xb, yb = next(iter(tl))
        return xb, yb, len(tl), len(vl)

    a, b = first_batches(7), first_batches(7)
    c = first_batches(8)
    print(f"  train batches {a[2]}, val batches {a[3]}; batch x {tuple(a[0].shape)} y {tuple(a[1].shape)}")
    print("  same seed -> identical first batch:", torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]))
    print("  different seed -> different first batch:", not torch.equal(a[1], c[1]))
    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="B1 dataset: build cache and run checks")
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    build_cache(rebuild=args.rebuild_cache)
    if args.check:
        run_checks()

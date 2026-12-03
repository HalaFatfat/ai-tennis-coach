# AI Tennis Coach

**CMPS 364 — Advanced Machine Learning**

**Team:** Aya Abdallah, Maya Masri, Hala Fatfat, Abir Melhem

## Project Overview

AI Tennis Coach is a machine learning project that analyzes tennis videos to recognize different strokes and provide technique feedback. The goal is to go beyond identifying a stroke and help players understand how their movements differ from those of experienced players.

The system is designed to detect strokes in continuous videos, classify them, compare the player's body movements with expert references, and generate feedback based on measurable differences.

## Dataset

We use the **THETIS dataset**, which contains 1,980 RGB videos of 12 tennis actions performed by 55 participants (31 beginners and 24 experts).

Body landmarks are extracted using MediaPipe Pose. We also use a small collection of our own annotated tennis recordings to develop continuous stroke detection and evaluate generalization.

## Methodology

The project has four main components:

1. **Data preprocessing:** Extract and normalize body landmarks, compute movement features, and prepare training data.
2. **Stroke classification:** Train and compare Random Forest, 1D CNN, and ST-GCN models to classify tennis strokes.
3. **Technique feedback:** Analyze differences between beginners and experts, use Dynamic Time Warping (DTW) to align movements, and generate feedback.
4. **Stroke detection and integration:** Detect individual strokes in continuous videos and connect classification, feedback, and visualization into one pipeline.

### System Pipeline

```text
Tennis Video
     ↓
MediaPipe Pose
     ↓
Landmark Preprocessing
     ↓
Stroke Detection
     ↓
Stroke Classification
     ↓
Expert Comparison (DTW)
     ↓
Technique Feedback + Visualization
```

## Repository Structure

| Directory        | Description                                  |
| ---------------- | -------------------------------------------- |
| `data_pipeline/` | Data preparation and preprocessing           |
| `data/`          | Metadata, annotations, and split definitions |
| `features/`      | Movement feature extraction                  |
| `models/`        | Classification models and evaluation         |
| `analysis/`      | Expert comparisons, DTW, and feedback        |
| `detector/`      | Continuous stroke detection                  |
| `demo/`          | Final integrated pipeline                    |
| `tests/`         | Module tests                                 |
| `examples/`      | Examples of shared functions                 |
| `evaluation/`    | B6 generalization scripts                    |
| `scripts/`       | Part B experiment and final-model scripts    |
| `references/`    | Expert reference trajectories (C3)           |
| `runs/`          | Model checkpoints (from Drive; not in git)   |
| `results/`       | Figures and evaluation results               |

## Getting Started

Install the required Python libraries:

```bash
pip install -r requirements.txt
```

### Setup

For Part B, create the pinned conda environment from `environment.yml`:

```bash
conda env create -f environment.yml
conda activate tennis
```

The project code is stored on GitHub, while large datasets, extracted landmarks, and trained model checkpoints are stored in the shared Google Drive folder `AI-Tennis-Coach-Data`.

### Optional: Running the Project in Google Colab

You can work on the project locally using VS Code or use Google Colab. If you prefer Google Colab, follow these steps to access the code and shared data.

**Step 1 — Connect Google Drive**

```python
from google.colab import drive
drive.mount('/content/drive')
```

**Step 2 — Clone the GitHub repository**

```python
!git clone https://github.com/HalaFatfat/ai-tennis-coach.git
%cd ai-tennis-coach
```

The repository is private, so you must have access and authenticate with GitHub before cloning it.

**Step 3 — Install the required libraries**

```python
!pip install -r requirements.txt
```

**Step 4 — Connect to the shared dataset**

The datasets, extracted landmarks, and trained models are stored in the shared Drive folder `AI-Tennis-Coach-Data`.

Add a shortcut to this folder directly in My Drive.

The default path in `config.py` is:

```text
/content/drive/MyDrive/AI-Tennis-Coach-Data
```

If your folder is located elsewhere, specify its path before importing the project configuration:

```python
import os

os.environ["TENNIS_DATA_ROOT"] = "/your/path/AI-Tennis-Coach-Data"
```

Replace the example path with the actual location of your shared folder.

## Stroke Classification: `predict()`

```python
from models.predict import predict

result = predict(stroke, fps)                  # default: model="streams" (frozen final model)
result = predict(stroke, fps, model="cnn")     # also "stgcn", "rf"
result["stroke"], result["probability"], result["top3"]
```

`stroke` is one cleaned clip of shape (T, 23, 3) (Part A output). The default `"streams"` model is the frozen final ensemble: `runs/final/manifest.json` (tracked) lists its 6 checkpoints with their SHA-256, which predict() checks. The checkpoints are not in git; copies are on the shared Drive in `AI-Tennis-Coach-Data/checkpoints/final/`. Put them in `runs/final/` or set `TENNIS_FINAL_CHECKPOINTS` to a folder holding them and `manifest.json`. `"cnn"` and `"stgcn"` read `runs/b5/` (or `TENNIS_CHECKPOINTS`), `"rf"` reads `TENNIS_DATA_ROOT/checkpoints/random_forest.joblib`. To group the 12 classes into 6 stroke families, use `models.families` (`family_probs`, `predict_family`). Example: `python examples/example_predict.py`.

## A8: External Videos (Generalization Set)

The A8 scripts process our own tennis recordings in two environments:

- **`tennis`** (main project environment): everything except cropping, including `process_own_videos.py`.
- **`tennis-crop`** (Python 3.12 + `ultralytics`): only for `auto_crop_videos.py`. Do not install `ultralytics` in the main environment; it adds a second OpenCV package and breaks it.

**Setup (local machine)**

1. Point both environments at the local data folder (once):

   ```bash
   conda env config vars set -n tennis TENNIS_DATA_ROOT=/your/path/AI-Tennis-Coach-Data
   conda env config vars set -n tennis-crop TENNIS_DATA_ROOT=/your/path/AI-Tennis-Coach-Data
   ```

2. Copy the MediaPipe model from the shared Drive to `TENNIS_DATA_ROOT/models/pose_landmarker_lite.task`. Landmark extraction (A2 and A8) fails without it.
3. Put the clips (`.mp4`) in `TENNIS_DATA_ROOT/own_videos/raw/`.

**Run (from the repository root)**

```bash
conda run -n tennis-crop python -m data_pipeline.auto_crop_videos
conda run -n tennis python -m data_pipeline.process_own_videos
```

The first crop run downloads the YOLO weights (`yolo11n.pt`) into the current folder; the file is gitignored. To turn off Ultralytics usage reporting: `conda run -n tennis-crop yolo settings sync=False`.

**Notes**

- Cropping writes each clip at its true average frame rate, measured from the frame timestamps, because some phone videos report a wrong FPS. Clips whose FPS was corrected are printed as `FPS CORRECTED`.
- Every clip above 19 FPS is resampled to 18 FPS, so all clips fall within the THETIS range (8-19 FPS).
- Landmarks are cleaned with the unchanged A3 rule (same as THETIS).
- Outputs in `own_videos/`: `cropped/`, `resampled/`, `landmarks/`, `cleaned/` (accepted clips), `processing_report.csv`, `labels.csv` and `rename_log.csv`.

## Collaboration Rules

1. **Code:** All implementation goes in `.py` files. Notebooks should import and run these files rather than contain the main implementation. Clear notebook outputs before committing.
2. **Branches:** Do not push directly to `main`. Create a separate branch for each task (e.g., `A4-preprocess`) and open a pull request. At least one teammate must review and approve it before merging.
3. **Shared interfaces:** File formats, function signatures, and dataset splits must not be changed without informing the team.
4. **Testing:** Run the relevant tests in `tests/` before opening a pull request.

Tasks, responsibilities, and progress are tracked through GitHub Issues and the project board.

## Coordinate Convention

To be defined and documented by Person A during task A4.

## Part C — Expert Analysis & Feedback (how to run)

Run from the repo root (cleaned data in `config.CLEANED`, or in `./cleaned/` locally):

```bash
python -m analysis.player_features   # C1 → data/racket_arm.csv, results/c1_*.csv
python -m analysis.stats_tests       # C2 → results/c2_stats.csv, results/c2_selected_features.json
python -m analysis.references        # C3 → references/<stroke>.npz (DBA expert references, ~6 s)
python -m analysis.check_feedback    # C6 → results/c6_*_val.csv/json
python -m analysis.cross_validate    # CV on the 47 non-test players → results/cv/
python -m analysis.check_feedback --split test --deployed   # final version, ONCE → results/c6_*_test_final.*
python -m analysis.check_feedback_own   # C6 on our own A8 clips → results/c6_own_*
python -m pytest tests/test_feedback.py tests/test_feedback_own.py -q
python -m examples.example_feedback
```

**Main function (C5):** `analysis.feedback.give_feedback(stroke, stroke_type, fps, confidence=None, needs_mirror=None, image_size=None)`
- `stroke`: cleaned A3 landmarks of one stroke, `(T, 23, 3)`, full length (not the 64-frame version).
- `image_size`: leave it out for strokes from Part A's pipeline — A8 converts new videos to THETIS
  proportions (see the Part B report), so 640×480 is then correct. Pass `(width, height)` only for landmarks
  that skipped that conversion. A reminder warning is raised when it is omitted and fps > 24.
- `confidence`: classifier probability; below 0.5 no technique feedback is given.
- **For the demo, call `analysis.feedback.feedback_from_prediction(stroke, fps, predict(stroke, fps))`.** It checks
  Part B's confidence per stroke *family* (B's errors stay mostly inside a family, e.g. flat vs kick serve) and uses
  the most likely stroke of that family as the reference. On our 111 own clips, 76 pass the check instead of 47 with
  the 12-class probability, with the same share of correct families (75% vs 77%).
- `needs_mirror`: decide once per player with `analysis.common.detect_racket_side_multi(...)`.
- Returns `status`, `sentence`, `feedback` (flagged differences), `frame`, `reference_frame`,
  `player_pose` / `reference_pose` (23, 3) for the overlay, `dtw_distance`, `expert_distance_percentile`,
  `window_coverage` and `skipped_features` (see short clips below).
- Each feedback item has `evidence`: `"main"` (stroke passed C2's FDR test) or `"exploratory"` (fallback
  features, currently forehand flat); exploratory sentences start with "Possibly worth checking …".
- `phase` / sentences say before / around / after the *estimated* contact (contact is estimated, not observed).

**Design notes**
- Racket arm: THETIS RGB appears mirrored (46/55 players' racket arm is MediaPipe "left");
  `canonicalize()` puts the racket arm on fixed slots. A single-clip guess agrees with the per-player vote
  in 82% of clips, a 3-stroke vote in 96% (same fastest-wrist rule: consistency, not true handedness).
- Units: A2 stores normalized image coordinates (x/width, y/height). `square_units()` converts to
  equal x/y/z units, hip-centred, torso length = 1.
- Joint angles are 3D (MediaPipe z): in 2D, limbs pointing at the camera made ~30% of elbow angles < 20°.
- Swing window: 1.0 s (1.5 s for serves/smash) before and 0.6 s after peak racket speed.
  Contact = peak-speed frame; for serves/smash the highest racket-wrist point before it.
- C2 uses training players only, one median per player per stroke; two-sided Mann–Whitney U, Cliff's delta,
  Benjamini–Hochberg within each stroke (15 tests per family); selected if q < 0.05 and |delta| ≥ 0.33
  (else top-3 uncorrected, marked fallback).
- C3/C4: swings resampled to 18 fps; DTW on 2D positions of 12 key joints with a 30% Sakoe-Chiba band;
  references by DTW Barycenter Averaging over training experts.
- C5 flags a feature if robust z ≥ 2.0 vs training experts AND it deviates towards the beginner median;
  z = (value − expert median) / max(1.4826 × MAD, IQR / 1.349), from training experts' per-player medians.
- C5 resamples inputs above 24 fps to 18 fps before measuring (THETIS clips, 8–19 fps, are untouched);
  returned frame indices always refer to the input.
- References skip the 12 THETIS clips below 15 fps.
- Since the cross-validation, `give_feedback()` defaults to `spread="single"` (expert spread from single strokes);
  `spread="player"` reproduces the original method and the original C6 results exactly.
- Forehand slice, forehand volley and forehand open stance return `status="insufficient_evidence"` (no technique
  feedback) because in CV their player-level separation was below Cliff's delta 0.33. Override with
  `allow_low_evidence=True` for research only.
- `python -m analysis.cross_validate` → `results/cv/` (5-fold leave-players-out CV on the 47 non-test players,
  both spreads, ~40 s; one-sided Mann–Whitney at player level). The spread and the low-evidence strokes were
  chosen on these results; test players were then used once (`--deployed`). `--include-test` reproduces the
  earlier 55-player run (not for choosing anything).
- Short clips: features taken over the whole swing window (elbow/knee min, elbow range, shoulder max, free-hand
  height, shoulder/hip turn, forward-swing time) are skipped when less than 90% of the window is in the clip
  (`MIN_WINDOW_COVERAGE`); features at contact are still checked. Cutting THETIS validation clips to 1 s made
  26 expert clips get feedback they did not get on the full clip; with the rule, none. The rule changes no
  THETIS test result of the deployed version. Saved C6/CV results were produced without it and stay
  reproducible (`check_feedback` / `cross_validate` pass `min_window_coverage=0`).
- Own videos (`check_feedback_own`): put Drive's `own_videos/cleaned/` and `labels.csv` in `./own_videos/`
  (gitignored) or pass `--own-dir`. A8 labels only the stroke family, so the reference is the class of that
  family with the highest Part B probability (`results/b6/predictions/streams.csv`, frozen B6 run; volleys and
  smash need no choice). A "demo" column set repeats the run with B's top-1 class and confidence, as the demo
  would. Nothing is tuned on these clips. Fill in `results/c6_own_spotcheck.csv` after watching the videos.
- `check_feedback` defaults to the original method; `--spread single` writes `*_single` files; `--deployed` runs the
  final version (single spread, low-evidence strokes withheld) and writes `*_final` files; it never overwrites
  existing results without `--overwrite`.

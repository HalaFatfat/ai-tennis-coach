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
| `notebooks/`     | Colab notebooks and experiments              |
| `results/`       | Figures and evaluation results               |
| `report/`        | Project report and presentation              |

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

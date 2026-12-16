# AI Tennis Coach

CMPS 364 (Advanced Machine Learning), AUB, Fall 2026

## What this is

An AI tennis coach that recognizes tennis strokes from a player's pose (the body skeleton
MediaPipe extracts from video) and gives technique feedback by comparing the stroke with
expert players. It uses pose only: it does not see the racket or the ball.

## Task

The models are trained on the 12 stroke classes of the THETIS dataset (1,980 videos,
55 players). Some of these classes are hard to tell apart from pose alone (for example flat,
kick and slice serves), so we report results for 6 stroke families: forehand, backhand,
serve, forehand volley, backhand volley and smash. A family's probability is the sum of its
subclasses' probabilities, and the predicted family is the one with the highest sum
(`models/families.py`).

## Models

- **Random Forest** on 59 hand-crafted features (baseline).
- **1D CNN** and **ST-GCN** (a graph network over the skeleton's joints), trained on joint
  positions, 5 seeds each.
- **streams** (final model, the default in `predict()`): a 1D CNN that sees three input
  streams (joint positions, bones = each joint minus its parent, and motion = change from one
  frame to the next) combined 50/50 with an ST-GCN that sees joints and motion. Each is
  trained with 3 seeds on all 47 training players. The 6 checkpoints are frozen in
  `runs/final/`, and `runs/final/manifest.json` records their SHA-256 hashes, which
  `predict()` checks.

## Results

| Model | THETIS test, 12 classes | THETIS test, families | THETIS CV, families | External clips, families |
|---|---|---|---|---|
| Random Forest | 41.9% | 58.8% | – | 38.7% |
| 1D CNN | 66.9% | 81.6% | 85.0% | 50.5% |
| ST-GCN | 61.8% | 81.6% | 83.7% | 46.8% |
| **streams (final)** | not evaluated | not evaluated | **85.5%** | **61.3%** |

All numbers are accuracy. THETIS test: 272 clips from 8 held-out players (CNN and ST-GCN are
5-seed ensembles). THETIS CV: 5 folds split by player over the other 47 players (1,631 clips),
mean over 5 player folds. The streams model was frozen without being evaluated on the THETIS test set.
Instead it was tested once on an external set of 111 beginner and expert clips (57 beginner,
54 expert, 56 players) that we collected from YouTube, Instagram, TikTok and similar
sources. There it reached 66.7% on beginners and 55.6% on experts. Details:
`results/b5/summary.txt` and `results/b6/report.txt`; confusion matrices:
`results/b6/figures/`.

## Repository structure

    data_pipeline/  THETIS download, landmark extraction, cleaning, own-video processing (Part A)
    data/           THETIS metadata, player splits and features
    features/       hand-crafted features for the Random Forest
    models/         CNN, ST-GCN, training, evaluation, predict() and family mapping (Part B)
    runs/           model weights: final/ (the final model) and b5/ (CNN and ST-GCN ensembles)
    scripts/        scripts that produced the reported Part B results
    evaluation/     external-clip evaluation (B6) and Part D evaluation
    analysis/       expert comparison, DTW and technique feedback (Part C)
    references/     expert reference strokes used by the feedback
    detector/       continuous stroke detection (Part D, experimental)
    demo/           live webcam demo (demo/web/, coach_server.py) and an experimental video demo
    examples/       a sample stroke and short usage examples
    tests/          pytest tests
    results/        saved results and figures
    docs/           design notes

## How to run

### Setup

This repository is private; you need access to clone it.

You need conda. The environment uses Python 3.12. Run every command from the repository root.

```bash
git clone https://github.com/HalaFatfat/ai-tennis-coach.git
cd ai-tennis-coach
conda env create -f environment.yml
conda activate tennis
```

### Classify a stroke

The model weights and a sample stroke are in the repository, so this works right after
cloning:

```python
import numpy as np
from models.predict import predict
from models.dataset import CLASS_NAMES
from models.families import predict_family

clip = np.load("examples/sample_stroke.npz")
result = predict(clip["landmarks"], float(clip["fps"]))
print(result["stroke"], result["probability"])        # one of the 12 THETIS classes

probs = [result["probabilities"][c] for c in CLASS_NAMES]   # 12 probabilities in model order
print(predict_family(probs))                          # one of the 6 families
```

The sample is an expert serve from our external clips (landmarks only). A stroke is a
`(T, 23, 3)` array of cleaned MediaPipe landmarks; the input format and coordinate convention
are described at the top of `models/predict.py`. To get technique feedback, pass the
prediction to `analysis.feedback.feedback_from_prediction(stroke, fps, result)`. The Part C
design notes are in [docs/part_c_design.md](docs/part_c_design.md).

`demo/run_demo.py` runs the whole pipeline on a video, but it is experimental because it
depends on the Part D stroke detector.

### Live demo

An interactive demo for one laptop: a visitor does one swing in front of the webcam and sees
the predicted stroke, up to 3 technique tips, and their swing replayed next to the expert
average. It runs offline; the weights, the pose model and the expert references are all in
the repository.

```bash
python -m demo.coach_server        # wait for "AI Tennis Coach demo ready: http://localhost:8000"
```

Open http://localhost:8000 in Chrome and allow the camera. Then:

1. Stand 3–4 m away, side-on, until the dot turns green (head to feet in view).
2. Press **Record my swing** or **Space**; after 3 · 2 · 1, do one swing (a shadow swing works).
3. The pipeline strip (Video → Pose → Normalize → Ensemble → Stroke → Tip) lights up, then the
   results show the 6 family probabilities, up to 3 tips (click one to jump to that moment),
   the DTW-synced replay against the expert average, and gauges against the expert range.
   Below 50% confidence the visitor is asked which stroke it was; "Wrong stroke? Pick it"
   re-runs the tips for another family.
4. **Enter** goes to the next player.

Other keys: Esc starts over, ← / → step the replay. **To test without a camera**, press **U**
(or drag an `.mp4`/`.mov` onto the page) and pick a short clip with one stroke and the whole
body visible; the first 10 s are used. Options: `--port 8000`, `--device cpu|mps`.

MediaPipe prints `I0000`/`W0000` start-up lines; they are harmless. To hide them, start with
`GLOG_minloglevel=2 TF_CPP_MIN_LOG_LEVEL=3 python -m demo.coach_server`.

| Problem | Fix |
| --- | --- |
| `No module named 'cv2'` | Activate the `tennis` environment. Without conda: `uv venv --python 3.12 .venv-tennis && source .venv-tennis/bin/activate && uv pip install -r requirements-lock.txt` (the macOS system Python 3.9 is too old). |
| Camera not available | Allow the camera for `localhost` in Chrome's site settings and reload; close other apps using it. |
| Dot stays orange / "couldn't see a whole player" | Step back so head and feet fit, with even front lighting. |
| "Can't reach the demo server" | Restart `python -m demo.coach_server`. |

The page is `demo/web/`; `demo/coach_server.py` serves it on `127.0.0.1` only and
`demo/coach_engine.py` runs the pipeline (MediaPipe pose → A3 cleaning → frozen ensemble →
Part C feedback). Recordings stay in memory (last 30) and are never written to disk.

### Data

Some files are too large for the repository. Choose a data folder and point
`TENNIS_DATA_ROOT` at it (without it, `config.py` falls back to a Google Colab Drive path):

```bash
export TENNIS_DATA_ROOT=$HOME/AI-Tennis-Coach-Data
mkdir -p "$TENNIS_DATA_ROOT/checkpoints" "$TENNIS_DATA_ROOT/models" cache
```

The prepared training data (cleaned_sequences.npz) and the Random Forest model are available from the team on request.

Put them at `cache/cleaned_sequences.npz` and `$TENNIS_DATA_ROOT/checkpoints/random_forest.joblib`.
With the Random Forest in place, `python examples/example_predict.py examples/sample_stroke.npz`
compares all four models on the sample stroke.

To build the landmarks from the THETIS videos yourself instead (slow: about 1,980 videos),
download the MediaPipe pose model, then download, extract and clean:

```bash
curl -L -o "$TENNIS_DATA_ROOT/models/pose_landmarker_lite.task" https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task
python -m data_pipeline.download_thetis
python -m data_pipeline.extract_landmarks
python -m data_pipeline.clean
```

The external test clips are not distributed, because they come from social media.

### Train

```bash
python -m models.train train --model cnn1d --streams joint bone motion --seed 42 --run-name cnn1d_jbm_s42
```

This trains on the training players, picks the best epoch on the validation players, and
writes the run to `runs/b2/<run-name>/`. The final model was produced by
`scripts/final/train_final.py`, which ran `models.train` six times (2 architectures × 3 seeds)
with fixed epoch counts on all 47 training players. That script is kept as a record: it
refuses to run once `runs/final/manifest.json` exists.

## Limitations and future work

The model works from pose alone, so it cannot use the racket or the ball. That partly explains
why volleys and smashes are the hardest families on the external clips. Detecting strokes
automatically in long, continuous videos (Part D) was started, but its accuracy was too low,
so it is not part of the final contribution. Its code is kept in `detector/` and
`demo/run_demo.py` for future work.

## Team

Abir Melhem (Part A: data preparation), Hala Fatfat (Part B: stroke classification),
Maya Masri (Part C: expert analysis and feedback), Aya Abdallah (Part D: stroke detection).
CMPS 364, AUB, Fall 2026.

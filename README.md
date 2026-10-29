# AI Tennis Coach

CMPS 364 course project: recognizing tennis strokes from video and giving technique feedback by comparing a player's movement with expert players.

Team: Aya Abdallah, Maya Masri, Hala Fatfat, Abir Melhem

## How the system works

Video → MediaPipe → preprocess_full() → stroke detector → predict(stroke, fps) → give_feedback(stroke, stroke_type, fps) → pose overlay

## Who owns what

| Folder | Owner |
|---|---|
| data_pipeline/, features/ | Person A |
| models/ | Person B (random_forest.py: Person A) |
| analysis/ | Person C |
| detector/, demo/ | Person D |

## Setup in Colab

```python
from google.colab import drive
drive.mount('/content/drive')

!git clone https://github.com/<username>/ai-tennis-coach.git
%cd ai-tennis-coach
!pip install -r requirements.txt
```

The data lives in the shared Drive folder `AI-Tennis-Coach-Data`. Add a shortcut to it directly in My Drive. If your path is different, set it before importing anything:

```python
import os
os.environ["TENNIS_DATA_ROOT"] = "/your/path/AI-Tennis-Coach-Data"
```

## Rules

1. Real code goes in .py files. Notebooks only import and call it. Clear outputs before committing.
2. Nobody pushes to main. One branch per task (e.g. A4-preprocess), then a pull request with one approval.
3. File formats, function signatures and the split files don't change without telling the team.
4. Run your test in tests/ before opening a pull request.

## Coordinate convention

To be filled in by Person A in task A4.

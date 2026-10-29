import os

DATA_ROOT = os.environ.get(
    "TENNIS_DATA_ROOT",
    "/content/drive/MyDrive/AI-Tennis-Coach-Data",
)

THETIS_RAW  = os.path.join(DATA_ROOT, "thetis_raw")
LANDMARKS   = os.path.join(DATA_ROOT, "landmarks")
CLEANED     = os.path.join(DATA_ROOT, "cleaned")
PROCESSED   = os.path.join(DATA_ROOT, "processed")
OWN_VIDEOS  = os.path.join(DATA_ROOT, "own_videos")
REFERENCES  = os.path.join(DATA_ROOT, "references")
CHECKPOINTS = os.path.join(DATA_ROOT, "checkpoints")
EXPERIMENTS = os.path.join(DATA_ROOT, "experiments")

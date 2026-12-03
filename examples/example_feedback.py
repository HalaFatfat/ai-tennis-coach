# How to call give_feedback() – Person C
# Run from the repo root:  python -m examples.example_feedback

import glob

import numpy as np

from analysis.feedback import give_feedback

# 1. A cleaned stroke: (T, 23, 3) from data_pipeline/clean.py (NOT the 64-frame version)
path = sorted(glob.glob("cleaned/backhand_slice/p15_*.npz"))[0]
with np.load(path) as d:
    stroke, fps = d["landmarks"], float(d["fps"])

# 2. Call it. Pass confidence=predict(...)["probability"] from Part B, and
#    needs_mirror decided once per player with
#    analysis.common.detect_racket_side_multi([(stroke, fps), ...]).
#    Strokes from Part A's pipeline are already in THETIS proportions (A8), so
#    image_size is left out; pass the real (width, height) only for landmarks
#    that skipped that conversion.
out = give_feedback(stroke, "Backhand slice", fps, confidence=0.9)

print(out["status"])
print(out["sentence"])
for item in out["feedback"]:
    print(f"  - {item['feature']}: you {item['player_value']:.2f}, experts "
          f"{item['expert_median']:.2f} (z = {item['z']:+.1f}, {item['phase']}, {item['evidence']} evidence)")

# 3. For the overlay (D6): poses at the moment the feedback refers to
print("overlay frame in input:", out["frame"], "| reference frame:", out["reference_frame"])
print("player_pose", out["player_pose"].shape, "| reference_pose", out["reference_pose"].shape)

# Part C: expert analysis and feedback (design notes)

Moved here from the old README.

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

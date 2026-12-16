"""One-stroke coaching engine for the live demo (reuses Parts A, B and C unchanged).

frames (BGR images + timestamps) -> MediaPipe (A2) -> cleaning (A3/A8)
-> frozen stream ensemble (B) -> technique feedback + DTW expert replay (C)
"""

import threading
import uuid
from collections import OrderedDict
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from analysis import feedback as fb
from analysis.common import (J, LR_PAIRS, RACKET, OTHER, canonicalize, detect_racket_side, square_units)
from analysis.dtw_align import TARGET_FPS, align, frame_features, resample_fps
from analysis.player_features import FEATURES, technique_features
from analysis.references import load_reference
from data_pipeline.clean import JOINT_IDS, clean_landmarks
from models.predict import predict

THETIS_RATIO = 640 / 480
MIN_FRAMES = 18  # 1 s at 18 fps
EDGES = [(0, 11), (0, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (15, 17), (15, 19), (15, 21),
         (17, 19), (16, 18), (16, 20), (16, 22), (18, 20), (11, 23), (12, 24), (23, 24), (23, 25), (24, 26),
         (25, 27), (26, 28), (27, 29), (27, 31), (29, 31), (28, 30), (28, 32), (30, 32)]
EDGE_IDX = [[J[a], J[b]] for a, b in EDGES]
FEATURE_JOINTS = {  # canonical joints to highlight for each feature
    "racket_elbow_at_contact": [RACKET["elbow"]], "racket_elbow_min": [RACKET["elbow"]],
    "racket_elbow_rom": [RACKET["elbow"]], "racket_shoulder_at_contact": [RACKET["shoulder"]],
    "racket_shoulder_max": [RACKET["shoulder"]], "contact_height": [RACKET["wrist"]],
    "free_wrist_height_max": [OTHER["wrist"]], "knee_at_contact": [RACKET["knee"], OTHER["knee"]],
    "knee_min": [RACKET["knee"], OTHER["knee"]], "stance_width_at_contact": [RACKET["ankle"], OTHER["ankle"]],
    "shoulder_turn": [11, 12], "hip_turn": [23, 24], "trunk_lean_at_contact": [11, 12, 23, 24],
    "peak_swing_speed": [RACKET["wrist"]], "forward_swing_time": [RACKET["wrist"]],
}
PARTNER = {a: b for a, b in LR_PAIRS} | {b: a for a, b in LR_PAIRS}


class DemoError(ValueError):
    """Problem the visitor can fix (shown in the UI)."""


def _r(a, d=3):
    return np.round(np.asarray(a, dtype=float), d).tolist()


class CoachEngine:
    def __init__(self, pose_model, device="cpu"):
        self.pose_model = Path(pose_model)
        self.device = device
        self.sessions = OrderedDict()
        self.lock = threading.Lock()
        self.check_lock = threading.Lock()
        self._still = None  # IMAGE-mode landmarker for the live framing check

    # ---------- 0. live framing check (record screen) ----------
    def check(self, frame):
        """One small webcam frame -> is the whole body in view? (drives the UI hint only)."""
        if frame is None:
            raise DemoError("Empty frame.")
        img = mp.Image(image_format=mp.ImageFormat.SRGB,
                       data=np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        with self.check_lock:
            if self._still is None:
                opts = mp.tasks.vision.PoseLandmarkerOptions(
                    base_options=mp.tasks.BaseOptions(model_asset_path=str(self.pose_model)),
                    running_mode=mp.tasks.vision.RunningMode.IMAGE, num_poses=1)
                self._still = mp.tasks.vision.PoseLandmarker.create_from_options(opts)
            res = self._still.detect(img)
        if not res.pose_landmarks:
            return dict(person=False, ready=False, hint="Step into the frame", joints=[], edges=EDGE_IDX)
        p = res.pose_landmarks[0]
        pts = np.array([[q.x, q.y, q.visibility] for q in p], np.float32)[JOINT_IDS]

        def seen(i):
            x, y, v = pts[J[i]]
            return v >= 0.5 and -0.02 <= x <= 1.02 and -0.02 <= y <= 1.02

        head, feet = seen(0), seen(27) and seen(28)
        body = all(pts[:, 2] >= 0.3)
        ready = bool(head and feet and body)
        hint = ("Ready" if ready else
                "Step back so your feet are in view" if head and not feet else
                "Step back so your head is in view" if feet and not head else
                "Step back: head to feet in the box")
        return dict(person=True, ready=ready, hint=hint, joints=_r(pts), edges=EDGE_IDX)

    # ---------- 1. pose ----------
    def pose(self, frames, timestamps_ms):
        if len(frames) < MIN_FRAMES:
            raise DemoError("The clip is too short. Record at least 1–2 seconds around one swing.")
        t = np.asarray(timestamps_ms, dtype=float)
        t = t - t[0]
        fps = (len(t) - 1) * 1000.0 / max(t[-1], 1.0)
        if fps > 19:  # A8 rule: keep THETIS-like 8-19 fps; pick frames on an 18 fps grid
            keep = np.unique(np.searchsorted(t, np.arange(0, t[-1] + 1, 1000 / 18.0)).clip(0, len(t) - 1))
            frames, t = [frames[i] for i in keep], t[keep]
            fps = (len(t) - 1) * 1000.0 / max(t[-1], 1.0)
        h, w = frames[0].shape[:2]
        opts = mp.tasks.vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(self.pose_model)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO, num_poses=1)
        pts = np.full((len(frames), 33, 3), np.nan, np.float32)
        vis = np.zeros((len(frames), 33), np.float32)
        last = -1
        with mp.tasks.vision.PoseLandmarker.create_from_options(opts) as det:
            for i, frame in enumerate(frames):
                ts = max(int(round(t[i])), last + 1)
                last = ts
                img = mp.Image(image_format=mp.ImageFormat.SRGB,
                               data=np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
                res = det.detect_for_video(img, ts)
                if res.pose_landmarks:
                    p = res.pose_landmarks[0]
                    pts[i] = [[q.x, q.y, q.z] for q in p]
                    vis[i] = [q.visibility for q in p]
        seen = np.isfinite(pts[:, 23, 0]) & (vis[:, JOINT_IDS] >= 0.1).all(axis=1)
        if seen.mean() < 0.3:
            raise DemoError("We couldn't see a whole player. Step back so your head and feet are both in the frame.")
        # longest run of frames where the whole body is visible (A8 accepts only complete clips)
        best, run, best_end = 0, 0, 0
        for i, s in enumerate(seen):
            run = run + 1 if s else 0
            if run > best:
                best, best_end = run, i + 1
        a, b = best_end - best, best_end
        if best < MIN_FRAMES:
            raise DemoError("Your whole body was only visible for a moment. Keep head to feet in the frame for the whole swing.")
        lm = pts[a:b].copy()
        factor = (w / h) / THETIS_RATIO  # A8: match THETIS image proportions
        lm[:, :, 0] *= factor
        lm[:, :, 2] *= factor
        cleaned, coverage, missing = clean_landmarks(lm, vis[a:b])
        if cleaned is None or coverage < 0.9 or missing > 0 or not np.isfinite(cleaned).all():
            raise DemoError("The pose was too unstable to analyse. Try again with better light and your whole body in view.")
        sid = uuid.uuid4().hex[:12]
        with self.lock:
            self.sessions[sid] = dict(cleaned=cleaned, fps=float(fps))
            while len(self.sessions) > 30:
                self.sessions.popitem(last=False)
        overlay = np.concatenate([pts[:, JOINT_IDS, :2], vis[:, JOINT_IDS, None]], axis=2)
        return dict(session=sid, fps=round(fps, 2), frames=len(frames), used=[int(a), int(b)],
                    timestamps_ms=_r(t, 1), overlay=_r(np.nan_to_num(overlay, nan=-1)), edges=EDGE_IDX)

    def _get(self, sid):
        if sid not in self.sessions:
            raise DemoError("This recording has expired. Please record again.")
        return self.sessions[sid]

    # ---------- 2. classify ----------
    def classify(self, sid):
        s = self._get(sid)
        with self.lock:
            pred = predict(s["cleaned"], s["fps"], model="streams", device=self.device)
        probs = pred["probabilities"]
        fam = {f: float(sum(probs[c] for c in cls)) for f, cls in fb.FAMILY_CLASSES.items()}
        family = max(fam, key=fam.get)
        s.update(probs=probs, family_probs=fam)
        return dict(family=family, confidence=fam[family], confident=fam[family] >= fb.MIN_CONFIDENCE,
                    families=sorted(({"family": f, "probability": p} for f, p in fam.items()),
                                    key=lambda x: -x["probability"]),
                    classes=sorted(({"stroke": c, "probability": p} for c, p in probs.items()),
                                   key=lambda x: -x["probability"])[:5])

    # ---------- 3. coach ----------
    def coach(self, sid, family):
        s = self._get(sid)
        if family not in fb.FAMILY_CLASSES:
            raise DemoError(f"Unknown stroke family: {family}")
        probs = s.get("probs") or {}
        stroke = max(fb.FAMILY_CLASSES[family], key=lambda c: probs.get(c, 0.0))
        cleaned, fps = s["cleaned"], s["fps"]
        seq = square_units(cleaned)
        needs_mirror = detect_racket_side(seq, fps) == "other_slot"
        out = fb.give_feedback(cleaned, stroke, fps, needs_mirror=needs_mirror)

        canon = canonicalize(seq, fps, needs_mirror)
        values, (start, contact, end) = technique_features(canon, fps, stroke)
        stats = fb._expert_stats()[stroke]
        low = stroke in fb.LOW_EVIDENCE_STROKES
        skipped = set(out.get("skipped_features") or [])
        measures = []
        for f in ([] if low else fb._selected().get(stroke, [])):
            st = stats[f]
            z = (values[f] - st["expert_median"]) / st["scale_single"]
            towards = np.sign(values[f] - st["expert_median"]) == np.sign(st["beginner_median"] - st["expert_median"])
            measures.append(dict(
                feature=f, label=FEATURES[f][0], unit=FEATURES[f][1], value=float(values[f]),
                expert=st["expert_median"], beginner=st["beginner_median"],
                band=[st["expert_median"] - 2 * st["scale_single"], st["expert_median"] + 2 * st["scale_single"]],
                z=float(z), skipped=f in skipped, flagged=bool(f not in skipped and abs(z) >= fb.Z_THRESHOLD and towards),
                joints=self._joints(f, needs_mirror)))

        ref = load_reference(stroke)
        swing = resample_fps(canon[start:end], fps)
        al = align(frame_features(swing), frame_features(ref["mean_pose"]))
        to_ref = []
        for i in range(len(seq)):
            k = min(len(swing) - 1, max(0, int(round((i - start) * TARGET_FPS / fps))))
            to_ref.append(int(al["to_ref"][k]))
        ref_pose = ref["mean_pose"]
        if needs_mirror:
            from analysis.common import mirror
            ref_pose = mirror(ref_pose)
        items = [dict(feature=x["feature"], sentence=x["sentence"], z=x["z"], phase=x["phase"], frame=x["frame"],
                      joints=self._joints(x["feature"], needs_mirror)) for x in out["feedback"]]
        return dict(
            stroke=stroke, family=family, status=out["status"], sentence=out["sentence"], items=items,
            measures=measures, exploratory=fb._sources().get(stroke) != "fdr",
            percentile=out.get("expert_distance_percentile"), window=[int(start), int(contact), int(end)],
            focus_frame=out.get("frame"), player=_r(seq[:, :, :2]), expert=_r(ref_pose[:, :, :2]), to_ref=to_ref,
            expert_contact=int(ref["contact"]), n_experts=int(ref["n_players"]), edges=EDGE_IDX)

    @staticmethod
    def _joints(feature, needs_mirror):
        ids = FEATURE_JOINTS.get(feature, [])
        return [J[PARTNER.get(i, i) if needs_mirror else i] for i in ids]

    def reference(self, stroke):
        ref = load_reference(stroke)
        return dict(stroke=stroke, expert=_r(ref["mean_pose"][:, :, :2]), edges=EDGE_IDX,
                    n_experts=int(ref["n_players"]))

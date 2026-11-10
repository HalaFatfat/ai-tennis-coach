# Records give_feedback() output for every train + validation clip, so a code
# change can be checked for identical results. Test clips are deliberately NOT
# re-run (the test set was used once; protocol unchanged).
import json, sys
import numpy as np
import pandas as pd
from analysis.common import load_index
from analysis.feedback import give_feedback

out_path = sys.argv[1]
idx = load_index()
arms = pd.read_csv("data/racket_arm.csv").set_index("participant_id")["needs_mirror"].to_dict()
rec = {}
for _, r in idx[idx["split"].isin(["train", "val"])].iterrows():
    with np.load(r["path"]) as d:
        seq, fps = d["landmarks"], float(d["fps"])
    for mode, nm in (("known", arms[r["participant_id"]]), ("auto", None)):
        o = give_feedback(seq, r["stroke_type"], fps, needs_mirror=nm, spread="player", allow_low_evidence=True)
        rec[f"{r['npz']}|{mode}"] = {
            "status": o["status"], "sentence": o["sentence"], "frame": o["frame"],
            "reference_frame": o["reference_frame"], "contact_frame": o["contact_frame"],
            "dtw_distance": round(o["dtw_distance"], 10),
            "flags": [(x["feature"], round(x["z"], 10), x["frame"]) for x in o["feedback"]],
            "player_pose": np.round(o["player_pose"], 6).tolist(),
            "reference_pose": np.round(o["reference_pose"], 6).tolist(),
        }
json.dump(rec, open(out_path, "w"))
print("recorded", len(rec), "outputs ->", out_path)

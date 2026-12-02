# scripts/

Verbatim copies of the git-ignored helper scripts that produced reported results. They were
run from `runs/<subfolder>/`; the copies keep the same depth, so `Path(__file__).parents[2]`
is still the repo root. Run with the `tennis` env, `TENNIS_DATA_ROOT` set.

| script | originally run as | produced |
|---|---|---|
| `streams/report_cnn.py` | `runs/streams/report_cnn.py` | `results/streams/cnn1d_*` |
| `streams/report_model.py` | `runs/streams/report_model.py stgcn` | `results/streams/stgcn_*` |
| `ensemble/ensemble_cv.py` | `runs/ensemble/ensemble_cv.py` | `results/ensemble/` (rule: `decision_rule.json`, written first) |
| `families/family_analysis.py` | `runs/families/family_analysis.py` | `results/families/` |
| `final/train_final.py` | `runs/final/train_final.py` | the 6 frozen checkpoints in `runs/final/` and `runs/final/manifest.json` |
| `final/verify_predict.py` | `runs/final/verify_predict.py before` / `after` | verification of `predict(model="streams")` |

All use saved validation (CV) outputs or training data only. The one exception is
`families/family_analysis.py`, which reads the existing B5 test predictions
(`results/b5/predictions.npz`) for analysis; no model is run on test data.
`final/train_final.py` refuses to run once `runs/final/manifest.json` exists (the final model is frozen).

`results/families/family_mapping.json` uses 5 families (the two volleys merged into `volley`) and belongs
only to that CV / THETIS family analysis. The mapping used for B6 and the demo is `models/families.py`
(6 families: forehand, backhand, serve, forehand_volley, backhand_volley, smash); family scores from the
two mappings are not comparable.

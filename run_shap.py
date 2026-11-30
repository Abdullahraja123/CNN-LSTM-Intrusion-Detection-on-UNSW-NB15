"""SHAP explanations: GradientExplainer on the hybrid CNN+LSTM, TreeExplainer on XGBoost (official split, multi-class, seed 42).

usage: python run_shap.py [none|classweight|smote|focal]   (needs results/hybrid_multi_<method>.keras and results/xgb_multi.json)
"""
import sys, os, json
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
import shap
from common import make_splits, CLASSES

method = sys.argv[1] if len(sys.argv) > 1 else "none"
Xtr, ytr, Xva, yva, Xte, yte, cols = make_splits("official", "multi", 42)
rng = np.random.default_rng(0)
bg = Xtr[rng.choice(len(Xtr), 300, replace=False)]
# explain a class-stratified sample of test rows so rare attacks are represented
idx = np.concatenate([rng.choice(np.where(yte == c)[0], min(40, (yte == c).sum()), replace=False)
                      for c in range(len(CLASSES))])
Xs, ys = Xte[idx], yte[idx]
out = {"features": cols, "classes": CLASSES}

import tensorflow as tf
tf.config.threading.set_intra_op_parallelism_threads(1)
model = tf.keras.models.load_model(f"results/hybrid_multi_{method}.keras", compile=False)
ex = shap.GradientExplainer(model, bg[..., None])
sv = np.array(ex.shap_values(Xs[..., None], nsamples=100))
# normalise to (samples, features, classes)
if sv.ndim == 4 and sv.shape[-1] == len(CLASSES):      # (n, f, 1, c)
    sv = sv[:, :, 0, :]
elif sv.ndim == 4:                                       # (c, n, f, 1)
    sv = np.transpose(sv[..., 0], (1, 2, 0))
out["hybrid_global"] = np.abs(sv).mean(axis=(0, 2)).tolist()
out["hybrid_per_class"] = {CLASSES[c]: np.abs(sv[ys == c, :, c]).mean(0).tolist() for c in range(len(CLASSES))}

import xgboost as xgb
clf = xgb.XGBClassifier(); clf.load_model("results/xgb_multi.json")
tv = np.array(shap.TreeExplainer(clf).shap_values(Xs))
if tv.shape[0] == len(CLASSES):
    tv = np.transpose(tv, (1, 2, 0))
out["xgb_global"] = np.abs(tv).mean(axis=(0, 2)).tolist()
json.dump(out, open(f"results/shap_{method}.json", "w"))
top = np.argsort(out["hybrid_global"])[::-1][:10]
print("hybrid top10:", [cols[i] for i in top])
top = np.argsort(out["xgb_global"])[::-1][:10]
print("xgb top10:", [cols[i] for i in top])

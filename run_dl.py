"""Train one deep model configuration and append its metrics to results/results.jsonl.

usage: python run_dl.py ARCH TASK SPLIT METHOD SEED [EPOCHS]
  ARCH   cnn | lstm | hybrid
  TASK   binary | multi
  SPLIT  official | random
  METHOD none | classweight | smote | focal
"""
import sys, os, time, json
import numpy as np
from common import make_splits, set_seed, build, evaluate, CLASSES

arch, task, split, method, seed = sys.argv[1:6]
seed = int(seed)
epochs = int(sys.argv[6]) if len(sys.argv) > 6 else 15
os.makedirs("results", exist_ok=True)

import tensorflow as tf
_t = int(os.environ.get("TF_THREADS", "2"))
tf.config.threading.set_inter_op_parallelism_threads(_t)
tf.config.threading.set_intra_op_parallelism_threads(_t)

Xtr, ytr, Xva, yva, Xte, yte, cols = make_splits(split, task, seed)
n_out = 2 if task == "binary" else len(CLASSES)

class_weight = None
if method == "smote":
    from imblearn.over_sampling import SMOTE
    counts = np.bincount(ytr, minlength=n_out)
    target = {c: max(int(n), 10000) for c, n in enumerate(counts) if n < 10000}  # raise rare classes to 10k
    Xtr, ytr = SMOTE(sampling_strategy=target, random_state=seed, k_neighbors=5).fit_resample(Xtr, ytr)
elif method == "classweight":
    counts = np.bincount(ytr, minlength=n_out)
    w = len(ytr) / (n_out * counts)            # sklearn "balanced" weights
    class_weight = {i: float(v) for i, v in enumerate(w)}

set_seed(seed)
model = build(arch, Xtr.shape[1], n_out)
if method == "focal":
    loss = tf.keras.losses.CategoricalFocalCrossentropy(gamma=2.0)
    Ytr, Yva = tf.one_hot(ytr, n_out), tf.one_hot(yva, n_out)
else:
    loss = "sparse_categorical_crossentropy"
    Ytr, Yva = ytr, yva
model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss=loss, metrics=["accuracy"])
es = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)

t0 = time.time()
hist = model.fit(Xtr[..., None], Ytr, validation_data=(Xva[..., None], Yva), epochs=epochs,
                 batch_size=512, class_weight=class_weight, callbacks=[es], verbose=2, shuffle=True)
train_time = time.time() - t0

t0 = time.time()
proba = model.predict(Xte[..., None], batch_size=4096, verbose=0)
infer_ms = (time.time() - t0) / len(Xte) * 1000

r = evaluate(yte, proba, task, n_out)
r.update(dict(arch=arch, task=task, split=split, method=method, seed=seed,
              epochs_run=len(hist.history["loss"]), train_time_s=train_time,
              infer_ms_per_sample=infer_ms, n_train=int(len(ytr)), n_features=int(Xtr.shape[1]),
              params=int(model.count_params()),
              val_acc_curve=[float(v) for v in hist.history["val_accuracy"]]))
with open("results/results.jsonl", "a") as f:
    f.write(json.dumps(r) + "\n")
if arch == "hybrid" and split == "official" and task == "multi" and seed == 42:
    model.save(f"results/hybrid_multi_{method}.keras")
print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()
                  if k not in ("confusion", "val_acc_curve")}))

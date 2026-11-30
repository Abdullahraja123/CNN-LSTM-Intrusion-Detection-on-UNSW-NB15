"""XGBoost reference model (official and random split, binary and multi-class, 3 seeds) + EDA counts."""
import json, time, os
import numpy as np
import xgboost as xgb
from common import make_splits, evaluate, CLASSES, load_raw

os.makedirs("results", exist_ok=True)
tr, te = load_raw()
json.dump({"train": tr["attack_cat"].value_counts().to_dict(),
           "test": te["attack_cat"].value_counts().to_dict(),
           "train_label": tr["label"].value_counts().to_dict(),
           "test_label": te["label"].value_counts().to_dict(),
           "dup_feature_rows_train": int(tr.drop(columns=["id", "attack_cat", "label"]).duplicated().sum()),
           "test_rows_identical_to_a_train_row": int(te.drop(columns=["id"]).merge(
               tr.drop(columns=["id"]).drop_duplicates(), how="inner").shape[0])},
          open("results/eda.json", "w"), indent=1)

for split in ["official", "random"]:
    for task in ["multi", "binary"]:
        for seed in [42, 7, 123]:
            Xtr, ytr, Xva, yva, Xte, yte, cols = make_splits(split, task, seed)
            n_out = 2 if task == "binary" else len(CLASSES)
            clf = xgb.XGBClassifier(n_estimators=400, max_depth=8, learning_rate=0.1, subsample=0.9,
                                    colsample_bytree=0.9, tree_method="hist", n_jobs=1, random_state=seed,
                                    early_stopping_rounds=20, eval_metric="mlogloss" if n_out > 2 else "logloss")
            t0 = time.time()
            clf.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
            tt = time.time() - t0
            t0 = time.time(); proba = clf.predict_proba(Xte); inf = (time.time() - t0) / len(Xte) * 1000
            r = evaluate(yte, proba, task, n_out)
            r.update(dict(arch="xgboost", task=task, split=split, method="none", seed=seed,
                          train_time_s=tt, infer_ms_per_sample=inf, n_features=len(cols)))
            with open("results/results.jsonl", "a") as f:
                f.write(json.dumps(r) + "\n")
            print(split, task, seed, round(r["accuracy"], 4), round(r["macro_f1"], 4), flush=True)
            if split == "official" and task == "multi" and seed == 42:
                clf.save_model("results/xgb_multi.json")
                json.dump(cols, open("results/feature_names.json", "w"))

"""Share of training records (per class) whose full feature vector also occurs with a DIFFERENT attack label.
Writes results/label_conflict.json (used by make_report.py)."""
import os, json
import pandas as pd

DATA = os.environ.get("UNSW_DATA", "data")
tr = pd.read_csv(os.path.join(DATA, "train.csv"))
tr["attack_cat"] = tr["attack_cat"].str.strip()
feats = [c for c in tr.columns if c not in ("id", "attack_cat", "label")]
tr["key"] = tr[feats].astype(str).agg("|".join, axis=1)
labels_per_key = tr.groupby("key")["attack_cat"].nunique()
conflicting = set(labels_per_key[labels_per_key > 1].index)
out = {c: round(100 * g["key"].isin(conflicting).mean(), 1) for c, g in tr.groupby("attack_cat")}
os.makedirs("results", exist_ok=True)
json.dump(out, open("results/label_conflict.json", "w"), indent=1)
print(out)
print("all rows in conflicting groups: %.1f%%" % (100 * tr["key"].isin(conflicting).mean()))

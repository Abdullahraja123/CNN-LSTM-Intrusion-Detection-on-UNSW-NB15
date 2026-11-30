"""Shared data preparation, models and evaluation for the UNSW-NB15 CNN/LSTM/CNN+LSTM study."""
import os, time, json, random
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                             confusion_matrix, roc_auc_score)

DATA = os.environ.get("UNSW_DATA", "data")
CLASSES = ["Normal", "Generic", "Exploits", "Fuzzers", "DoS", "Reconnaissance",
           "Analysis", "Backdoor", "Shellcode", "Worms"]
CAT_COLS = ["proto", "service", "state"]
TOP_K = {"proto": 5, "service": 13, "state": 6}   # rare categories grouped into "other"


def load_raw():
    tr = pd.read_csv(os.path.join(DATA, "train.csv"))
    te = pd.read_csv(os.path.join(DATA, "test.csv"))
    for d in (tr, te):
        d["attack_cat"] = d["attack_cat"].str.strip()
    return tr, te


class Prep:
    """Fit on training rows only: top-k one-hot for categoricals + min-max scaling."""
    def fit(self, df):
        self.keep = {c: df[c].value_counts().index[:TOP_K[c]].tolist() for c in CAT_COLS}
        X = self._encode(df)
        self.columns = X.columns
        self.scaler = MinMaxScaler().fit(X.values.astype(np.float32))
        return self

    def _encode(self, df):
        d = df.drop(columns=["id", "attack_cat", "label"]).copy()
        for c in CAT_COLS:
            d[c] = np.where(d[c].isin(self.keep[c]), d[c], "other")
        d = pd.get_dummies(d, columns=CAT_COLS, dtype=np.float32)
        if hasattr(self, "columns"):
            d = d.reindex(columns=self.columns, fill_value=0.0)
        return d

    def transform(self, df):
        X = self.scaler.transform(self._encode(df).values.astype(np.float32))
        return np.clip(X, 0.0, 1.0).astype(np.float32)


def targets(df, task):
    if task == "binary":
        return df["label"].values.astype(np.int64)
    return df["attack_cat"].map({c: i for i, c in enumerate(CLASSES)}).values.astype(np.int64)


def make_splits(split, task, seed):
    """split='official': official train (80/20 stratified train/val) + official test.
       split='random'  : merge both files, stratified 60/20/20 random train/val/test."""
    tr, te = load_raw()
    if split == "official":
        fit_df, val_df = train_test_split(tr, test_size=0.2, stratify=tr["attack_cat"], random_state=seed)
        test_df = te
    else:
        full = pd.concat([tr, te], ignore_index=True)
        rest, test_df = train_test_split(full, test_size=0.2, stratify=full["attack_cat"], random_state=seed)
        fit_df, val_df = train_test_split(rest, test_size=0.25, stratify=rest["attack_cat"], random_state=seed)
    p = Prep().fit(fit_df)
    return (p.transform(fit_df), targets(fit_df, task), p.transform(val_df), targets(val_df, task),
            p.transform(test_df), targets(test_df, task), list(p.columns))


def set_seed(seed):
    import tensorflow as tf
    random.seed(seed); np.random.seed(seed); tf.random.set_seed(seed)


def build(arch, n_feat, n_out):
    import tensorflow as tf
    from tensorflow.keras import layers, models
    inp = layers.Input(shape=(n_feat, 1))
    if arch == "cnn":
        x = layers.Conv1D(64, 3, padding="same", activation="relu")(inp)
        x = layers.MaxPooling1D(2)(x)
        x = layers.Conv1D(128, 3, padding="same", activation="relu")(x)
        x = layers.MaxPooling1D(2)(x)
        x = layers.Flatten()(x)
    elif arch == "lstm":
        x = layers.LSTM(64, return_sequences=True)(inp)
        x = layers.LSTM(64)(x)
    elif arch == "hybrid":
        x = layers.Conv1D(64, 3, padding="same", activation="relu")(inp)
        x = layers.MaxPooling1D(2)(x)
        x = layers.Conv1D(128, 3, padding="same", activation="relu")(x)
        x = layers.MaxPooling1D(2)(x)
        x = layers.LSTM(64)(x)
    else:
        raise ValueError(arch)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(n_out, activation="softmax")(x)
    return models.Model(inp, out)


def evaluate(y_true, proba, task, n_classes):
    y_pred = proba.argmax(1)
    labels = list(range(n_classes))
    r = {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", labels=labels, zero_division=0),
        "macro_precision": precision_score(y_true, y_pred, average="macro", labels=labels, zero_division=0),
        "macro_recall": recall_score(y_true, y_pred, average="macro", labels=labels, zero_division=0),
        "per_class_recall": recall_score(y_true, y_pred, average=None, labels=labels, zero_division=0).tolist(),
        "confusion": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }
    normal = y_true == 0                    # class 0 is Normal in both tasks
    r["fpr"] = float((y_pred[normal] != 0).mean())   # benign traffic flagged as an attack
    if task == "binary":
        r["roc_auc"] = roc_auc_score(y_true, proba[:, 1])
    return r

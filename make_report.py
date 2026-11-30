"""Aggregate results/results.jsonl -> LaTeX macros/tables + figures for the paper (written to report/).
Every number in the paper comes from here. Needs results.jsonl, eda.json, label_conflict.json and a shap_*.json."""
import json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import CLASSES

OUT = os.environ.get("REPORT_OUT", "report")
os.makedirs(f"{OUT}/fig", exist_ok=True)
rows = [json.loads(l) for l in open("results/results.jsonl")]
df = pd.DataFrame(rows)
eda = json.load(open("results/eda.json"))
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.bbox": "tight", "savefig.dpi": 300})
NAMES = {"cnn": "CNN", "lstm": "LSTM", "hybrid": "CNN+LSTM", "xgboost": "XGBoost"}
MNAMES = {"none": "Baseline", "classweight": "Class weights", "smote": "SMOTE", "focal": "Focal loss"}
MTAG = {"none": "Base", "classweight": "Cw", "smote": "Smote", "focal": "Focal"}


def sel(**kw):
    d = df
    for k, v in kw.items():
        d = d[d[k] == v]
    return d


def ms(d, col, pct=True):
    v = d[col].values * (100 if pct else 1)
    if len(v) == 0:
        return "--"
    f = "{:.2f}" if pct else "{:.3f}"
    return (f + r"$\pm$" + f).format(v.mean(), v.std(ddof=0)) if len(v) > 1 else f.format(v.mean())


macros = []
def M(name, val):
    macros.append(f"\\newcommand{{\\{name}}}{{{val}}}")

# ---------- EDA ----------
M("nTrain", f"{sum(eda['train'].values()):,}".replace(",", "{,}"))
M("nTest", f"{sum(eda['test'].values()):,}".replace(",", "{,}"))
M("dupTrain", f"{eda['dup_feature_rows_train']:,}".replace(",", "{,}"))
M("dupTrainPct", f"{100*eda['dup_feature_rows_train']/sum(eda['train'].values()):.1f}")
M("testInTrain", f"{eda['test_rows_identical_to_a_train_row']:,}".replace(",", "{,}"))
nfeat = int(df["n_features"].dropna().iloc[0])
M("nFeat", nfeat)
with open(f"{OUT}/tab_classes.tex", "w") as f:
    f.write("\\begin{tabular}{lrrr}\n\\toprule\nClass & Train & Test & Train \\% \\\\\n\\midrule\n")
    tot = sum(eda["train"].values())
    for c in CLASSES:
        f.write(f"{c} & {eda['train'][c]:,} & {eda['test'][c]:,} & {100*eda['train'][c]/tot:.2f} \\\\\n")
    f.write(f"\\midrule\nTotal & {tot:,} & {sum(eda['test'].values()):,} & 100 \\\\\n\\bottomrule\n\\end{{tabular}}\n")

fig, ax = plt.subplots(figsize=(3.4, 1.9))
x = np.arange(len(CLASSES))
ax.bar(x - 0.2, [eda["train"][c] for c in CLASSES], 0.4, label="Train", color="#3b6ea5")
ax.bar(x + 0.2, [eda["test"][c] for c in CLASSES], 0.4, label="Test", color="#e39b3b")
ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels(CLASSES, rotation=40, ha="right")
ax.set_ylabel("Records (log scale)"); ax.legend(frameon=False)
fig.savefig(f"{OUT}/fig/class_dist.pdf"); plt.close(fig)

# ---------- reproduction / split table ----------
with open(f"{OUT}/tab_repro.tex", "w") as f:
    f.write("\\begin{tabular}{llcc}\n\\toprule\nSource & Split & Binary acc. (\\%) & Multi acc. (\\%) \\\\\n\\midrule\n")
    f.write("Altunay \\& Albayrak \\cite{altunay2023} & as reported & 93.21 & 92.90 \\\\\n")
    for sp, lab in [("random", "random 60/20/20"), ("official", "official")]:
        for a in ["hybrid", "xgboost"]:
            f.write(f"Ours, {NAMES[a]} & {lab} & {ms(sel(arch=a,split=sp,task='binary',method='none'),'accuracy')} & "
                    f"{ms(sel(arch=a,split=sp,task='multi',method='none'),'accuracy')} \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")
for a in ["hybrid", "xgboost"]:
    for t in ["binary", "multi"]:
        o = sel(arch=a, split="official", task=t, method="none")["accuracy"].mean() * 100
        r = sel(arch=a, split="random", task=t, method="none")["accuracy"].mean() * 100
        tag = ("Hyb" if a == "hybrid" else "Xgb") + ("Bin" if t == "binary" else "Multi")
        M(f"acc{tag}Off", f"{o:.2f}"); M(f"acc{tag}Rand", f"{r:.2f}"); M(f"gap{tag}", f"{r-o:.2f}")
        M(f"mf{tag}Off", f"{sel(arch=a, split='official', task=t, method='none')['macro_f1'].mean():.3f}")
        M(f"mf{tag}Rand", f"{sel(arch=a, split='random', task=t, method='none')['macro_f1'].mean():.3f}")

# ---------- model comparison (official split) ----------
with open(f"{OUT}/tab_models.tex", "w") as f:
    f.write("\\begin{tabular}{llcccc}\n\\toprule\nTask & Model & Acc. (\\%) & Macro-F1 & FPR (\\%) & Train (s) \\\\\n\\midrule\n")
    for t, tl in [("binary", "Binary"), ("multi", "Multi")]:
        for i, a in enumerate(["cnn", "lstm", "hybrid", "xgboost"]):
            d = sel(arch=a, split="official", task=t, method="none")
            if len(d) == 0:
                continue
            f.write(f"{tl if i==0 else ''} & {NAMES[a]} & {ms(d,'accuracy')} & {ms(d,'macro_f1',False)} & "
                    f"{ms(d,'fpr')} & {d['train_time_s'].mean():.0f} \\\\\n")
        if t == "binary":
            f.write("\\midrule\n")
    f.write("\\bottomrule\n\\end{tabular}\n")
for a in ["cnn", "lstm", "hybrid", "xgboost"]:
    for t in ["binary", "multi"]:
        d = sel(arch=a, split="official", task=t, method="none")
        if len(d):
            tag = NAMES[a].replace("+", "").replace("XGBoost", "Xgb").replace("CNNLSTM", "Hyb") + ("Bin" if t == "binary" else "Multi")
            M(f"auc{tag}", f"{d['roc_auc'].mean():.3f}" if t == "binary" else "--")
            M(f"params{tag}", f"{int(d['params'].iloc[0]):,}".replace(",", "{,}") if "params" in d and d['params'].notna().any() else "--")
            M(f"inf{tag}", f"{d['infer_ms_per_sample'].mean()*1000:.1f}")
            M(f"macc{tag}", f"{d['accuracy'].mean()*100:.2f}")
            M(f"mmf{tag}", f"{d['macro_f1'].mean():.3f}")
            M(f"mfpr{tag}", f"{d['fpr'].mean()*100:.2f}")
            M(f"mtime{tag}", f"{d['train_time_s'].mean():.0f}")

# ---------- imbalance study (hybrid, official, multi) ----------
meths = [m for m in ["none", "classweight", "smote", "focal"] if len(sel(arch="hybrid", split="official", task="multi", method=m))]
with open(f"{OUT}/tab_imb.tex", "w") as f:
    f.write("\\begin{tabular}{lcccc}\n\\toprule\nMethod & Acc. (\\%) & Macro-F1 & Macro-Rec. & FPR (\\%) \\\\\n\\midrule\n")
    for m in meths:
        d = sel(arch="hybrid", split="official", task="multi", method=m)
        f.write(f"{MNAMES[m]} & {ms(d,'accuracy')} & {ms(d,'macro_f1',False)} & {ms(d,'macro_recall',False)} & {ms(d,'fpr')} \\\\\n")
    d = sel(arch="xgboost", split="official", task="multi")
    f.write(f"\\midrule\nXGBoost (ref.) & {ms(d,'accuracy')} & {ms(d,'macro_f1',False)} & {ms(d,'macro_recall',False)} & {ms(d,'fpr')} \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")
with open(f"{OUT}/tab_perclass.tex", "w") as f:
    f.write("\\begin{tabular}{l" + "c" * len(meths) + "}\n\\toprule\nClass & " + " & ".join(MNAMES[m] for m in meths) + " \\\\\n\\midrule\n")
    pcs = {m: np.array(sel(arch="hybrid", split="official", task="multi", method=m)["per_class_recall"].tolist()) for m in meths}
    for i, c in enumerate(CLASSES):
        vals = [pcs[m][:, i].mean() * 100 for m in meths]
        best = int(np.argmax(vals))
        cells = [(f"\\textbf{{{v:.1f}}}" if j == best else f"{v:.1f}") for j, v in enumerate(vals)]
        f.write(f"{c} & " + " & ".join(cells) + " \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")
for m in meths:
    d = sel(arch="hybrid", split="official", task="multi", method=m)
    tag = MTAG[m]
    M(f"acc{tag}", f"{d['accuracy'].mean()*100:.2f}")
    M(f"mf{tag}", f"{d['macro_f1'].mean():.3f}")
    M(f"mr{tag}", f"{d['macro_recall'].mean():.3f}")
    M(f"fpr{tag}", f"{d['fpr'].mean()*100:.2f}")
    pc = np.array(d["per_class_recall"].tolist()).mean(0) * 100
    for i, c in enumerate(CLASSES):
        M(f"rec{tag}{c.replace('Reconnaissance','Recon')}", f"{pc[i]:.1f}")
    rare = [CLASSES.index(c) for c in ["Analysis", "Backdoor", "Shellcode", "Worms"]]
    M(f"rare{tag}", f"{pc[rare].mean():.1f}")
    M(f"time{tag}", f"{d['train_time_s'].mean():.0f}")

# per-class recall figure
fig, ax = plt.subplots(figsize=(3.4, 2.0))
w = 0.8 / len(meths); cols = ["#9aa5b1", "#3b6ea5", "#e39b3b", "#5a9e6f"]
for j, m in enumerate(meths):
    pc = np.array(sel(arch="hybrid", split="official", task="multi", method=m)["per_class_recall"].tolist())
    ax.bar(x + (j - (len(meths) - 1) / 2) * w, pc.mean(0) * 100, w, yerr=pc.std(0) * 100, capsize=1,
           error_kw={"elinewidth": 0.5}, label=MNAMES[m], color=cols[j])
ax.set_xticks(x); ax.set_xticklabels(CLASSES, rotation=40, ha="right"); ax.set_ylabel("Recall (%)")
ax.set_ylim(0, 105); ax.legend(frameon=False, ncol=4, fontsize=6.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), handlelength=1.2, columnspacing=0.8)
fig.savefig(f"{OUT}/fig/perclass.pdf"); plt.close(fig)

# confusion matrices: baseline vs best method (seed 42)
best_m = max([m for m in meths if m != "none"] or ["none"],
             key=lambda m: sel(arch="hybrid", split="official", task="multi", method=m)["macro_f1"].mean())
M("bestMethod", MNAMES[best_m])
M("bestTag", MTAG[best_m])
fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.0))
short = ["Nor", "Gen", "Exp", "Fuz", "DoS", "Rec", "Ana", "Bkd", "Shc", "Wrm"]
for ax, m in zip(axs, ["none", best_m]):
    cm = np.array(sel(arch="hybrid", split="official", task="multi", method=m, seed=42)["confusion"].iloc[0], float)
    cmn = cm / cm.sum(1, keepdims=True)
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(10):
        for j in range(10):
            if cmn[i, j] >= 0.01:
                ax.text(j, i, f"{cmn[i,j]*100:.0f}", ha="center", va="center", fontsize=5.5,
                        color="white" if cmn[i, j] > 0.6 else "black")
    ax.set_xticks(range(10)); ax.set_yticks(range(10)); ax.set_xticklabels(short, fontsize=6); ax.set_yticklabels(short, fontsize=6)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(f"CNN+LSTM, {MNAMES[m]}", fontsize=8)
fig.colorbar(im, ax=axs, fraction=0.02, pad=0.02, label="Share of true class")
fig.savefig(f"{OUT}/fig/confusion.pdf"); plt.close(fig)

# SHAP figure
sh_path = f"results/shap_{best_m}.json" if os.path.exists(f"results/shap_{best_m}.json") else "results/shap_none.json"
sh = json.load(open(sh_path))
M("shapModel", MNAMES[os.path.basename(sh_path)[5:-5]])
g = np.array(sh["hybrid_global"]); xg = np.array(sh["xgb_global"]); feats = sh["features"]
top = np.argsort(g)[::-1][:12][::-1]
fig, axs = plt.subplots(1, 2, figsize=(3.45, 2.3), sharey=False)
axs[0].barh(range(len(top)), g[top] / g.max(), color="#3b6ea5")
axs[0].set_yticks(range(len(top))); axs[0].set_yticklabels([feats[i] for i in top], fontsize=6)
axs[0].set_title("CNN+LSTM", fontsize=7); axs[0].set_xlabel("mean |SHAP| (norm.)", fontsize=6)
topx = np.argsort(xg)[::-1][:12][::-1]
axs[1].barh(range(len(topx)), xg[topx] / xg.max(), color="#e39b3b")
axs[1].set_yticks(range(len(topx))); axs[1].set_yticklabels([feats[i] for i in topx], fontsize=6)
axs[1].set_title("XGBoost", fontsize=7); axs[1].set_xlabel("mean |SHAP| (norm.)", fontsize=6)
for a in axs: a.tick_params(axis="x", labelsize=6)
fig.tight_layout(); fig.savefig(f"{OUT}/fig/shap.pdf"); plt.close(fig)
for k, name in enumerate([feats[i] for i in np.argsort(g)[::-1][:5]]):
    M("shapTop" + "ABCDE"[k], name.replace("_", "\\_"))
for k, name in enumerate([feats[i] for i in np.argsort(xg)[::-1][:5]]):
    M("shapXgbTop" + "ABCDE"[k], name.replace("_", "\\_"))
for c in ["Worms", "Shellcode", "Backdoor", "Analysis", "DoS"]:
    v = np.array(sh["hybrid_per_class"][c]); M(f"shapTop{c}", feats[int(np.argmax(v))].replace("_", "\\_"))

# label conflicts (identical feature vectors carrying different labels, training file)
lc = json.load(open("results/label_conflict.json"))
for c, v in lc.items():
    M(f"conf{c.replace('Reconnaissance','Recon')}", f"{v:.1f}")
# per-class precision from confusion matrices
for m in meths:
    d = sel(arch="hybrid", split="official", task="multi", method=m)
    P = np.mean([np.diag(np.array(c, float)) / np.maximum(np.array(c, float).sum(0), 1) for c in d["confusion"]], 0) * 100
    for i, c in enumerate(CLASSES):
        M(f"prec{MTAG[m]}{c.replace('Reconnaissance','Recon')}", f"{P[i]:.1f}")
# where DoS/Analysis/Backdoor go (baseline, mean over seeds)
d = sel(arch="hybrid", split="official", task="multi", method="none")
cm = np.mean([np.array(c, float) / np.array(c, float).sum(1, keepdims=True) for c in d["confusion"]], 0) * 100
for c in ["DoS", "Analysis", "Backdoor"]:
    M(f"toExp{c}", f"{cm[CLASSES.index(c), CLASSES.index('Exploits')]:.1f}")

open(f"{OUT}/numbers.tex", "w").write("\n".join(macros) + "\n")
print("runs:", len(df)); print(df.groupby(["arch", "task", "split", "method"]).size())

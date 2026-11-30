# Catching What Accuracy Misses: Hybrid CNN+LSTM IDS on UNSW-NB15

Reproduction and extension of:

> H. C. Altunay and Z. Albayrak, "A hybrid CNN+LSTM-based intrusion detection system for industrial IoT networks," *Engineering Science and Technology, an International Journal*, vol. 38, 101322, 2023. https://doi.org/10.1016/j.jestch.2022.101322

Course project for CY-5002 Machine Learning for Cyber Security.

## What this repository does

| Part | What | Script |
|---|---|---|
| A. Reproduction | CNN, LSTM and CNN+LSTM, binary and multi-class, official split | `run_dl.py` |
| A. Protocol check | Same models on a random 60/20/20 re-split of the merged data | `run_dl.py ... random ...` |
| B. Extension | Class-weighted loss, SMOTE (training data only), focal loss on CNN+LSTM | `run_dl.py ... classweight/smote/focal ...` |
| B. Reference | XGBoost on the same features + EDA statistics (duplicates) | `run_xgb.py` |
| B. Data analysis | Identical feature vectors with different labels | `label_conflict.py` |
| B. Explainability | SHAP (GradientExplainer for CNN+LSTM, TreeExplainer for XGBoost) | `run_shap.py` |
| Report | All tables, figures and numbers used in the paper | `make_report.py` |

All experiments use a stratified 80/20 train/validation split of the official training file (validation is used only for early stopping), three seeds (42, 7, 123), and report mean ± std.

## Key results (official test set, mean of 3 seeds)

| Result | Value |
|---|---|
| CNN+LSTM binary accuracy: random split vs. official split | 92.68% vs. 84.21% |
| Multi-class accuracy: XGBoost / CNN / CNN+LSTM | 76.61% / 74.65% / 73.89% |
| Worms recall: baseline → SMOTE | 0% → 75% |
| Shellcode recall: baseline → SMOTE | 20.5% → 80% |
| Training rows that are exact duplicates | 42.4% |
| DoS / Backdoor / Analysis rows with an identical twin of another class | 79.5% / 76.7% / 72.0% |

## Setup

```bash
pip install -r requirements.txt
```

Put the two official CSVs in `data/`, renamed to:

```
data/train.csv   # UNSW_NB15_training-set.csv  (175,341 rows)
data/test.csv    # UNSW_NB15_testing-set.csv   (82,332 rows)
```

Download: https://research.unsw.edu.au/projects/unsw-nb15-dataset

## Run

```bash
export UNSW_DATA=data

# one configuration:  ARCH TASK SPLIT METHOD SEED MAX_EPOCHS
python run_dl.py hybrid multi official none 42 20

# everything: two parallel workers pulling lines from a copy of jobs.txt
cp jobs.txt queue.txt
./worker.sh 1 & ./worker.sh 2 & wait

python run_xgb.py           # XGBoost + EDA stats
python label_conflict.py    # identical feature vectors with different labels
python run_shap.py smote    # SHAP for a saved hybrid model (none|classweight|smote|focal)
python make_report.py       # writes report/numbers.tex, LaTeX tables and figures
```

Each run appends one JSON line to `results/results.jsonl` with accuracy, macro-F1, per-class recall, confusion matrix, FPR, training time and inference time.

## Files

- `common.py`: data loading, preprocessing (top-k one-hot + min-max, fitted on training rows only), splits, models, metrics
- `run_dl.py`: trains and evaluates one deep model configuration
- `run_xgb.py`: XGBoost reference and dataset statistics
- `label_conflict.py`: label-conflict analysis (why DoS/Analysis/Backdoor cannot be separated)
- `run_shap.py`: SHAP explanations
- `make_report.py`: aggregates results into LaTeX tables, macros and figures
- `jobs.txt`, `worker.sh`: the full experiment queue (33 deep-learning runs)

Hardware used: 2-core CPU, no GPU. A full run takes about 2.5 hours; on a Colab GPU it is much faster.

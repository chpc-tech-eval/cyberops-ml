"""Turn the prediction CSVs from predict.py into report-ready metrics.

  python src/evaluation/evaluate_predictions.py \
      --pred results/convnext_tiny_test_predictions.csv results/vit_base_test_predictions.csv \
      --threshold 0.5 --out results/metrics_test.csv

Per file: slice AUROC, accuracy, balanced accuracy, precision, recall (sensitivity),
specificity, F1, and patient-level AUROC (top-3 mean probability, same rule as train.py),
plus a 95% bootstrap CI on slice AUROC resampled by PATIENT (slices of one patient are
correlated, so resampling slices would make the interval too narrow).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (balanced_accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)


def patient_scores(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("patient_id")
    return pd.DataFrame({
        "true": g["true_label"].max(),
        "score": g["pred_prob"].apply(lambda s: np.sort(s.to_numpy())[::-1][:3].mean()),
    })


def bootstrap_auroc_by_patient(df: pd.DataFrame, n_boot: int = 1000, seed: int = 42):
    rng = np.random.default_rng(seed)
    pids = df["patient_id"].unique()
    groups = {p: g for p, g in df.groupby("patient_id")}
    vals = []
    for _ in range(n_boot):
        sample = pd.concat([groups[p] for p in rng.choice(pids, size=len(pids), replace=True)])
        if sample["true_label"].nunique() == 2:
            vals.append(roc_auc_score(sample["true_label"], sample["pred_prob"]))
    if not vals:
        return float("nan"), float("nan")
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def evaluate_file(path: Path, threshold: float, n_boot: int) -> dict:
    df = pd.read_csv(path)
    y, p = df["true_label"].to_numpy(), df["pred_prob"].to_numpy()
    pred = (p >= threshold).astype(int)
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    lo, hi = bootstrap_auroc_by_patient(df, n_boot)
    ps = patient_scores(df)
    return {
        "file": path.name,
        "n_slices": len(df),
        "n_patients": df["patient_id"].nunique(),
        "threshold": threshold,
        "slice_auroc": roc_auc_score(y, p),
        "slice_auroc_ci95_low": lo,
        "slice_auroc_ci95_high": hi,
        "accuracy": float((pred == y).mean()),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall_sensitivity": recall_score(y, pred, zero_division=0),
        "specificity": tn / max(tn + fp, 1),
        "f1": f1_score(y, pred, zero_division=0),
        "patient_auroc_top3": roc_auc_score(ps["true"], ps["score"]) if ps["true"].nunique() == 2 else float("nan"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", type=Path, nargs="+", required=True)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out", type=Path, default=Path("results/metrics.csv"))
    args = ap.parse_args()
    rows = [evaluate_file(p, args.threshold, args.n_boot) for p in args.pred]
    out = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(out.T.to_string())


if __name__ == "__main__":
    main()

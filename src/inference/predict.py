import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.dataset import CQ500SliceDataset
from src.evaluation.benchmark_log import append_benchmark_row
from src.models.architectures import build_model

MANIFEST_CANDIDATES = ("week4_slice_manifest.csv", "week3_slice_manifest.csv", "rsna_slice_manifest.csv")


def resolve_manifest(data_dir: Path, manifest: Path | None = None) -> Path:
    """Use --manifest if given, else the first known manifest name found in data_dir."""
    if manifest is not None:
        return manifest if manifest.is_absolute() else data_dir / manifest
    for name in MANIFEST_CANDIDATES:
        candidate = data_dir / name
        if candidate.exists():
            return candidate
    matches = sorted(data_dir.rglob("*manifest*.csv"))
    if matches:
        return matches[0]
    raise FileNotFoundError(
        f"No manifest found in {data_dir} (looked for {', '.join(MANIFEST_CANDIDATES)}). Pass --manifest."
    )


@torch.no_grad()
def run_inference(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[List[str], np.ndarray, np.ndarray, float]:
    """Run forward inference over a DataLoader and collect patient IDs, true labels, probabilities, and elapsed seconds."""
    model.eval()
    all_pids: List[str] = []
    all_labels: List[np.ndarray] = []
    all_probs: List[np.ndarray] = []

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for x, y, meta in loader:
        x = x.to(device, non_blocking=True)
        logits = model(x).squeeze(-1)
        probs = torch.sigmoid(logits)

        if isinstance(meta, dict) and "patient_id" in meta:
            all_pids.extend(meta["patient_id"])
        else:
            all_pids.extend(meta)

        all_labels.append(y.numpy())
        all_probs.append(probs.cpu().numpy())

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_sec = time.perf_counter() - t0

    y_true = np.concatenate(all_labels)
    y_prob = np.concatenate(all_probs)
    return all_pids, y_true, y_prob, elapsed_sec


def summarize_patients(
    patient_ids: List[str],
    y_true: np.ndarray,
    y_prob: np.ndarray,
    y_pred: np.ndarray,
) -> List[Dict[str, object]]:
    """Aggregate slice-level predictions into per-patient clinical summaries."""
    grouped: Dict[str, Dict[str, List[float]]] = defaultdict(
        lambda: {"true": [], "prob": [], "pred": []}
    )

    for pid, t, p, pr in zip(patient_ids, y_true, y_prob, y_pred):
        grouped[pid]["true"].append(float(t))
        grouped[pid]["prob"].append(float(p))
        grouped[pid]["pred"].append(float(pr))

    summaries = []
    for pid in sorted(grouped.keys()):
        t_arr = grouped[pid]["true"]
        p_arr = grouped[pid]["prob"]
        pr_arr = grouped[pid]["pred"]

        top3_score = float(np.mean(sorted(p_arr, reverse=True)[:3]))
        summaries.append({
            "patient_id": pid,
            "total_slices": len(t_arr),
            "true_ich_slices": int(sum(t_arr)),
            "pred_ich_slices": int(sum(pr_arr)),
            "max_prob": round(max(p_arr), 4),
            "top3_mean_prob": round(top3_score, 4),
        })

    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate ConvNeXt-Tiny 2.5D ICH Classifier on Held-Out Split")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path.home() / "Downloads" / "Seg-CQ500_Week4_Full" / "Seg-CQ500_Week4_Full",
        help="Root directory containing slice manifest CSV and volumes_25d/",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional path to slice manifest CSV (auto-detects week4/week3/rsna manifest if omitted)",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT / "checkpoints_week4" / "convnext_tiny_best.pt",
        help="Path to trained ConvNeXt-Tiny checkpoint (.pt)",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["train", "val", "test"],
        help="Dataset split to evaluate",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Decision threshold (defaults to checkpoint's validation-calibrated best_threshold, else 0.50)",
    )
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--num-threads", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results_week4")
    parser.add_argument("--bench-csv", type=Path, default=None, help="Optional CSV path to append HPC benchmark row")
    parser.add_argument("--run-tag", type=str, default="", help="Optional run tag for benchmark logging")
    args = parser.parse_args()

    if args.num_threads > 0:
        torch.set_num_threads(args.num_threads)

    if not args.checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model_name = ckpt.get("model_name", "convnext_tiny")
    threshold = args.threshold if args.threshold is not None else float(ckpt.get("best_threshold", 0.50))

    print(f"- Device       : {device}")
    print(f"- Checkpoint   : {args.checkpoint} (Epoch {ckpt.get('epoch', '?')})")
    print(f"- Architecture : {model_name}")
    print(f"- Eval Split   : {args.split} | Calibrated Threshold: {threshold:.2f}")

    model = build_model(
        model_name=model_name,
        pretrained=False,
        drop_rate=0.0,
        weights_dir=None,
    )
    state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state_dict, strict=True)
    model = model.to(device)

    manifest_csv = resolve_manifest(args.data_dir, args.manifest)
    eval_ds = CQ500SliceDataset(args.data_dir, manifest_csv, split=args.split, augment=False)
    eval_loader = DataLoader(
        eval_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    print(f"- Manifest     : {manifest_csv.name}")
    print(f"- Eval Slices  : {len(eval_ds)}\n")

    pids, y_true, y_prob, elapsed_sec = run_inference(model, eval_loader, device)
    y_pred = (y_prob >= threshold).astype(np.float32)

    throughput = len(eval_ds) / max(elapsed_sec, 1e-6)
    ms_per_slice = (elapsed_sec / max(len(eval_ds), 1)) * 1000.0

    slice_acc = float(np.mean(y_pred == y_true))
    slice_auroc = float(roc_auc_score(y_true, y_prob))
    slice_f1 = float(f1_score(y_true, y_pred, zero_division=0))
    slice_prec = float(precision_score(y_true, y_pred, zero_division=0))
    slice_rec = float(recall_score(y_true, y_pred, zero_division=0))
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    slice_spec = float(tn / max(tn + fp, 1))

    print("=== Inference Throughput ===")
    print(f"  Total Wall Time : {elapsed_sec:.2f} s ({throughput:.1f} slices/sec | {ms_per_slice:.2f} ms/slice)\n")

    print("=== Slice-Level Test Performance ===")
    print(f"  Slice Accuracy    : {slice_acc:.4f}")
    print(f"  Slice AUROC       : {slice_auroc:.4f}")
    print(f"  Slice F1          : {slice_f1:.4f}")
    print(f"  Slice Precision   : {slice_prec:.4f}")
    print(f"  Slice Recall      : {slice_rec:.4f}")
    print(f"  Slice Specificity : {slice_spec:.4f}")
    print(f"  Confusion Matrix  : TN={tn} | FP={fp} | FN={fn} | TP={tp}\n")

    patient_rows = summarize_patients(pids, y_true, y_prob, y_pred)
    print("=== Per-Patient Detection Breakdown ===")
    print(f"{'Patient ID':<22} {'Slices':>6} {'True ICH':>9} {'Pred ICH':>9} {'Max Prob':>9} {'Top-3 Prob':>11}")
    print("-" * 72)
    for row in patient_rows:
        print(
            f"{row['patient_id']:<22} {row['total_slices']:>6} "
            f"{row['true_ich_slices']:>9} {row['pred_ich_slices']:>9} "
            f"{row['max_prob']:>9.4f} {row['top3_mean_prob']:>11.4f}"
        )

    pat_true = np.array([1 if r["true_ich_slices"] > 0 else 0 for r in patient_rows])
    pat_scores = np.array([r["top3_mean_prob"] for r in patient_rows])
    pat_preds = (pat_scores >= threshold).astype(int)

    pat_acc = float(np.mean(pat_preds == pat_true))
    pat_f1 = float(f1_score(pat_true, pat_preds, zero_division=0))
    pat_rec = float(recall_score(pat_true, pat_preds, zero_division=0))
    p_tn, p_fp, p_fn, p_tp = confusion_matrix(pat_true, pat_preds, labels=[0, 1]).ravel()
    pat_spec = float(p_tn / max(p_tn + p_fp, 1))
    pat_auroc = float(roc_auc_score(pat_true, pat_scores)) if len(set(pat_true)) > 1 else None
    pat_auroc_str = f"{pat_auroc:.4f}" if pat_auroc is not None else "N/A (single-class cohort)"

    print(f"\n=== Patient-Level Top-3 Aggregation ({len(patient_rows)} Patients) ===")
    print(f"  Patient Accuracy    : {pat_acc:.4f} ({int(np.sum(pat_preds == pat_true))}/{len(patient_rows)} scans)")
    print(f"  Patient AUROC       : {pat_auroc_str}")
    print(f"  Patient Sensitivity : {pat_rec:.4f}")
    print(f"  Patient Specificity : {pat_spec:.4f}")
    print(f"  Patient F1          : {pat_f1:.4f}")
    print(f"  Patient Confusion   : TN={p_tn} | FP={p_fp} | FN={p_fn} | TP={p_tp}\n")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pred_csv = args.output_dir / f"{model_name}_{args.split}_predictions.csv"
    with open(pred_csv, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["patient_id", "true_label", "pred_prob", "pred_label"])
        writer.writeheader()
        for pid, t, p, pr in zip(pids, y_true, y_prob, y_pred):
            writer.writerow({
                "patient_id": pid,
                "true_label": int(t),
                "pred_prob": round(float(p), 6),
                "pred_label": int(pr),
            })

    pat_csv = args.output_dir / f"{model_name}_{args.split}_patients.csv"
    with open(pat_csv, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["patient_id", "total_slices", "true_ich_slices", "pred_ich_slices", "max_prob", "top3_mean_prob"],
        )
        writer.writeheader()
        writer.writerows(patient_rows)

    metrics_json = args.output_dir / f"{model_name}_{args.split}_metrics.json"
    with open(metrics_json, mode="w", encoding="utf-8") as f:
        json.dump(
            {
                "model_name": model_name,
                "split": args.split,
                "epoch": ckpt.get("epoch"),
                "threshold": threshold,
                "num_slices": len(eval_ds),
                "num_patients": len(patient_rows),
                "inference_sec": round(elapsed_sec, 3),
                "throughput_slices_sec": round(throughput, 2),
                "slice_metrics": {
                    "accuracy": round(slice_acc, 4),
                    "auroc": round(slice_auroc, 4),
                    "f1": round(slice_f1, 4),
                    "precision": round(slice_prec, 4),
                    "recall": round(slice_rec, 4),
                    "specificity": round(slice_spec, 4),
                    "tn": int(tn),
                    "fp": int(fp),
                    "fn": int(fn),
                    "tp": int(tp),
                },
                "patient_metrics": {
                    "accuracy": round(pat_acc, 4),
                    "auroc": round(pat_auroc, 4) if pat_auroc is not None else None,
                    "sensitivity": round(pat_rec, 4),
                    "specificity": round(pat_spec, 4),
                    "f1": round(pat_f1, 4),
                    "tn": int(p_tn),
                    "fp": int(p_fp),
                    "fn": int(p_fn),
                    "tp": int(p_tp),
                },
            },
            f,
            indent=2,
        )

    print(f"Saved slice predictions : {pred_csv}")
    print(f"Saved patient summary   : {pat_csv}")
    print(f"Saved metrics report    : {metrics_json}")

    if args.bench_csv is not None:
        append_benchmark_row(
            args.bench_csv,
            stage=f"inference_{args.split}",
            model=model_name,
            device=device,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            epochs=1,
            n_samples=len(eval_ds),
            total_seconds=elapsed_sec,
            amp=False,
            metric_name="slice_auroc",
            metric_value=slice_auroc,
            data_dir=args.data_dir,
            run_tag=args.run_tag,
        )
        print(f"Appended benchmark row to {args.bench_csv}")


if __name__ == "__main__":
    main()
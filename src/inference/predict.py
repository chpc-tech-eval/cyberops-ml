import argparse
import csv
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

# Ensure project root (cyberops-ml/) is on sys.path so both `data` and `src` resolve cleanly
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.dataset import CQ500SliceDataset
from src.models.architectures import build_model
from src.evaluation.benchmark_log import append_benchmark_row


MANIFEST_CANDIDATES = ("week3_slice_manifest.csv", "week4_slice_manifest.csv", "rsna_slice_manifest.csv")


def resolve_manifest(data_dir: Path, manifest: Path | None) -> Path:
    """Use --manifest if given, else the first known manifest name found in data_dir."""
    if manifest is not None:
        return manifest if manifest.is_absolute() else data_dir / manifest
    for name in MANIFEST_CANDIDATES:
        if (data_dir / name).exists():
            return data_dir / name
    raise FileNotFoundError(f"No manifest found in {data_dir} (looked for {', '.join(MANIFEST_CANDIDATES)}). Pass --manifest.")


@torch.no_grad()
def run_inference(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[List[str], np.ndarray, np.ndarray]:
    """Run forward inference over a DataLoader and collect patient IDs, true labels, and probabilities."""
    model.eval()
    all_pids: List[str] = []
    all_labels: List[np.ndarray] = []
    all_probs: List[np.ndarray] = []

    for x, y, pids in loader:
        x = x.to(device, non_blocking=True)
        logits = model(x).squeeze(-1)
        probs = torch.sigmoid(logits)

        all_pids.extend(pids)
        all_labels.append(y.numpy())
        all_probs.append(probs.cpu().numpy())

    y_true = np.concatenate(all_labels)
    y_prob = np.concatenate(all_probs)
    return all_pids, y_true, y_prob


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
    parser = argparse.ArgumentParser(description="Evaluate 2.5D ICH Classifier on Held-Out Test Split")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path.home() / "Downloads" / "Seg-CQ500_Week4_Full",
        help="Root directory containing the slice manifest CSV and volumes_25d/",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Manifest CSV (absolute, or relative to --data-dir). Default: first of " + ", ".join(MANIFEST_CANDIDATES),
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT / "checkpoints" / "convnext_tiny_best.pt",
        help="Path to trained model checkpoint (.pt)",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["val", "test"],
        help="Dataset split to evaluate",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Decision threshold (defaults to checkpoint's validation-calibrated best_threshold, else 0.50)",
    )
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--num-threads", type=int, default=0, help="torch CPU threads (0 = PyTorch default)")
    parser.add_argument("--bench-csv", type=Path, default=None,
                        help="If set, append one inference timing row to this CSV")
    parser.add_argument("--run-tag", type=str, default="")
    args = parser.parse_args()
    if args.num_threads > 0:
        torch.set_num_threads(args.num_threads)

    if not args.checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    # 1. Load checkpoint metadata & instantiate model architecture
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model_name = ckpt.get("model_name", "convnext_tiny")
    threshold = args.threshold if args.threshold is not None else float(ckpt.get("best_threshold", 0.50))

    print(f"- Device       : {device}")
    print(f"- Checkpoint   : {args.checkpoint} (Epoch {ckpt.get('epoch', '?')})")
    print(f"- Architecture : {model_name}")
    print(f"- Eval Split   : {args.split} | Threshold: {threshold:.2f}")

    model = build_model(
        model_name=model_name,
        pretrained=False,
        drop_rate=0.0,
        weights_dir=None,
    )
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model = model.to(device)

    # 2. Load evaluation split
    manifest_csv = resolve_manifest(args.data_dir, args.manifest)
    eval_ds = CQ500SliceDataset(args.data_dir, manifest_csv, split=args.split, augment=False)
    eval_loader = DataLoader(
        eval_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    print(f"- Eval Slices  : {len(eval_ds)}\n")

    # 3. Run inference & compute metrics
    t_inf0 = time.perf_counter()
    pids, y_true, y_prob = run_inference(model, eval_loader, device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    inference_seconds = time.perf_counter() - t_inf0
    print(f"  Inference time  : {inference_seconds:.2f}s ({len(eval_ds) / max(inference_seconds, 1e-9):.1f} slices/s)\n")
    y_pred = (y_prob >= threshold).astype(np.float32)

    slice_acc = float(np.mean(y_pred == y_true))
    slice_auroc = float(roc_auc_score(y_true, y_prob))
    slice_f1 = float(f1_score(y_true, y_pred, zero_division=0))
    slice_prec = float(precision_score(y_true, y_pred, zero_division=0))
    slice_rec = float(recall_score(y_true, y_pred, zero_division=0))
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    print("=== Slice-Level Test Performance ===")
    print(f"  Slice Accuracy  : {slice_acc:.4f}")
    print(f"  Slice AUROC     : {slice_auroc:.4f}")
    print(f"  Slice F1        : {slice_f1:.4f}")
    print(f"  Slice Precision : {slice_prec:.4f}")
    print(f"  Slice Recall    : {slice_rec:.4f}")
    print(f"  Confusion Matrix: TN={tn} | FP={fp} | FN={fn} | TP={tp}\n")

    # 4. Per-patient summary
    patient_rows = summarize_patients(pids, y_true, y_prob, y_pred)
    print("=== Per-Patient Detection Breakdown ===")
    print(f"{'Patient ID':<16} {'Slices':>6} {'True ICH':>9} {'Pred ICH':>9} {'Top-3 Prob':>11}")
    print("-" * 55)
    for row in patient_rows:
        print(
            f"{row['patient_id']:<16} {row['total_slices']:>6} "
            f"{row['true_ich_slices']:>9} {row['pred_ich_slices']:>9} "
            f"{row['top3_mean_prob']:>11.4f}"
        )

    pat_true = np.array([1 if r["true_ich_slices"] > 0 else 0 for r in patient_rows])
    pat_scores = np.array([r["top3_mean_prob"] for r in patient_rows])
    pat_preds = (pat_scores >= threshold).astype(int)
    pat_acc = float(np.mean(pat_preds == pat_true))
    pat_auroc_str = f"{roc_auc_score(pat_true, pat_scores):.4f}" if len(set(pat_true)) > 1 else "N/A (all-positive cohort)"
    print(f"\n=== Patient-Level Top-3 Aggregation ({len(patient_rows)} Patients) ===")
    print(f"  Patient Accuracy : {pat_acc:.4f} ({int(np.sum(pat_preds == pat_true))}/{len(patient_rows)} scans)")
    print(f"  Patient AUROC    : {pat_auroc_str}\n")

    # 5. Export slice-level predictions to CSV
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pred_csv = args.output_dir / f"{model_name}_{args.split}_predictions.csv"
    with open(pred_csv, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["patient_id", "true_label", "pred_prob", "pred_label"]
        )
        writer.writeheader()
        for pid, t, p, pr in zip(pids, y_true, y_prob, y_pred):
            writer.writerow({
                "patient_id": pid,
                "true_label": int(t),
                "pred_prob": round(float(p), 6),
                "pred_label": int(pr),
            })

    print(f"Saved slice predictions to: {pred_csv}")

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
            total_seconds=inference_seconds,
            amp=False,
            metric_name="slice_auroc",
            metric_value=slice_auroc,
            data_dir=args.data_dir,
            run_tag=args.run_tag,
        )
        print(f"Appended benchmark row to {args.bench_csv}")


if __name__ == "__main__":
    main()
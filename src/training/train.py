import argparse
import csv
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader

# Ensure project root (cyberops-ml/) is on sys.path so both `data` and `src` resolve cleanly
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.dataset import CQ500SliceDataset
from src.models.architectures import build_model


def set_seed(seed: int = 42) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def resolve_manifest(data_dir: Path) -> Path:
    for name in ("week4_slice_manifest.csv", "week3_slice_manifest.csv"):
        candidate = data_dir / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"No slice manifest CSV found in {data_dir}")


def extract_patient_ids(meta: Any) -> list[str]:
    if isinstance(meta, dict) and "patient_id" in meta:
        return list(meta["patient_id"])
    return list(meta)


def compute_patient_auroc(
    patient_ids: list[str],
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> float:
    """Aggregate slice probabilities up to the patient level (top-3 mean probability per scan)."""
    pat_true: Dict[str, float] = {}
    pat_probs: Dict[str, list[float]] = defaultdict(list)

    for pid, label, prob in zip(patient_ids, y_true, y_prob):
        pat_true[pid] = max(pat_true.get(pid, 0.0), float(label))
        pat_probs[pid].append(float(prob))

    pids = sorted(pat_true.keys())
    p_y = np.array([pat_true[p] for p in pids], dtype=np.float32)
    p_scores = np.array(
        [np.mean(sorted(pat_probs[p], reverse=True)[:3]) for p in pids],
        dtype=np.float32,
    )

    if len(np.unique(p_y)) < 2:
        return float("nan")
    return float(roc_auc_score(p_y, p_scores))


def find_optimal_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    min_recall: float = 0.95,
) -> tuple[float, float, float]:
    """Sweep thresholds on validation set to maximize F1 while maintaining clinical recall >= min_recall."""
    best_t, best_f1, best_rec = 0.50, -1.0, 0.0
    fallback_t, fallback_f1, fallback_rec = 0.50, -1.0, 0.0

    for t in np.arange(0.10, 0.91, 0.05):
        preds = (y_prob >= t).astype(np.float32)
        rec = float(recall_score(y_true, preds, zero_division=0))
        f1 = float(f1_score(y_true, preds, zero_division=0))
        if f1 > fallback_f1:
            fallback_t, fallback_f1, fallback_rec = float(t), f1, rec
        if rec >= min_recall and f1 > best_f1:
            best_t, best_f1, best_rec = float(t), f1, rec

    if best_f1 > 0:
        return round(best_t, 2), round(best_f1, 4), round(best_rec, 4)
    return round(fallback_t, 2), round(fallback_f1, 4), round(fallback_rec, 4)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Dict[str, Any]:
    model.eval()
    total_loss = 0.0
    total_samples = 0

    all_labels = []
    all_probs = []
    all_pids: list[str] = []

    for x, y, meta in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        logits = model(x).squeeze(-1)
        loss = criterion(logits, y)
        probs = torch.sigmoid(logits)

        bs = x.size(0)
        total_loss += loss.item() * bs
        total_samples += bs

        all_labels.append(y.cpu().numpy())
        all_probs.append(probs.cpu().numpy())
        all_pids.extend(extract_patient_ids(meta))

    y_true = np.concatenate(all_labels)
    y_prob = np.concatenate(all_probs)
    y_pred = (y_prob >= 0.5).astype(np.float32)

    slice_auroc = float(roc_auc_score(y_true, y_prob))
    slice_f1 = float(f1_score(y_true, y_pred, zero_division=0))
    patient_auroc = compute_patient_auroc(all_pids, y_true, y_prob)

    return {
        "loss": total_loss / max(total_samples, 1),
        "slice_auroc": slice_auroc,
        "slice_f1": slice_f1,
        "patient_auroc": patient_auroc,
        "y_true": y_true,
        "y_prob": y_prob,
    }


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool,
) -> tuple[float, int]:
    model.train()
    total_loss = 0.0
    total_samples = 0

    for x, y, _ in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(x).squeeze(-1)
            loss = criterion(logits, y)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        bs = x.size(0)
        total_loss += loss.item() * bs
        total_samples += bs

    return total_loss / max(total_samples, 1), total_samples


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ConvNeXt-Tiny 2.5D ICH Classifier (Leak-Free Cohort)")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path.home() / "Downloads" / "Seg-CQ500_Week4_Full",
        help="Root directory containing week4_slice_manifest.csv and volumes_25d/",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="convnext_tiny",
        choices=["convnext_tiny"],
        help="Committed ConvNeXt-Tiny backbone architecture",
    )
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--drop-rate", type=float, default=0.2)
    parser.add_argument(
        "--pos-weight",
        type=float,
        default=0.0,
        help="Positive class weight for BCEWithLogitsLoss (<= 0 auto-computes from train split)",
    )
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--weights-dir", type=str, default=str(PROJECT_ROOT / "weights"))
    parser.add_argument("--checkpoint-dir", type=Path, default=PROJECT_ROOT / "checkpoints_week4")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    manifest_csv = resolve_manifest(args.data_dir)
    print(f"- Device       : {device} (AMP={use_amp})")
    print(f"- Data Root    : {args.data_dir}")
    print(f"- Manifest     : {manifest_csv.name}")
    print(f"- Architecture : {args.model}")

    # 1. Load leak-free datasets
    train_ds = CQ500SliceDataset(args.data_dir, manifest_csv, split="train", augment=True)
    val_ds = CQ500SliceDataset(args.data_dir, manifest_csv, split="val", augment=False)

    pos_weight_val = args.pos_weight if args.pos_weight > 0 else train_ds.get_pos_weight()
    print(f"- Train Slices : {len(train_ds)} | Val Slices: {len(val_ds)} | pos_weight: {pos_weight_val:.4f}")

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    # 2. Build ConvNeXt-Tiny from preloaded offline weights
    model = build_model(
        model_name=args.model,
        pretrained=True,
        drop_rate=args.drop_rate,
        weights_dir=args.weights_dir,
    ).to(device)

    pos_weight_tensor = torch.tensor([pos_weight_val], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler(device=device.type, enabled=use_amp)

    # 3. Training loop with best validation AUROC checkpointing
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = args.checkpoint_dir / f"{args.model}_best.pt"
    history_path = args.checkpoint_dir / f"{args.model}_history.csv"

    best_val_auroc = -1.0
    history = []

    print("\nStarting leak-free ConvNeXt-Tiny training...\n")
    for epoch in range(1, args.epochs + 1):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        train_loss, num_train_samples = train_one_epoch(
            model, train_loader, optimizer, criterion, scaler, device, use_amp
        )
        val_metrics = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        throughput = num_train_samples / max(elapsed, 1e-6)

        improved = ""
        opt_thresh = None
        if val_metrics["slice_auroc"] > best_val_auroc:
            best_val_auroc = val_metrics["slice_auroc"]
            opt_thresh, opt_f1, opt_rec = find_optimal_threshold(
                val_metrics["y_true"], val_metrics["y_prob"], min_recall=0.95
            )
            torch.save(
                {
                    "epoch": epoch,
                    "model_name": args.model,
                    "model_state_dict": model.state_dict(),
                    "val_slice_auroc": best_val_auroc,
                    "val_patient_auroc": val_metrics["patient_auroc"],
                    "best_threshold": opt_thresh,
                    "pos_weight": pos_weight_val,
                },
                best_ckpt_path,
            )
            improved = f"  <-- saved best (opt_thresh={opt_thresh:.2f}, val_rec={opt_rec:.4f})"

        record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "val_loss": round(val_metrics["loss"], 5),
            "val_slice_auroc": round(val_metrics["slice_auroc"], 5),
            "val_slice_f1": round(val_metrics["slice_f1"], 5),
            "val_patient_auroc": round(val_metrics["patient_auroc"], 5),
            "best_threshold": opt_thresh if opt_thresh is not None else "",
            "lr": round(optimizer.param_groups[0]["lr"], 7),
            "seconds": round(elapsed, 2),
            "throughput_slices_sec": round(throughput, 2),
        }
        history.append(record)

        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} ({elapsed:5.1f}s | {throughput:5.1f} sl/s) | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_metrics['loss']:.4f} | "
            f"Val Slice AUROC: {val_metrics['slice_auroc']:.4f} | "
            f"Val F1: {val_metrics['slice_f1']:.4f} | "
            f"Val Patient AUROC: {val_metrics['patient_auroc']:.4f}{improved}"
        )

    if history:
        with open(history_path, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=history[0].keys())
            writer.writeheader()
            writer.writerows(history)

    print(f"\nTraining complete! Best Val Slice AUROC: {best_val_auroc:.4f}")
    print(f"Saved best checkpoint : {best_ckpt_path}")
    print(f"Saved training history: {history_path}")


if __name__ == "__main__":
    main()
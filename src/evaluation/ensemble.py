"""
Multi-Seed ConvNeXt-Tiny Ensemble Inference, Calibration & Grad-CAM Explainability.

Averages predicted ICH probabilities across multiple ConvNeXt-Tiny checkpoints,
calibrates the clinical sensitivity threshold on `val`, evaluates slice- and
patient-level performance on `test`, and renders ensemble-averaged Grad-CAM panels.
"""

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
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
from src.models.architectures import build_model

MANIFEST_CANDIDATES = ("week4_slice_manifest.csv", "week3_slice_manifest.csv", "rsna_slice_manifest.csv")


def resolve_manifest(data_dir: Path, manifest: Path | None = None) -> Path:
    """Resolve slice manifest CSV inside data_dir or its immediate subfolders."""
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
        f"No slice manifest CSV found in {data_dir} (looked for {', '.join(MANIFEST_CANDIDATES)})."
    )


def extract_patient_ids(meta) -> List[str]:
    if isinstance(meta, dict) and "patient_id" in meta:
        return list(meta["patient_id"])
    return list(meta)


def load_ensemble_models(ckpt_paths: List[Path], device: torch.device) -> List[nn.Module]:
    models: List[nn.Module] = []
    for path in ckpt_paths:
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        model_name = ckpt.get("model_name", "convnext_tiny")
        assert "convnext" in model_name.lower(), f"Expected ConvNeXt checkpoint, got {model_name} in {path}"
        model = build_model(model_name=model_name, pretrained=False, drop_rate=0.0, weights_dir=None)
        state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
        model.load_state_dict(state_dict, strict=True)
        model.to(device).eval()
        models.append(model)
    return models


@torch.no_grad()
def predict_ensemble(
    models: List[nn.Module],
    loader: DataLoader,
    device: torch.device,
) -> tuple[List[str], np.ndarray, np.ndarray, np.ndarray, float]:
    """Return patient IDs, ground truth, ensemble mean probs, per-model probs (M, N), and wall time."""
    all_pids: List[str] = []
    all_labels: List[np.ndarray] = []
    per_model_probs: List[List[np.ndarray]] = [[] for _ in models]

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for x, y, meta in loader:
        x = x.to(device, non_blocking=True)
        all_pids.extend(extract_patient_ids(meta))
        all_labels.append(y.numpy())

        for m_idx, model in enumerate(models):
            probs = torch.sigmoid(model(x).squeeze(-1))
            per_model_probs[m_idx].append(probs.cpu().numpy())

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_sec = time.perf_counter() - t0

    y_true = np.concatenate(all_labels)
    model_prob_matrix = np.stack([np.concatenate(chunks) for chunks in per_model_probs], axis=0)
    ens_prob = model_prob_matrix.mean(axis=0)
    return all_pids, y_true, ens_prob, model_prob_matrix, elapsed_sec


def find_optimal_threshold(y_true: np.ndarray, y_prob: np.ndarray, min_recall: float = 0.95) -> float:
    best_t, best_f1 = 0.50, -1.0
    fallback_t, fallback_f1 = 0.50, -1.0
    for t in np.arange(0.10, 0.91, 0.05):
        preds = (y_prob >= t).astype(np.float32)
        rec = float(recall_score(y_true, preds, zero_division=0))
        f1 = float(f1_score(y_true, preds, zero_division=0))
        if f1 > fallback_f1:
            fallback_t, fallback_f1 = float(t), f1
        if rec >= min_recall and f1 > best_f1:
            best_t, best_f1 = float(t), f1
    return round(best_t if best_f1 > 0 else fallback_t, 2)


def summarize_patients(
    patient_ids: List[str],
    y_true: np.ndarray,
    y_prob: np.ndarray,
    y_pred: np.ndarray,
) -> List[Dict[str, object]]:
    grouped: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: {"true": [], "prob": [], "pred": []})
    for pid, t, p, pr in zip(patient_ids, y_true, y_prob, y_pred):
        grouped[pid]["true"].append(float(t))
        grouped[pid]["prob"].append(float(p))
        grouped[pid]["pred"].append(float(pr))

    summaries = []
    for pid in sorted(grouped.keys()):
        t_arr = grouped[pid]["true"]
        p_arr = grouped[pid]["prob"]
        pr_arr = grouped[pid]["pred"]
        summaries.append({
            "patient_id": pid,
            "total_slices": len(t_arr),
            "true_ich_slices": int(sum(t_arr)),
            "pred_ich_slices": int(sum(pr_arr)),
            "max_prob": round(max(p_arr), 4),
            "top3_mean_prob": round(float(np.mean(sorted(p_arr, reverse=True)[:3])), 4),
        })
    return summaries


class EnsembleConvNeXtGradCAM:
    """Computes ensemble-averaged Grad-CAM heatmaps across multiple ConvNeXt-Tiny models."""

    def __init__(self, models: List[nn.Module]):
        self.models = models
        self.activations: List[torch.Tensor | None] = [None] * len(models)
        self.gradients: List[torch.Tensor | None] = [None] * len(models)
        self.hooks = []

        for idx, model in enumerate(models):
            target_layer = model.stages[-1]
            self.hooks.append(target_layer.register_forward_hook(self._make_fwd_hook(idx)))
            self.hooks.append(target_layer.register_full_backward_hook(self._make_bwd_hook(idx)))

    def _make_fwd_hook(self, idx: int):
        def hook(_module, _inp, output: torch.Tensor) -> None:
            self.activations[idx] = output.detach()
        return hook

    def _make_bwd_hook(self, idx: int):
        def hook(_module, _grad_in, grad_out: tuple[torch.Tensor, ...]) -> None:
            self.gradients[idx] = grad_out[0].detach()
        return hook

    def generate(self, x: torch.Tensor) -> tuple[np.ndarray, float]:
        cams = []
        probs = []
        for idx, model in enumerate(self.models):
            model.zero_grad(set_to_none=True)
            logit = model(x).squeeze()
            probs.append(float(torch.sigmoid(logit).item()))
            logit.backward()

            act = self.activations[idx]
            grad = self.gradients[idx]
            assert act is not None and grad is not None
            weights = grad.mean(dim=(2, 3), keepdim=True)
            cam = F.relu((weights * act).sum(dim=1, keepdim=True))
            cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
            cam_np = cam.squeeze().cpu().numpy()
            c_min, c_max = cam_np.min(), cam_np.max()
            cam_np = (cam_np - c_min) / (c_max - c_min) if (c_max - c_min) > 1e-8 else np.zeros_like(cam_np)
            cams.append(cam_np)

        ens_cam = np.mean(cams, axis=0)
        e_min, e_max = ens_cam.min(), ens_cam.max()
        if e_max - e_min > 1e-8:
            ens_cam = (ens_cam - e_min) / (e_max - e_min)
        return ens_cam, float(np.mean(probs))

    def close(self) -> None:
        for h in self.hooks:
            h.remove()


def render_three_panel(
    slice_tensor: torch.Tensor,
    cam: np.ndarray,
    patient_id: str,
    slice_idx: int,
    y_true: int,
    prob: float,
    threshold: float,
    num_models: int,
    tag: str,
    save_path: Path,
) -> None:
    arr = slice_tensor.detach().cpu().numpy()
    norm_stack = np.zeros_like(arr)
    for c in range(3):
        c_min, c_max = arr[c].min(), arr[c].max()
        if c_max - c_min > 1e-8:
            norm_stack[c] = (arr[c] - c_min) / (c_max - c_min)

    center_img = norm_stack[1]
    y_pred = int(prob >= threshold)
    status_color = "#1B7837" if y_true == y_pred else "#C51B7D"

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), dpi=200)
    axes[0].imshow(center_img, cmap="gray", vmin=0.0, vmax=1.0)
    axes[0].set_title(f"1. Center CT Slice ($z_t$)\n{patient_id} | Slice #{slice_idx}", fontsize=11, fontweight="bold")
    axes[0].axis("off")

    axes[1].imshow(center_img, cmap="gray", vmin=0.0, vmax=1.0)
    hm = axes[1].imshow(cam, cmap="jet", alpha=0.45, vmin=0.0, vmax=1.0)
    axes[1].set_title(f"2. {num_models}-Model ConvNeXt Grad-CAM\nEnsemble Attention Overlay", fontsize=11, fontweight="bold")
    axes[1].axis("off")
    cbar = plt.colorbar(hm, ax=axes[1], fraction=0.046, pad=0.04)
    cbar.set_label("Normalized Activation", fontsize=9)

    axes[2].imshow(np.transpose(norm_stack, (1, 2, 0)))
    axes[2].set_title(f"3. 2.5D Context & Decision [{tag}]", fontsize=11, fontweight="bold", color=status_color)
    axes[2].axis("off")

    summary_box = (
        f"Ground Truth  : {'ICH Positive (1)' if y_true == 1 else 'Normal Brain (0)'}\n"
        f"Ensemble Pred : {'ICH Positive (1)' if y_pred == 1 else 'Normal Brain (0)'}\n"
        f"Ensemble Prob : {prob:.4f} (Thresh: {threshold:.2f})\n"
        f"Outcome       : {tag}"
    )
    axes[2].text(
        0.5,
        -0.14,
        summary_box,
        transform=axes[2].transAxes,
        ha="center",
        va="top",
        fontsize=9.5,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#F7F7F7", edgecolor=status_color, linewidth=1.5),
    )
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-Seed ConvNeXt-Tiny Ensemble Prediction & Grad-CAM")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path.home() / "Downloads" / "Seg-CQ500_Week4_Full" / "Seg-CQ500_Week4_Full",
    )
    parser.add_argument("--manifest", type=Path, default=None, help="Optional slice manifest CSV path")
    parser.add_argument(
        "--checkpoints",
        type=Path,
        nargs="+",
        required=True,
        help="List of ConvNeXt-Tiny .pt checkpoints to ensemble",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--gradcam-samples", type=int, default=6)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results_ensemble")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest_csv = resolve_manifest(args.data_dir, args.manifest)
    models = load_ensemble_models(args.checkpoints, device)
    print(f"[*] Loaded {len(models)} ConvNeXt-Tiny checkpoints on {device}")

    # 1. Calibrate ensemble threshold on validation split (Recall >= 0.95)
    val_ds = CQ500SliceDataset(args.data_dir, manifest_csv, split="val", augment=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    _, val_true, val_ens_prob, _, _ = predict_ensemble(models, val_loader, device)
    ens_threshold = find_optimal_threshold(val_true, val_ens_prob, min_recall=0.95)
    print(
        f"[*] Validation Calibrated Ensemble Threshold: {ens_threshold:.2f} "
        f"(Val Slice AUROC: {roc_auc_score(val_true, val_ens_prob):.4f})"
    )

    # 2. Evaluate ensemble on held-out test split
    test_ds = CQ500SliceDataset(args.data_dir, manifest_csv, split="test", augment=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    pids, y_true, ens_prob, model_probs, elapsed_sec = predict_ensemble(models, test_loader, device)
    y_pred = (ens_prob >= ens_threshold).astype(np.float32)

    print("\n=== Individual Member vs. Ensemble Test Slice AUROC ===")
    for i, ckpt_path in enumerate(args.checkpoints):
        print(f"  Member {i + 1} ({ckpt_path.name}): AUROC = {roc_auc_score(y_true, model_probs[i]):.4f}")
    ens_slice_auroc = float(roc_auc_score(y_true, ens_prob))
    ens_slice_f1 = float(f1_score(y_true, y_pred, zero_division=0))
    ens_slice_rec = float(recall_score(y_true, y_pred, zero_division=0))
    ens_slice_prec = float(precision_score(y_true, y_pred, zero_division=0))
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    print(
        f"  --> ENSEMBLE ({len(models)} models)     : AUROC = {ens_slice_auroc:.4f} | "
        f"F1 = {ens_slice_f1:.4f} | Recall = {ens_slice_rec:.4f} | Precision = {ens_slice_prec:.4f}"
    )
    print(f"      Confusion Matrix         : TN={tn} | FP={fp} | FN={fn} | TP={tp} ({len(test_ds)/max(elapsed_sec, 1e-6):.1f} slices/s)")

    # 3. Patient-level Top-3 aggregation
    patient_rows = summarize_patients(pids, y_true, ens_prob, y_pred)
    pat_true = np.array([1 if r["true_ich_slices"] > 0 else 0 for r in patient_rows])
    pat_scores = np.array([r["top3_mean_prob"] for r in patient_rows])
    pat_preds = (pat_scores >= ens_threshold).astype(int)
    pat_acc = float(np.mean(pat_preds == pat_true))
    pat_auroc = float(roc_auc_score(pat_true, pat_scores)) if len(set(pat_true)) > 1 else None
    p_tn, p_fp, p_fn, p_tp = confusion_matrix(pat_true, pat_preds, labels=[0, 1]).ravel()

    print(f"\n=== Ensemble Patient-Level Top-3 Aggregation ({len(patient_rows)} Patients) ===")
    print(f"  Patient Accuracy    : {pat_acc:.4f} ({int(np.sum(pat_preds == pat_true))}/{len(patient_rows)} scans)")
    print(f"  Patient AUROC       : {f'{pat_auroc:.4f}' if pat_auroc is not None else 'N/A'}")
    print(f"  Patient Confusion   : TN={p_tn} | FP={p_fp} | FN={p_fn} | TP={p_tp}")

    # 4. Save CSV & JSON reports
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "patient_id": pids,
        "true_label": y_true.astype(int),
        "ensemble_prob": np.round(ens_prob, 6),
        "ensemble_pred": y_pred.astype(int),
    }).to_csv(args.output_dir / "convnext_ensemble_test_predictions.csv", index=False)

    pd.DataFrame(patient_rows).to_csv(args.output_dir / "convnext_ensemble_test_patients.csv", index=False)

    with open(args.output_dir / "convnext_ensemble_test_metrics.json", "w", encoding="utf-8") as f:
        json.dump({
            "num_models": len(models),
            "checkpoints": [str(p) for p in args.checkpoints],
            "calibrated_threshold": ens_threshold,
            "slice_auroc": round(ens_slice_auroc, 4),
            "slice_f1": round(ens_slice_f1, 4),
            "slice_recall": round(ens_slice_rec, 4),
            "slice_precision": round(ens_slice_prec, 4),
            "patient_accuracy": round(pat_acc, 4),
            "patient_auroc": round(pat_auroc, 4) if pat_auroc is not None else None,
        }, f, indent=2)

    # 5. Render Ensemble Grad-CAM overlays on representative TP, TN, FP, FN cases
    if args.gradcam_samples > 0:
        gradcam_dir = args.output_dir / "gradcam"
        gradcam_dir.mkdir(parents=True, exist_ok=True)
        tags = []
        for t, pr in zip(y_true.astype(int), y_pred.astype(int)):
            if t == 1 and pr == 1:
                tags.append("TP")
            elif t == 0 and pr == 0:
                tags.append("TN")
            elif t == 0 and pr == 1:
                tags.append("FP")
            else:
                tags.append("FN")

        df_sel = pd.DataFrame({"idx": np.arange(len(test_ds)), "patient_id": pids, "prob": ens_prob, "tag": tags})
        chosen: List[int] = []
        for tag, quota in [("TP", max(2, args.gradcam_samples // 2)), ("TN", 2), ("FP", 1), ("FN", 1)]:
            sub = df_sel[df_sel["tag"] == tag].sort_values("prob", ascending=(tag in ["TN", "FN"])).drop_duplicates("patient_id")
            chosen.extend(sub["idx"].head(quota).tolist())
        chosen = chosen[: args.gradcam_samples]

        ens_cam = EnsembleConvNeXtGradCAM(models)
        try:
            for rank, idx in enumerate(chosen, start=1):
                x, y, meta = test_ds[idx]
                cam_map, prob = ens_cam.generate(x.unsqueeze(0).to(device))
                pid = meta["patient_id"] if isinstance(meta, dict) else str(meta)
                s_idx = int(meta["volume_slice_idx"]) if isinstance(meta, dict) and "volume_slice_idx" in meta else idx
                tag = df_sel.loc[df_sel["idx"] == idx, "tag"].iloc[0]
                out_png = gradcam_dir / f"ensemble_gradcam_{rank:02d}_{tag}_{pid}_slice{s_idx}.png"
                render_three_panel(x, cam_map, pid, s_idx, int(y.item()), prob, ens_threshold, len(models), tag, out_png)
                print(f"  [Grad-CAM {rank}/{len(chosen)}] Saved {out_png.name}")
        finally:
            ens_cam.close()


if __name__ == "__main__":
    main()
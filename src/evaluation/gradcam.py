"""
Grad-CAM Clinical Explainability for ConvNeXt-Tiny 2.5D CT ICH Detection.

Hooks into the final spatial stage of ConvNeXt-Tiny (`stages[-1]`) to compute
class-discriminative localization maps, rendering 3-panel visual overlays
(Center CT Slice | Grad-CAM Heatmap Overlay | 2.5D Context & Diagnostic Readout)
on held-out test cases.
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as F

# Ensure project root is importable when running as `python src/evaluation/gradcam.py`
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.dataset import CQ500SliceDataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate ConvNeXt-Tiny Grad-CAM overlays on test slices")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path.home() / "Downloads" / "Seg-CQ500_Week4_Full",
        help="Path to Seg-CQ500_Week4_Full dataset directory",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("checkpoints_week4/convnext_tiny_best.pt"),
        help="Path to trained convnext_tiny_best.pt checkpoint",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["train", "val", "test"],
        help="Dataset split to visualize",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=6,
        help="Total number of diagnostic examples to render (prioritizes TP, TN, FP, FN)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results_week4/gradcam"),
        help="Output directory for 3-panel Grad-CAM figures",
    )
    return parser.parse_args()


class ConvNeXtGradCAM:
    """Native PyTorch Grad-CAM hook for timm ConvNeXt architectures."""

    def __init__(self, model: torch.nn.Module):
        self.model = model
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None

        # Hook into the final spatial stage before global average pooling
        target_layer = self.model.stages[-1]
        self._fwd_hook = target_layer.register_forward_hook(self._save_activation)
        self._bwd_hook = target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, _module, _inp, output: torch.Tensor) -> None:
        self.activations = output.detach()

    def _save_gradient(self, _module, _grad_input, grad_output: tuple[torch.Tensor, ...]) -> None:
        self.gradients = grad_output[0].detach()

    def generate(self, x: torch.Tensor) -> tuple[np.ndarray, float]:
        """
        Compute normalized [0, 1] Grad-CAM heatmap (224, 224) and ICH probability
        for a single input tensor x of shape (1, 3, 224, 224).
        """
        self.model.zero_grad(set_to_none=True)
        logit = self.model(x).squeeze()
        prob = float(torch.sigmoid(logit).item())

        # Backpropagate positive ICH logit directly to capture features driving ICH evidence
        logit.backward()

        assert self.activations is not None and self.gradients is not None, "Grad-CAM hooks failed to capture tensors."

        # Global-average-pool gradients over spatial dimensions (H, W) -> channel weights (1, C, 1, 1)
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)

        # Upsample 7x7 feature map to input resolution (224x224)
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        cam_np = cam.squeeze().cpu().numpy()

        cam_min, cam_max = cam_np.min(), cam_np.max()
        if cam_max - cam_min > 1e-8:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros_like(cam_np)

        return cam_np, prob

    def close(self) -> None:
        self._fwd_hook.remove()
        self._bwd_hook.remove()


def load_convnext_checkpoint(ckpt_path: Path, device: torch.device) -> tuple[torch.nn.Module, float]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model_name = ckpt.get("model_name", "convnext_tiny")
    assert "convnext" in model_name.lower(), f"Expected ConvNeXt checkpoint, got {model_name}"

    model = timm.create_model("convnext_tiny.fb_in22k_ft_in1k", pretrained=False, num_classes=1)
    state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    threshold = float(ckpt.get("best_threshold", 0.90))
    return model, threshold


def unnormalize_slice(tensor_3ch: torch.Tensor) -> np.ndarray:
    """Convert normalized (3, H, W) tensor back to [0, 1] displayable grayscale channels."""
    arr = tensor_3ch.detach().cpu().numpy()
    # Rescale per-channel cleanly to [0, 1] for CT window display
    out = np.zeros_like(arr)
    for c in range(arr.shape[0]):
        c_min, c_max = arr[c].min(), arr[c].max()
        if c_max - c_min > 1e-8:
            out[c] = (arr[c] - c_min) / (c_max - c_min)
    return out


def render_three_panel(
    slice_stack: np.ndarray,
    cam: np.ndarray,
    patient_id: str,
    slice_idx: int,
    y_true: int,
    prob: float,
    threshold: float,
    outcome_tag: str,
    save_path: Path,
) -> None:
    """Render and save a publication-grade 3-panel clinical explainability figure."""
    center_img = slice_stack[1]  # Channel 1 = target slice z_t (Channels 0 & 2 = z_{t-1}, z_{t+1})
    y_pred = int(prob >= threshold)

    true_str = "ICH Positive (1)" if y_true == 1 else "Normal Brain (0)"
    pred_str = "ICH Positive (1)" if y_pred == 1 else "Normal Brain (0)"
    status_color = "#1B7837" if y_true == y_pred else "#C51B7D"

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), dpi=200)

    # Panel 1: Raw 2.5D Center CT Slice
    axes[0].imshow(center_img, cmap="gray", vmin=0.0, vmax=1.0)
    axes[0].set_title(f"1. Center CT Slice ($z_t$)\n{patient_id} | Slice #{slice_idx}", fontsize=11, fontweight="bold")
    axes[0].axis("off")

    # Panel 2: ConvNeXt-Tiny Grad-CAM Attention Overlay
    axes[1].imshow(center_img, cmap="gray", vmin=0.0, vmax=1.0)
    hm = axes[1].imshow(cam, cmap="jet", alpha=0.45, vmin=0.0, vmax=1.0)
    axes[1].set_title("2. ConvNeXt-Tiny Grad-CAM\nSpatial Hemorrhage Localization", fontsize=11, fontweight="bold")
    axes[1].axis("off")
    cbar = plt.colorbar(hm, ax=axes[1], fraction=0.046, pad=0.04)
    cbar.set_label("Normalized Activation", fontsize=9)

    # Panel 3: 2.5D Context & Diagnostic Status Card
    rgb_25d = np.transpose(slice_stack, (1, 2, 0))  # (H, W, 3) encodes [z_{t-1}, z_t, z_{t+1}]
    axes[2].imshow(rgb_25d)
    axes[2].set_title(f"3. 2.5D Stack & Decision [{outcome_tag}]", fontsize=11, fontweight="bold", color=status_color)
    axes[2].axis("off")

    summary_box = (
        f"Ground Truth : {true_str}\n"
        f"Prediction   : {pred_str}\n"
        f"ICH Prob     : {prob:.4f} (Thresh: {threshold:.2f})\n"
        f"Outcome      : {outcome_tag}"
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
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    manifest_path = args.data_dir / "week4_slice_manifest.csv"
    if not manifest_path.exists():
        manifest_path = args.data_dir / "week3_slice_manifest.csv"
    assert manifest_path.exists(), f"Manifest not found in {args.data_dir}"
    assert args.checkpoint.exists(), f"Checkpoint not found: {args.checkpoint}"

    model, threshold = load_convnext_checkpoint(args.checkpoint, device)
    dataset = CQ500SliceDataset(args.data_dir, manifest_path, split=args.split)
    print(f"[*] Loaded ConvNeXt-Tiny on {device} | Split: {args.split} ({len(dataset)} slices) | Threshold: {threshold:.2f}")

    # Fast pass to score slices so we can select representative TP, TN, FP, FN cases
    records = []
    with torch.no_grad():
        for idx in range(len(dataset)):
            x, y, meta = dataset[idx]
            prob = float(torch.sigmoid(model(x.unsqueeze(0).to(device)).squeeze()).item())
            y_true = int(y.item())
            y_pred = int(prob >= threshold)
            if y_true == 1 and y_pred == 1:
                tag = "TP"
            elif y_true == 0 and y_pred == 0:
                tag = "TN"
            elif y_true == 0 and y_pred == 1:
                tag = "FP"
            else:
                tag = "FN"

            pid = meta["patient_id"] if isinstance(meta, dict) else str(meta)
            s_idx = int(meta["volume_slice_idx"]) if isinstance(meta, dict) and "volume_slice_idx" in meta else idx
            records.append({"idx": idx, "patient_id": pid, "slice_idx": s_idx, "y_true": y_true, "prob": prob, "tag": tag})

    df = pd.DataFrame(records)
    print("[*] Split Outcome Counts:", df["tag"].value_counts().to_dict())

    # Pick diverse, high-signal slices across TP, TN, FP, FN (1 per patient where possible)
    selected_indices: list[int] = []
    quotas = [("TP", max(2, args.num_samples // 2)), ("TN", 2), ("FP", 1), ("FN", 1)]
    for tag, count in quotas:
        sub = df[df["tag"] == tag].copy()
        if sub.empty:
            continue
        sub = sub.sort_values("prob", ascending=(tag in ["TN", "FN"]))
        sub = sub.drop_duplicates(subset=["patient_id"])
        selected_indices.extend(sub["idx"].head(count).tolist())

    selected_indices = selected_indices[: args.num_samples]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    gradcam = ConvNeXtGradCAM(model)
    try:
        for rank, idx in enumerate(selected_indices, start=1):
            row = df.loc[df["idx"] == idx].iloc[0]
            x, y, _ = dataset[idx]
            cam, prob = gradcam.generate(x.unsqueeze(0).to(device))
            slice_stack = unnormalize_slice(x)

            out_file = args.output_dir / f"gradcam_{rank:02d}_{row['tag']}_{row['patient_id']}_slice{row['slice_idx']}.png"
            render_three_panel(
                slice_stack=slice_stack,
                cam=cam,
                patient_id=row["patient_id"],
                slice_idx=int(row["slice_idx"]),
                y_true=int(row["y_true"]),
                prob=prob,
                threshold=threshold,
                outcome_tag=row["tag"],
                save_path=out_file,
            )
            print(f"    [{rank}/{len(selected_indices)}] Saved {out_file.name} (prob={prob:.4f}, tag={row['tag']})")
    finally:
        gradcam.close()

    print(f"\n[*] Grad-CAM explainability panels saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
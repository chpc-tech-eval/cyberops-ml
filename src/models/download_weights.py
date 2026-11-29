from pathlib import Path
import timm 
import torch 

def download_and_save_weights(weights_dir: Path = Path("weights")):
    """Downloading pretrained ConvNeXt-Tiny and ViT-Base wieghts and saving the locally for offline to run."""
    weights_dir.mkdir(parents=True, exist_ok=True)

    models_to_cache = {
        "convnext_tiny": "convnext_tiny.fb_in22k_ft_in1k",
        "vit_base": "vit_base_patch16_224",
    }

    for short_name, timm_id in models_to_cache.items():
        out_path = weights_dir / f"{short_name}_pretrained.pt"
        print(f"- Downloading {timm_id}...")
        model = timm.create_model(timm_id, pretrained=True)
        torch.save(model.state_dict(), out_path)
        print(f"- Saved weights to {out_path} ({out_path.stat().st_size / (1024**2):.1f} MB)")


if __name__ == "__main__":
    download_and_save_weights()
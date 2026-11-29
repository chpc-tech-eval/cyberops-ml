from pathlib import Path
from typing import Optional

import timm  #  it is pytorch image model library that   
import torch
import torch.nn as nn

MODEL_REGISTRY = {
    "convnext_tiny": "convnext_tiny.fb_in22k_ft_in1k",
    "vit_base": "vit_base_patch16_224",
}

def build_model(
        model_name: str = "convnext_tiny",
        pretrained: bool = True,
        drop_rate: float = 0.2,
        weights_dir: Optional[str] = "weights",
) -> nn.Module:
    """"""

    key = model_name.lower()
    timm_id = MODEL_REGISTRY.get(key, model_name)

    local_weights = Path(weights_dir) / f"{key}_pretrained.pt" if weights_dir else None

    # 1. Offline / local Cache Path for our model that we requir for HPC 
    if pretrained and local_weights and local_weights.exists():
        print(f"- Loading {timm_id} offline from {local_weights}")
        model = timm.create_model(
            timm_id,
            pretrained=False,
            in_chans=3,
            num_classes=1000,
            drop_rate=drop_rate
        )
        state_dict = torch.load(local_weights, map_location="cpu", weights_only=True)
        model.load_state_dict(state_dict, strict=True)
        model.reset_classifier(num_classes=1)
        return model

    # 2. Online Download Path (Google Colab / Connection Workstation)
    print(f"- Initializing {timm_id} (pretrained={pretrained}) via timm...")
    return timm.create_model(
        timm_id,
        pretrained=pretrained,
        in_chans=3,
        num_classes=1,
        drop_rate=drop_rate,
    )



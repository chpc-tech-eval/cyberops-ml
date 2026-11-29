#!/usr/bin/env bash
# Quick check that the node/container sees the GPU and PyTorch can use it.
nvidia-smi || echo "nvidia-smi not found (CPU node?)"
python - <<'PY'
import torch
print("torch", torch.__version__, "| cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device:", torch.cuda.get_device_name(0), "| count:", torch.cuda.device_count())
PY

#!/usr/bin/env bash
# Create a Python virtual environment with the project requirements (laptop / VM without containers).
#   bash scripts/setup_env.sh && source .venv/bin/activate
set -euo pipefail
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

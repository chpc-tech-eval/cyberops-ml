# Software environment

## Python packages

The main dependencies are listed in `requirements.txt` at the repository root and include PyTorch, timm, NumPy, pandas, scikit-learn, SciPy, pydicom and nibabel.

## Versions

Each benchmark row in `benchmarks/results/runs.csv` records the Python, PyTorch and CUDA versions automatically. The values below are to be completed from those logs and from the cluster.

| Component | Google Colaboratory (GPU) | OpenStack cluster (CPU) | How to check |
|---|---|---|---|
| Operating system | | | `cat /etc/os-release` |
| NVIDIA driver / CUDA | | Not applicable | `nvidia-smi` |
| Python | | | `python --version` |
| PyTorch | | | `python -c "import torch; print(torch.__version__)"` |
| timm | | | `python -c "import timm; print(timm.__version__)"` |
| Container runtime | Not applicable | | `apptainer --version` |

## Deployment on the cluster

A container recipe (`infrastructure/containers/cyberops.def`, based on `pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime`) is provided so that the same software stack can run on every node. Whether the cluster runs the benchmarks in this container or in a Python virtual environment is to be confirmed by the member responsible for the cluster.

## Platform-specific notes

- **Google Colaboratory:** the Kaggle command-line tool must be pinned to version 2.0.2 (`pip install kaggle==2.0.2`) to accept the `kaggle.json` credential file. The ViT-Base model is selected with `--model vit_base`.

"""Append one row per training / inference run to a shared benchmark CSV.

Used by src/training/train.py and src/inference/predict.py when --bench-csv is given.
The schema is documented in benchmarks/README.md. Keep the column order stable: the
plotting script (src/evaluation/plot_benchmarks.py) and the report depend on it.
"""
from __future__ import annotations

import csv
import os
import platform
import socket
from datetime import datetime, timezone
from pathlib import Path

import torch

BENCHMARK_COLUMNS = [
    "timestamp_utc", "run_tag", "stage", "model", "device_type", "device_name",
    "num_gpus", "cpu_threads", "slurm_job_id", "slurm_cpus_per_task", "hostname",
    "batch_size", "num_workers", "amp", "epochs", "n_samples",
    "total_seconds", "seconds_per_epoch", "samples_per_second",
    "peak_gpu_mem_gb", "metric_name", "metric_value",
    "torch_version", "cuda_version", "python_version", "data_dir",
]


def _device_name(device: torch.device) -> str:
    if device.type == "cuda" and torch.cuda.is_available():
        return torch.cuda.get_device_name(device)
    return platform.processor() or platform.machine()


def append_benchmark_row(csv_path: Path, *, stage: str, model: str, device: torch.device,
                         batch_size: int, num_workers: int, epochs: int, n_samples: int,
                         total_seconds: float, amp: bool, metric_name: str = "",
                         metric_value: float | None = None, data_dir: Path | str = "",
                         run_tag: str = "") -> dict:
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    peak = ""
    if device.type == "cuda" and torch.cuda.is_available():
        peak = round(torch.cuda.max_memory_allocated(device) / 1e9, 3)
    row = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "run_tag": run_tag,
        "stage": stage,
        "model": model,
        "device_type": device.type,
        "device_name": _device_name(device),
        "num_gpus": torch.cuda.device_count() if device.type == "cuda" else 0,
        "cpu_threads": torch.get_num_threads(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
        "slurm_cpus_per_task": os.environ.get("SLURM_CPUS_PER_TASK", ""),
        "hostname": socket.gethostname(),
        "batch_size": batch_size,
        "num_workers": num_workers,
        "amp": int(bool(amp)),
        "epochs": epochs,
        "n_samples": n_samples,
        "total_seconds": round(total_seconds, 3),
        "seconds_per_epoch": round(total_seconds / max(epochs, 1), 3),
        "samples_per_second": round(n_samples / max(total_seconds, 1e-9), 3),
        "peak_gpu_mem_gb": peak,
        "metric_name": metric_name,
        "metric_value": "" if metric_value is None else round(float(metric_value), 5),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda or "",
        "python_version": platform.python_version(),
        "data_dir": str(data_dir),
    }
    new_file = not csv_path.exists() or csv_path.stat().st_size == 0
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=BENCHMARK_COLUMNS)
        if new_file:
            w.writeheader()
        w.writerow(row)
    return row

"""Summarise and plot benchmarks/results/runs.csv (CPU vs GPU).

  python src/evaluation/plot_benchmarks.py --runs benchmarks/results/runs.csv --out benchmarks/results

Writes:
  summary_by_device.csv   mean/std of seconds_per_epoch and samples_per_second per (stage, model, device, threads)
  speedup.csv             GPU speed-up over the best CPU run, per stage and model
  throughput.png          bar chart of samples/second
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def summarise(runs: pd.DataFrame) -> pd.DataFrame:
    keys = ["stage", "model", "device_type", "device_name", "cpu_threads", "batch_size"]
    g = runs.groupby(keys, dropna=False)
    out = g.agg(
        n_runs=("total_seconds", "size"),
        seconds_per_epoch_mean=("seconds_per_epoch", "mean"),
        seconds_per_epoch_std=("seconds_per_epoch", "std"),
        samples_per_second_mean=("samples_per_second", "mean"),
        samples_per_second_std=("samples_per_second", "std"),
        metric_mean=("metric_value", "mean"),
    ).reset_index()
    return out


def speedup(summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (stage, model), g in summary.groupby(["stage", "model"]):
        cpu = g[g["device_type"] == "cpu"]
        gpu = g[g["device_type"] == "cuda"]
        if cpu.empty or gpu.empty:
            continue
        best_cpu = cpu["samples_per_second_mean"].max()
        best_gpu = gpu["samples_per_second_mean"].max()
        rows.append({"stage": stage, "model": model, "best_cpu_samples_per_s": best_cpu,
                     "best_gpu_samples_per_s": best_gpu, "gpu_speedup_x": best_gpu / best_cpu})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=Path("benchmarks/results/runs.csv"))
    ap.add_argument("--out", type=Path, default=Path("benchmarks/results"))
    args = ap.parse_args()
    runs = pd.read_csv(args.runs)
    args.out.mkdir(parents=True, exist_ok=True)
    summ = summarise(runs)
    summ.to_csv(args.out / "summary_by_device.csv", index=False)
    sp = speedup(summ)
    sp.to_csv(args.out / "speedup.csv", index=False)
    print(summ.to_string(index=False))
    print(sp.to_string(index=False))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        lab = summ["stage"] + "\n" + summ["model"] + "\n" + summ["device_type"] + " t=" + summ["cpu_threads"].astype(str)
        fig, ax = plt.subplots(figsize=(max(6, len(summ) * 1.2), 4))
        ax.bar(lab, summ["samples_per_second_mean"], yerr=summ["samples_per_second_std"].fillna(0))
        ax.set_ylabel("samples / second")
        ax.set_title("Throughput by device")
        fig.tight_layout()
        fig.savefig(args.out / "throughput.png", dpi=150)
    except ImportError:
        print("matplotlib not installed: skipped throughput.png")


if __name__ == "__main__":
    main()

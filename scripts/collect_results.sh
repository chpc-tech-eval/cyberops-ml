#!/usr/bin/env bash
# After the benchmark jobs finish: summary tables + plots + test metrics for the report.
set -euo pipefail
python src/evaluation/plot_benchmarks.py --runs benchmarks/results/runs.csv --out benchmarks/results
python src/evaluation/evaluate_predictions.py \
    --pred results/convnext_tiny_test_predictions.csv results/vit_base_test_predictions.csv \
    --out results/metrics_test.csv

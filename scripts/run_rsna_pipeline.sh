#!/usr/bin/env bash
# RSNA 2019: DICOM -> volumes_25d -> train -> predict.
#   RSNA_DIR=/data/rsna-intracranial-hemorrhage-detection bash scripts/run_rsna_pipeline.sh
set -euo pipefail
RSNA_DIR=${RSNA_DIR:?set RSNA_DIR to the folder with stage_2_train.csv and stage_2_train/}
OUT=${OUT:-$HOME/data/RSNA_25D}
MODEL=${MODEL:-convnext_tiny}
N=${N:-150}

python src/preprocessing/rsna_to_volumes.py --rsna-dir "$RSNA_DIR" --out-dir "$OUT" \
    --n-pos-patients "$N" --n-neg-patients "$N" --seed 42
python src/training/train.py --data-dir "$OUT" --model "$MODEL" --checkpoint-dir checkpoints_rsna \
    --bench-csv benchmarks/results/runs.csv --run-tag "rsna_$(hostname -s)"
python src/inference/predict.py --data-dir "$OUT" --checkpoint "checkpoints_rsna/${MODEL}_best.pt" \
    --output-dir results_rsna --bench-csv benchmarks/results/runs.csv --run-tag "rsna_$(hostname -s)"

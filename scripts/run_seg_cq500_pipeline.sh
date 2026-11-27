#!/usr/bin/env bash
# Seg-CQ500 (+ PhysioNet) end to end: combine -> preprocess -> train -> predict.
#   RAW=~/Downloads/Seg-CQ500 PHYSIONET=~/Downloads/PhysioNet-CT-ICH bash scripts/run_seg_cq500_pipeline.sh
set -euo pipefail
RAW=${RAW:-$HOME/Downloads/Seg-CQ500}
PHYSIONET=${PHYSIONET:-$HOME/Downloads/PhysioNet-CT-ICH}
WORK=${WORK:-$HOME/Downloads}
MODEL=${MODEL:-convnext_tiny}
EPOCHS=${EPOCHS:-15}

rm -rf "$WORK/Seg-CQ500_Combined" "$WORK/Seg-CQ500_Week4_Full"     # never reuse leaked outputs
python src/preprocessing/combining_datasets.py --input-dir "$RAW" --output-dir "$WORK/Seg-CQ500_Combined"
python src/preprocessing/preprocessing.py --cq500-dir "$WORK/Seg-CQ500_Combined" \
    --physionet-dir "$PHYSIONET" --out-dir "$WORK/Seg-CQ500_Week4_Full"
python src/training/train.py --data-dir "$WORK/Seg-CQ500_Week4_Full" --model "$MODEL" --epochs "$EPOCHS" \
    --checkpoint-dir checkpoints --bench-csv benchmarks/results/runs.csv --run-tag "cq500_$(hostname -s)"
python src/inference/predict.py --data-dir "$WORK/Seg-CQ500_Week4_Full" \
    --checkpoint "checkpoints/${MODEL}_best.pt" --output-dir results \
    --bench-csv benchmarks/results/runs.csv --run-tag "cq500_$(hostname -s)"

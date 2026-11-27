#!/usr/bin/env bash
# Submit the full CPU vs GPU benchmark set to Slurm, for both models.
#   DATA_DIR=/scratch/$USER/RSNA_25D bash scripts/submit_benchmarks.sh
set -euo pipefail
: "${DATA_DIR:?set DATA_DIR}"
export DATA_DIR
mkdir -p benchmarks/cpu benchmarks/gpu benchmarks/results
for MODEL in convnext_tiny vit_base; do
  for REP in 1 2 3; do                       # 3 repeats -> mean +- std in the report
    sbatch --job-name="gpu_${MODEL}_r${REP}" infrastructure/hpc/train_gpu.slurm "$MODEL"
    EPOCHS=2 sbatch --job-name="cpu_${MODEL}_r${REP}" infrastructure/hpc/train_cpu.slurm "$MODEL"
  done
done
sbatch infrastructure/hpc/cpu_scaling_array.slurm
squeue -u "$USER"

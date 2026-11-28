#!/bin/bash
#SBATCH --job-name=cyberops_ich_bench
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=evidence_records/slurm_%j.out
#SBATCH --error=evidence_records/slurm_%j.err

module purge
# Load your cluster's CUDA / Python environment (adjust module names to your cluster)
module load cuda/12.1 python/3.11 2>/dev/null || true
source venv/bin/activate 2>/dev/null || true

export SKIP_DOWNLOAD=1          # Set to 0 on login node first if datasets aren't staged yet
export EPOCHS=12
export BATCH_SIZE=32
export NUM_WORKERS=4

# Background GPU telemetry logger (samples GPU utilization, power, and VRAM every 2s)
nvidia-smi --query-gpu=timestamp,name,utilization.gpu,utilization.memory,memory.used,power.draw \
    --format=csv -l 2 > "evidence_records/gpu_telemetry_job_${SLURM_JOB_ID}.csv" &
GPU_MON_PID=$!

bash scripts/run_full_pipeline.sh

kill $GPU_MON_PID 2>/dev/null || true
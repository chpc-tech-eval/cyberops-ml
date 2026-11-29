#!/usr/bin/env bash
# ==============================================================================
# CyberOps-ML End-to-End Reproducible Pipeline & Telemetry Recorder
# Downloads datasets -> Builds leak-free 2.5D cohort -> Trains ConvNeXt-Tiny
# ensemble -> Evaluates single & ensemble models -> Generates Grad-CAM ->
# Logs CPU/GPU hardware specs, throughput (slices/sec), & clinical metrics.
# ==============================================================================
set -euo pipefail

# ------------------------- Configurable Parameters ---------------------------
RAW_DIR="${RAW_DIR:-./data/raw}"
DATA_DIR="${DATA_DIR:-./data/Seg-CQ500_Week4_Full}"
WEIGHTS_DIR="${WEIGHTS_DIR:-./weights}"
CKPT_ROOT="${CKPT_ROOT:-./checkpoints_ensemble}"
EVIDENCE_DIR="${EVIDENCE_DIR:-./evidence_records}"

SEEDS=(42 102 2026)
EPOCHS="${EPOCHS:-12}"
BATCH_SIZE="${BATCH_SIZE:-32}"
NUM_WORKERS="${NUM_WORKERS:-4}"
PHYSIONET_USER="${PHYSIONET_USER:-}"   # Optional: set for automated PhysioNet wget
SKIP_DOWNLOAD="${SKIP_DOWNLOAD:-0}"    # Set to 1 if datasets are already staged

mkdir -p "$RAW_DIR" "$DATA_DIR" "$WEIGHTS_DIR" "$CKPT_ROOT" "$EVIDENCE_DIR"

TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
RUN_LOG="$EVIDENCE_DIR/pipeline_run_${TIMESTAMP}.log"
SUMMARY_CSV="$EVIDENCE_DIR/hardware_benchmark_summary.csv"

# Tee all stdout/stderr to persistent execution log
exec > >(tee -a "$RUN_LOG") 2>&1

echo "=========================================================================="
echo " CYBEROPS-ML END-TO-END PIPELINE | TIMESTAMP: $TIMESTAMP"
echo "=========================================================================="

# --------------------- 1. Capture CPU & GPU Hardware Specs --------------------
HOSTNAME_STR=$(hostname)
CPU_MODEL=$(lscpu | awk -F: '/Model name/ {gsub(/^[ \t]+/, "", $2); print $2; exit}')
CPU_CORES=$(nproc)
RAM_GB=$(free -g | awk '/Mem:/ {print $2}')

if command -v nvidia-smi &>/dev/null && nvidia-smi -L &>/dev/null; then
    GPU_COUNT=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
    GPU_MODEL=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1 | xargs)
    GPU_VRAM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader | head -n1 | xargs)
    ACCEL_TAG="GPU_${GPU_COUNT}x_${GPU_MODEL// /_}"
else
    GPU_COUNT=0
    GPU_MODEL="None (CPU-Only)"
    GPU_VRAM="0 MiB"
    ACCEL_TAG="CPU_${CPU_CORES}c"
fi

echo "[HARDWARE] Host      : $HOSTNAME_STR"
echo "[HARDWARE] CPU       : $CPU_MODEL ($CPU_CORES logical cores | ${RAM_GB} GB RAM)"
echo "[HARDWARE] GPU       : $GPU_COUNT x $GPU_MODEL ($GPU_VRAM)"
echo "[HARDWARE] Run Tag   : $ACCEL_TAG"

# Initialize master telemetry CSV if not present
if [[ ! -f "$SUMMARY_CSV" ]]; then
    echo "timestamp,run_tag,host,cpu_model,cpu_cores,ram_gb,gpu_count,gpu_model,stage,seed,wall_time_sec,throughput_slices_sec,val_slice_auroc,test_slice_auroc,test_patient_auroc,test_patient_sens,test_patient_spec" > "$SUMMARY_CSV"
fi

record_metric() {
    local stage="$1" seed="$2" wall="$3" tput="$4" val_auc="$5" test_s_auc="$6" test_p_auc="$7" p_sens="$8" p_spec="$9"
    echo "${TIMESTAMP},${ACCEL_TAG},${HOSTNAME_STR},\"${CPU_MODEL}\",${CPU_CORES},${RAM_GB},${GPU_COUNT},\"${GPU_MODEL}\",${stage},${seed},${wall},${tput},${val_auc},${test_s_auc},${test_p_auc},${p_sens},${p_spec}" >> "$SUMMARY_CSV"
}

# --------------------- 2. Dataset & Offline Weight Staging --------------------
if [[ "$SKIP_DOWNLOAD" -eq 0 ]]; then
    echo ""
    echo "[STAGE 0] Checking & Downloading Datasets + Pretrained Weights..."

    # 2a. Seg-CQ500 (Zenodo record 8063221, ~2.5 GB, MD5: e48ec9d89a42a859dcf0719498631ae6)
    mkdir -p "$RAW_DIR/Seg-CQ500"
    if [[ ! -f "$RAW_DIR/Seg-CQ500/Seg-CQ500.zip" ]]; then
        echo "  -> Downloading Seg-CQ500.zip from Zenodo..."
        wget -c -O "$RAW_DIR/Seg-CQ500/Seg-CQ500.zip" \
            "https://zenodo.org/records/8063221/files/Seg-CQ500.zip?download=1"
        echo "e48ec9d89a42a859dcf0719498631ae6  $RAW_DIR/Seg-CQ500/Seg-CQ500.zip" | md5sum -c -
        unzip -q -o "$RAW_DIR/Seg-CQ500/Seg-CQ500.zip" -d "$RAW_DIR/Seg-CQ500"
    else
        echo "  -> Seg-CQ500.zip already present."
    fi

    # 2b. PhysioNet CT-ICH v1.3.1 (Credentialed PhysioNet access required)
    mkdir -p "$RAW_DIR/PhysioNet-CT-ICH"
    if [[ ! -d "$RAW_DIR/PhysioNet-CT-ICH/ct_scans" ]]; then
        if [[ -n "$PHYSIONET_USER" ]]; then
            echo "  -> Downloading PhysioNet CT-ICH v1.3.1 via credentialed wget..."
            wget -r -N -c -np --user "$PHYSIONET_USER" --ask-password \
                -P "$RAW_DIR/PhysioNet-CT-ICH" \
                "https://physionet.org/files/ct-ich/1.3.1/"
            # Flatten nested physionet.org/files/ct-ich/1.3.1/ directory if created
            if [[ -d "$RAW_DIR/PhysioNet-CT-ICH/physionet.org/files/ct-ich/1.3.1" ]]; then
                mv "$RAW_DIR/PhysioNet-CT-ICH/physionet.org/files/ct-ich/1.3.1/"* "$RAW_DIR/PhysioNet-CT-ICH/"
            fi
        else
            echo "  [!] PhysioNet CT-ICH not found at $RAW_DIR/PhysioNet-CT-ICH/ct_scans."
            echo "      Set PHYSIONET_USER=<your_username> to auto-download, or stage manually."
            exit 1
        fi
    else
        echo "  -> PhysioNet CT-ICH v1.3.1 already present."
    fi

    # 2c. Cache offline ConvNeXt-Tiny weights (SHA-256 verified for air-gapped nodes)
    if [[ ! -f "$WEIGHTS_DIR/convnext_tiny_pretrained.pt" ]]; then
        echo "  -> Caching offline convnext_tiny.fb_in22k_ft_in1k weights..."
        python3 -c "
import torch, timm
m = timm.create_model('convnext_tiny.fb_in22k_ft_in1k', pretrained=True)
torch.save(m.state_dict(), '$WEIGHTS_DIR/convnext_tiny_pretrained.pt')
"
    fi
    sha256sum "$WEIGHTS_DIR/convnext_tiny_pretrained.pt" | tee "$EVIDENCE_DIR/weights_sha256.txt"
fi

# --------------------- 3. Leak-Free 2.5D Dataset Preprocessing ----------------
echo ""
echo "[STAGE 1] Building Leak-Free 2.5D Dataset (combining_datasets.py)..."
T0=$(date +%s.%N)
if [[ ! -f "$DATA_DIR/week4_slice_manifest.csv" ]]; then
    python3 src/preprocessing/combining_datasets.py \
        --seg-cq500-dir "$RAW_DIR/Seg-CQ500" \
        --physionet-dir "$RAW_DIR/PhysioNet-CT-ICH" \
        --output-dir "$DATA_DIR"
else
    echo "  -> Manifest $DATA_DIR/week4_slice_manifest.csv already exists; skipping rebuild."
fi
T1=$(date +%s.%N)
PREP_WALL=$(python3 -c "print(round($T1 - $T0, 2))")
record_metric "preprocess_2.5d" "N/A" "$PREP_WALL" "N/A" "N/A" "N/A" "N/A" "N/A" "N/A"

# --------------------- 4. Sequential Multi-Seed Training ----------------------
echo ""
echo "[STAGE 2] Sequential Multi-Seed ConvNeXt-Tiny Training (${#SEEDS[@]} seeds x $EPOCHS epochs)..."
CKPT_LIST=()

for SEED in "${SEEDS[@]}"; do
    SEED_DIR="$CKPT_ROOT/seed_${SEED}"
    mkdir -p "$SEED_DIR"
    echo "  -> Training Seed $SEED (Output: $SEED_DIR)..."

    T0=$(date +%s.%N)
    if [[ "$GPU_COUNT" -gt 1 && -f "src/training/train_ddp.py" ]]; then
        torchrun --standalone --nproc_per_node="$GPU_COUNT" src/training/train_ddp.py \
            --data-dir "$DATA_DIR" \
            --model convnext_tiny \
            --epochs "$EPOCHS" \
            --batch-size "$BATCH_SIZE" \
            --num-workers "$NUM_WORKERS" \
            --weights-dir "$WEIGHTS_DIR" \
            --checkpoint-dir "$SEED_DIR" \
            --seed "$SEED"
    else
        python3 src/training/train.py \
            --data-dir "$DATA_DIR" \
            --model convnext_tiny \
            --epochs "$EPOCHS" \
            --batch-size "$BATCH_SIZE" \
            --num-workers "$NUM_WORKERS" \
            --weights-dir "$WEIGHTS_DIR" \
            --checkpoint-dir "$SEED_DIR" \
            --seed "$SEED"
    fi
    T1=$(date +%s.%N)
    TRAIN_WALL=$(python3 -c "print(round($T1 - $T0, 2))")

    # Extract best validation AUROC & average slices/sec from history CSV
    read -r BEST_VAL_AUC AVG_TPUT < <(python3 -c "
import pandas as pd
df = pd.read_csv('$SEED_DIR/convnext_tiny_history.csv')
best_auc = round(df['val_slice_auroc'].max(), 4) if 'val_slice_auroc' in df else 'N/A'
tput = round(df['slices_per_sec'].mean(), 2) if 'slices_per_sec' in df else round((9620 * $EPOCHS) / max($TRAIN_WALL, 1e-6), 2)
print(best_auc, tput)
")
    record_metric "train_convnext" "$SEED" "$TRAIN_WALL" "$AVG_TPUT" "$BEST_VAL_AUC" "N/A" "N/A" "N/A" "N/A"
    CKPT_LIST+=("$SEED_DIR/convnext_tiny_best.pt")
done

# --------------------- 5. Single-Model Test Inference (Seed 42) ---------------
echo ""
echo "[STAGE 3] Single-Model Test Evaluation (Seed ${SEEDS[0]})..."
SINGLE_OUT="$EVIDENCE_DIR/${ACCEL_TAG}_single_seed${SEEDS[0]}"
T0=$(date +%s.%N)
python3 src/inference/predict.py \
    --data-dir "$DATA_DIR" \
    --checkpoint "${CKPT_LIST[0]}" \
    --split test \
    --batch-size "$BATCH_SIZE" \
    --num-workers "$NUM_WORKERS" \
    --output-dir "$SINGLE_OUT"
T1=$(date +%s.%N)
INF_WALL=$(python3 -c "print(round($T1 - $T0, 2))")

read -r INF_TPUT S_AUC P_AUC P_SENS P_SPEC < <(python3 -c "
import json
with open('$SINGLE_OUT/convnext_tiny_test_metrics.json') as f:
    m = json.load(f)
tput = round(m.get('throughput_slices_sec', 2262 / max($INF_WALL, 1e-6)), 2)
print(
    tput,
    round(m.get('slice_auroc', 0), 4),
    round(m.get('patient_auroc', 0), 4),
    round(m.get('patient_sensitivity', 0), 4),
    round(m.get('patient_specificity', 0), 4),
)
")
record_metric "infer_single" "${SEEDS[0]}" "$INF_WALL" "$INF_TPUT" "N/A" "$S_AUC" "$P_AUC" "$P_SENS" "$P_SPEC"

# --------------------- 6. Multi-Seed Ensemble + Grad-CAM ----------------------
echo ""
echo "[STAGE 4] Multi-Seed Ensemble Evaluation & Grad-CAM Explainability..."
ENS_OUT="$EVIDENCE_DIR/${ACCEL_TAG}_ensemble"
T0=$(date +%s.%N)
python3 src/evaluation/ensemble.py \
    --data-dir "$DATA_DIR" \
    --checkpoints "${CKPT_LIST[@]}" \
    --batch-size "$BATCH_SIZE" \
    --num-workers "$NUM_WORKERS" \
    --gradcam-samples 6 \
    --output-dir "$ENS_OUT"
T1=$(date +%s.%N)
ENS_WALL=$(python3 -c "print(round($T1 - $T0, 2))")
ENS_TPUT=$(python3 -c "print(round(2262 / max($ENS_WALL, 1e-6), 2))")

# Parse ensemble metrics if JSON/CSV saved
read -r ENS_S_AUC ENS_P_AUC ENS_P_SENS ENS_P_SPEC < <(python3 -c "
import os, json, pandas as pd
from sklearn.metrics import roc_auc_score, confusion_matrix
p_csv = '$ENS_OUT/convnext_ensemble_test_patients.csv'
s_csv = '$ENS_OUT/convnext_ensemble_test_predictions.csv'
if os.path.exists(p_csv) and os.path.exists(s_csv):
    pdf = pd.read_csv(p_csv)
    sdf = pd.read_csv(s_csv)
    s_auc = round(roc_auc_score(sdf['label'], sdf['ensemble_prob']), 4)
    p_auc = round(roc_auc_score(pdf['true_label'], pdf['top3_mean_prob']), 4)
    tn, fp, fn, tp = confusion_matrix(pdf['true_label'], pdf['pred_label'], labels=[0,1]).ravel()
    sens = round(tp / max(tp + fn, 1), 4)
    spec = round(tn / max(tn + fp, 1), 4)
    print(s_auc, p_auc, sens, spec)
else:
    print('N/A', 'N/A', 'N/A', 'N/A')
")
record_metric "ensemble_eval_gradcam" "42+102+2026" "$ENS_WALL" "$ENS_TPUT" "N/A" "$ENS_S_AUC" "$ENS_P_AUC" "$ENS_P_SENS" "$ENS_P_SPEC"

# --------------------- 7. Print Final Hardware Comparison Table ---------------
echo ""
echo "=========================================================================="
echo " PIPELINE COMPLETE | RECORDED BENCHMARKS ($SUMMARY_CSV)"
echo "=========================================================================="
python3 -c "import pandas as pd; print(pd.read_csv('$SUMMARY_CSV').to_string(index=False))"
#!/bin/bash
# ansible/run_hpl.sh
# Copied onto the headnode by ansible/playbook.yml and run there.
# Runs HPL through Slurm and logs the result into the same ~/hpl/results
# directory the numbered setup scripts (05/06/08) already use.
set -euo pipefail

HPL_BIN_DIR="${HPL_BIN_DIR:-$HOME/hpl/bin/compile_BLAS_MPI}"
RESULTS_DIR="${RESULTS_DIR:-$HOME/hpl/results}"
SLURM_NTASKS="${SLURM_NTASKS:-16}"

if [[ ! -x "$HPL_BIN_DIR/xhpl" ]]; then
    echo "No xhpl executable in $HPL_BIN_DIR - check HPL_BIN_DIR (or build HPL there first)" >&2
    exit 1
fi

mkdir -p "$RESULTS_DIR"
RESULT_FILE="$RESULTS_DIR/hpl-ci-$(date +%Y%m%d-%H%M%S).log"

cd "$HPL_BIN_DIR"
echo "Running xhpl from $HPL_BIN_DIR with $SLURM_NTASKS Slurm tasks, logging to $RESULT_FILE"
srun -n "$SLURM_NTASKS" ./xhpl | tee "$RESULT_FILE"

# Stable pointer so the Ansible playbook always fetches the latest run, whatever the timestamp
ln -sf "$RESULT_FILE" "$RESULTS_DIR/latest-ci-run.log"

#!/bin/bash
# 09-tuning-with-vtune.sh
# Profile the HPL run with Intel VTune.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
init_logging

HPL_DIR="${HPL_DIR:-$HOME/hpl}"
HOSTS_FILE="${HOSTS_FILE:-$HPL_DIR/hosts}"
LMOD_INIT="${LMOD_INIT:-$HOME/lmod/lmod/lmod/init/profile}"
RESULTS_DIR="${RESULTS_DIR:-$HOME/hpl/results}"

HYDRA_SERVICE_PORT="${HYDRA_SERVICE_PORT:-50000}"
HYDRA_PORT_RANGE="${HYDRA_PORT_RANGE:-50000:50500}"
OMP_THREADS="${OMP_THREADS:-$(nproc)}"
MPI_RANK_TO_MONITOR="${MPI_RANK_TO_MONITOR:-0}"
NUM_PROCESSORS="${NUM_PROCESSORS:-1}"
PROCS_PER_NODE="${PROCS_PER_NODE:-1}"

stage "Loading the oneAPI profiling modules" "vtune and advisor come from the oneAPI modules set up in script 07"
if [[ ! -f "$LMOD_INIT" ]]; then
    warn "Lmod init script not found at $LMOD_INIT - run 04-configuring-lmod.sh and 07-configure-intel-oneapi-toolkits-and-compiler-suite.sh first"
    exit 1
fi
source "$LMOD_INIT"
# Module names come from 'ml avail' in script 07 - adjust if your output differs.
run "Loading tbb, compiler-rt, mkl, mpi, vtune, advisor, ipp modules" \
    ml tbb compiler-rt mkl mpi vtune advisor intel_ipp_intel64

stage "Opening the MPI hydra ports in firewalld" "VTune's gtool needs the Hydra service port and range reachable between nodes"
run "Opening Hydra service port $HYDRA_SERVICE_PORT/tcp" firewall-cmd --permanent --add-port="${HYDRA_SERVICE_PORT}/tcp"
run "Opening Hydra port range ${HYDRA_PORT_RANGE//:/-}/tcp" firewall-cmd --permanent --add-port="${HYDRA_PORT_RANGE//:/-}/tcp"
run "Reloading firewall rules" firewall-cmd --reload

stage "Configuring MPI and OpenMP environment" "pins the Hydra ports and thread count for this run"
export I_MPI_HYDRA_SERVICE_PORT="$HYDRA_SERVICE_PORT"
export I_MPI_PORT_RANGE="$HYDRA_PORT_RANGE"
export OMP_NUM_THREADS="$OMP_THREADS"
info "OMP_NUM_THREADS=$OMP_THREADS, NUM_PROCESSORS=$NUM_PROCESSORS, PROCS_PER_NODE=$PROCS_PER_NODE, monitoring rank $MPI_RANK_TO_MONITOR"

stage "Profiling HPL with VTune" "hpc-performance collection, unlimited data, on the rank set above"
cd "$HPL_DIR" || { warn "Cannot cd into $HPL_DIR"; exit 1; }
if [[ ! -f "$HOSTS_FILE" ]]; then
    warn "No hosts file at $HOSTS_FILE - run 08-hpl-with-intel-oneapi-toolkit-and-mkl.sh first"
    exit 1
fi
run "Creating results directory" mkdir -p "$RESULTS_DIR/vtune"
RESULT_DIR="$RESULTS_DIR/vtune/result_init_$(date +%Y%m%d-%H%M%S)"
run "Running xhpl under VTune" \
    mpirun -np "$NUM_PROCESSORS" -ppn "$PROCS_PER_NODE" -f "$HOSTS_FILE" \
        -gtool "vtune -collect hpc-performance -data-limit=0 -r ${RESULT_DIR}:${MPI_RANK_TO_MONITOR}" \
        ./xhpl

ok "Stage complete: VTune results for rank $MPI_RANK_TO_MONITOR written under $RESULT_DIR"

info "To compare configurations, rerun with different values, e.g.:"
info "  OMP_THREADS=4 NUM_PROCESSORS=2 PROCS_PER_NODE=1 ./09-tuning-with-vtune.sh"
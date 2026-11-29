#!/bin/bash
# 08-hpl-with-intel-oneapi-toolkit-and-mkl.sh
# Build HPL against Intel's compilers and MKL, then run it across the cluster.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
init_logging

HPL_DIR="${HPL_DIR:-$HOME/hpl}"
HOSTS_FILE="${HOSTS_FILE:-$HPL_DIR/hosts}"
COMPUTE_NODES="${COMPUTE_NODES:-computenode01 computenode02}"
SLOTS_PER_NODE="${SLOTS_PER_NODE:-1}"
LMOD_INIT="${LMOD_INIT:-$HOME/lmod/lmod/lmod/init/profile}"
RESULTS_DIR="${RESULTS_DIR:-$HOME/hpl/results}"

stage "Loading the oneAPI compiler modules" "mpiicx and MKL come from the oneAPI modules set up in script 07"
if [[ ! -f "$LMOD_INIT" ]]; then
    warn "Lmod init script not found at $LMOD_INIT - run 04-configuring-lmod.sh and 07-configure-intel-oneapi-toolkits-and-compiler-suite.sh first"
    exit 1
fi
source "$LMOD_INIT"
# Module names come from 'ml avail' in script 07 - adjust if your output differs.
run "Loading compiler and mkl modules" ml compiler mkl mpi

stage "Writing the HPL Make.Linux_Intel64 config" "generated inline from the HPL setup template, no editor needed"
cd "$HPL_DIR" || { warn "Cannot cd into $HPL_DIR"; exit 1; }
if [[ ! -f setup/Make.Linux_Intel64 ]]; then
    warn "setup/Make.Linux_Intel64 not found in $HPL_DIR - check the HPL source tree"
    exit 1
fi
cp setup/Make.Linux_Intel64 ./Make.Linux_Intel64
sed -i \
    -e "s|^CC .*|CC       = mpiicx|" \
    -e "s|^OMP_DEFS .*|OMP_DEFS = -qopenmp|" \
    -e "s|^CCFLAGS .*|CCFLAGS  = \$(HPL_DEFS) -O3 -w -ansi-alias -z noexecstack -z relro -z now -Wall|" \
    ./Make.Linux_Intel64

stage "Building HPL" "arch=Linux_Intel64 picks up the config written above"
run "Compiling HPL" make arch=Linux_Intel64

stage "Writing the MPI hosts file" "one slot per compute node - adjust SLOTS_PER_NODE above if a node has more cores to offer"
info "Writing $HOSTS_FILE for: $COMPUTE_NODES"
: > "$HOSTS_FILE"
for node in $COMPUTE_NODES; do
    echo "$node slots=$SLOTS_PER_NODE" >> "$HOSTS_FILE"
done
cat "$HOSTS_FILE"

stage "Installing NUMA/topology tooling" "useful context when interpreting benchmark results"
run "Installing numactl and hwloc" dnf -y install numactl hwloc hwloc-libs hwloc-gui

stage "Recording the node's memory layout and topology" "kept per run so topology changes don't silently invalidate old results"
TOPO_DIR="$RESULTS_DIR/topology"
run "Creating $TOPO_DIR" mkdir -p "$TOPO_DIR"
TOPO_FILE="$TOPO_DIR/topology-$(date +%Y%m%d-%H%M%S).png"
run "Rendering topology to $TOPO_FILE" lstopo "$TOPO_FILE"
ln -sf "$TOPO_FILE" "$TOPO_DIR/latest-memory-layout-and-topology.png"

stage "Running HPL across the cluster" "2 ranks, one per compute node, per the hosts file above"
run "Creating results directory" mkdir -p "$RESULTS_DIR"
RESULT_FILE="$RESULTS_DIR/hpl-intel-mkl-$(date +%Y%m%d-%H%M%S).log"
if mpirun -np 2 --hostfile "$HOSTS_FILE" ./xhpl | tee "$RESULT_FILE"; then
    ok "xhpl finished, output saved to $RESULT_FILE"
else
    warn "xhpl exited with an error, check $RESULT_FILE"
    exit 1
fi

ok "Stage complete: HPL built with Intel oneAPI/MKL, benchmarked across: $COMPUTE_NODES"
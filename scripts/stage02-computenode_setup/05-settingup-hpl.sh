#!/bin/bash
# 05-settingup-hpl.sh
# Build a quick HPL benchmark using the distro's OpenMPI and OpenBLAS packages.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
init_logging

HPL_DIR="${HPL_DIR:-$HOME/hpl/bin/cyberops}"
HPL_NS="${HPL_NS:-22000}"
HPL_NB="${HPL_NB:-164}"
OPENMPI_BIN="${OPENMPI_BIN:-/usr/lib64/openmpi/bin}"
RESULTS_DIR="${RESULTS_DIR:-$HOME/hpl/results}"

stage "Installing OpenMPI, OpenBLAS and the build toolchain" "repo packages, good for a first benchmark before building anything from source"
run "Updating package metadata" dnf -y update
run "Enabling the CRB repo" dnf config-manager --set-enabled crb
run "Installing OpenMPI, OpenBLAS, gcc, make" dnf -y install openmpi openmpi-devel openblas openblas-devel gcc gcc-c++ make wget

stage "Preparing the HPL working directory" "HPL.dat and xhpl live together here"
run "Creating $HPL_DIR" mkdir -p "$HPL_DIR"
cd "$HPL_DIR" || { warn "Cannot cd into $HPL_DIR"; exit 1; }

if [[ ! -f HPL.dat ]]; then
    warn "No HPL.dat found in $HPL_DIR. Copy the one that ships with your HPL build here, then rerun this script."
    exit 1
fi

stage "Tuning HPL.dat" "sets problem size (Ns) and block size (NBs) without opening an editor"
info "Setting Ns=$HPL_NS, NBs=$HPL_NB"
sed -i -E \
    -e "s/^[0-9]+ +Ns.*/${HPL_NS}                    Ns/" \
    -e "s/^[0-9]+ +NBs.*/${HPL_NB}                      NBs/" \
    HPL.dat

stage "Exporting the OpenMPI path" "the distro package doesn't put mpirun on PATH by default"
export PATH="$OPENMPI_BIN:$PATH"
ensure_line "$HOME/.bashrc" "export PATH=$OPENMPI_BIN:\$PATH"

stage "Running the HPL benchmark" "single node, records the GFLOPs score for comparison against later runs"
if [[ ! -x ./xhpl ]]; then
    warn "No xhpl executable in $HPL_DIR - build HPL here first"
    exit 1
fi
run "Creating results directory" mkdir -p "$RESULTS_DIR"
RESULT_FILE="$RESULTS_DIR/hpl-$(date +%Y%m%d-%H%M%S).log"
info "Logging benchmark output to $RESULT_FILE"
if ./xhpl | tee "$RESULT_FILE"; then
    ok "xhpl finished, output saved to $RESULT_FILE"
else
    warn "xhpl exited with an error, check $RESULT_FILE"
    exit 1
fi

GFLOPS=$(grep -oE '[0-9]+\.[0-9]+e[+-][0-9]+' "$RESULT_FILE" | tail -1)
if [[ -n "$GFLOPS" ]]; then
    ok "Benchmark score: $GFLOPS GFLOPs"
else
    warn "Could not parse a GFLOPs score out of $RESULT_FILE, check it manually"
fi

ok "Stage complete: HPL benchmarked in $HPL_DIR, results logged under $RESULTS_DIR"
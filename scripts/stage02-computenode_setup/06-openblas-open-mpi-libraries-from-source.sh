#!/bin/bash
# 06-openblas-open-mpi-libraries-from-source.sh
# Build OpenBLAS and OpenMPI from source, then compile HPL against them.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
init_logging

SRC_DIR="${SRC_DIR:-$HOME/src}"
OPENBLAS_PREFIX="${OPENBLAS_PREFIX:-$HOME/opt/openblas}"
OPENMPI_PREFIX="${OPENMPI_PREFIX:-$HOME/opt/openmpi}"
OPENMPI_VERSION="${OPENMPI_VERSION:-4.1.4}"
HPL_DIR="${HPL_DIR:-$HOME/hpl}"
HPL_ARCH="${HPL_ARCH:-native}"   # override to e.g. cascadelake if you've confirmed the CPU family with lscpu
HPL_PS="${HPL_PS:-1}"
HPL_QS="${HPL_QS:-1}"
HPL_NS="${HPL_NS:-21976}"
HPL_NB="${HPL_NB:-164}"
RESULTS_DIR="${RESULTS_DIR:-$HOME/hpl/results}"

run "Creating $SRC_DIR" mkdir -p "$SRC_DIR"

stage "Installing the build toolchain" "gfortran and git are needed to build OpenBLAS and OpenMPI from source"
run "Installing Development Tools group" dnf -y group install "Development Tools"
run "Installing gfortran, git, gcc, wget" dnf -y install gfortran git gcc wget

stage "Checking this node's CPU" "informational - confirm before overriding HPL_ARCH above with a specific microarchitecture"
run "Reporting CPU model" bash -c "lscpu | grep -E 'Model name|Architecture'"

stage "Building OpenBLAS from source" "installs into $OPENBLAS_PREFIX"
if [[ -d "$SRC_DIR/OpenBLAS/.git" ]]; then
    info "$SRC_DIR/OpenBLAS already exists, skipping clone"
else
    run "Cloning OpenBLAS" git clone https://github.com/xianyi/OpenBLAS.git "$SRC_DIR/OpenBLAS"
fi
cd "$SRC_DIR/OpenBLAS" || { warn "Cannot cd into $SRC_DIR/OpenBLAS"; exit 1; }
if [[ -f "$OPENBLAS_PREFIX/lib/libopenblas.a" ]]; then
    info "OpenBLAS already built and installed at $OPENBLAS_PREFIX, skipping"
else
    run "Building OpenBLAS" make -j"$(nproc)"
    run "Installing OpenBLAS to $OPENBLAS_PREFIX" make install PREFIX="$OPENBLAS_PREFIX"
fi

stage "Building OpenMPI from source" "installs into $OPENMPI_PREFIX"
OPENMPI_TARBALL="openmpi-${OPENMPI_VERSION}.tar.gz"
OPENMPI_SRC_DIR="$SRC_DIR/openmpi-${OPENMPI_VERSION}"
cd "$SRC_DIR" || { warn "Cannot cd into $SRC_DIR"; exit 1; }
if [[ -f "$OPENMPI_TARBALL" ]]; then
    info "$OPENMPI_TARBALL already downloaded, skipping"
else
    run "Downloading OpenMPI $OPENMPI_VERSION" wget "https://download.open-mpi.org/release/open-mpi/v${OPENMPI_VERSION%.*}/${OPENMPI_TARBALL}"
fi
if [[ -d "$OPENMPI_SRC_DIR" ]]; then
    info "$OPENMPI_SRC_DIR already extracted, skipping"
else
    run "Extracting $OPENMPI_TARBALL" tar xf "$OPENMPI_TARBALL"
fi
cd "$OPENMPI_SRC_DIR" || { warn "Cannot cd into $OPENMPI_SRC_DIR"; exit 1; }
if [[ -x "$OPENMPI_PREFIX/bin/mpicc" ]]; then
    info "OpenMPI already built and installed at $OPENMPI_PREFIX, skipping"
else
    info "Compiling with -march=$HPL_ARCH -mtune=native (override HPL_ARCH above if this is wrong for the node)"
    run "Configuring OpenMPI" env CFLAGS="-Ofast -march=$HPL_ARCH -mtune=native" ./configure --prefix="$OPENMPI_PREFIX" --enable-mpi1-compatibility
    run "Building OpenMPI" make -j"$(nproc)"
    run "Installing OpenMPI" make install
fi

stage "Adding OpenMPI to PATH" "mpicc and mpirun need to be found without a full path every time"
export MPI_HOME="$OPENMPI_PREFIX"
export PATH="$MPI_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$MPI_HOME/lib:$LD_LIBRARY_PATH"
ensure_line "$HOME/.bashrc" "export MPI_HOME=$OPENMPI_PREFIX"
ensure_line "$HOME/.bashrc" "export PATH=\$MPI_HOME/bin:\$PATH"
ensure_line "$HOME/.bashrc" "export LD_LIBRARY_PATH=\$MPI_HOME/lib:\$LD_LIBRARY_PATH"

stage "Writing the HPL Make.compile_BLAS_MPI config" "generated inline from the Make.CYBEROPS template, no editor needed"
cd "$HPL_DIR" || { warn "Cannot cd into $HPL_DIR"; exit 1; }
if [[ ! -f Make.CYBEROPS ]]; then
    warn "Make.CYBEROPS not found in $HPL_DIR - copy your HPL source tree here first"
    exit 1
fi
MAKEFILE=Make.compile_BLAS_MPI
info "Writing $HPL_DIR/$MAKEFILE"
cp Make.CYBEROPS "$MAKEFILE"
# Patch just the variables that need to point at the libraries built above,
# leaving the rest of the template (rules, suffixes, etc.) untouched.
sed -i \
    -e "s|^ARCH .*|ARCH         = compile_BLAS_MPI|" \
    -e "s|^MPdir .*|MPdir        = $OPENMPI_PREFIX|" \
    -e "s|^MPinc .*|MPinc        = -I\$(MPdir)/include|" \
    -e "s|^MPlib .*|MPlib        = \$(MPdir)/lib/libmpi.so|" \
    -e "s|^LAdir .*|LAdir        = $OPENBLAS_PREFIX|" \
    -e "s|^LAinc .*|LAinc        = |" \
    -e "s|^LAlib .*|LAlib        = \$(LAdir)/lib/libopenblas.a|" \
    -e "s|^CC .*|CC           = mpicc|" \
    -e "s|^CCFLAGS .*|CCFLAGS      = \$(HPL_DEFS) -O3 -march=$HPL_ARCH -mtune=$HPL_ARCH -fopenmp -fomit-frame-pointer -funroll-loops -W -Wall|" \
    -e "s|^LDFLAGS .*|LDFLAGS      = -O3 -fopenmp|" \
    -e "s|^LINKER .*|LINKER       = \$(CC)|" \
    "$MAKEFILE"

stage "Building HPL" "run 'make clean arch=compile_BLAS_MPI' first if you edit $MAKEFILE and rebuild"
run "Compiling HPL" make arch=compile_BLAS_MPI

stage "Tuning HPL.dat" "sets Ps, Qs, Ns and NBs for a single-node run"
BIN_DIR="$HPL_DIR/bin/compile_BLAS_MPI"
cd "$BIN_DIR" || { warn "Cannot cd into $BIN_DIR"; exit 1; }
if [[ ! -f HPL.dat ]]; then
    warn "No HPL.dat in $BIN_DIR after the build - check the HPL source tree"
    exit 1
fi
sed -i -E \
    -e "s/^[0-9]+ +Ns.*/${HPL_NS}                    Ns/" \
    -e "s/^[0-9]+ +NBs.*/${HPL_NB}                      NBs/" \
    -e "s/^[0-9]+ +Ps.*/${HPL_PS}                        Ps/" \
    -e "s/^[0-9]+ +Qs.*/${HPL_QS}                        Qs/" \
    HPL.dat

stage "Running the benchmark" "logs the run so scores can be compared across configurations"
run "Creating results directory" mkdir -p "$RESULTS_DIR"
RESULT_FILE="$RESULTS_DIR/hpl-source-build-$(date +%Y%m%d-%H%M%S).log"
if ./xhpl | tee "$RESULT_FILE"; then
    ok "xhpl finished, output saved to $RESULT_FILE"
else
    warn "xhpl exited with an error, check $RESULT_FILE"
    exit 1
fi

ok "Stage complete: OpenBLAS at $OPENBLAS_PREFIX, OpenMPI at $OPENMPI_PREFIX, HPL built and benchmarked"
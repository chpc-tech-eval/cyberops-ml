#!/bin/bash
# 04-configuring-lmod.sh
# Build Lmod from source and make "ml" available in every login shell on this node.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
init_logging

LMOD_PREFIX="${LMOD_PREFIX:-$HOME/lmod}"
LMOD_SRC_DIR="${LMOD_SRC_DIR:-$HOME/src/Lmod}"
PROFILE_D_FILE=/etc/profile.d/zz-lmod.sh

stage "Installing Lmod build prerequisites" "Lmod needs Tcl and Lua, plus the usual compiler toolchain"
run "Enabling EPEL repository" dnf -y install epel-release
run "Installing git, gcc, make" dnf -y install git gcc make
run "Installing Tcl dependencies" dnf -y install tcl-devel tcl tcllib bc
run "Installing Lua dependencies" dnf -y install lua lua-posix lua-term
run "Installing lua-devel from the devel repo" dnf --enablerepo=devel -y install lua-devel

stage "Fetching Lmod source" "cloning once; reruns reuse the existing checkout"
if [[ -d "$LMOD_SRC_DIR/.git" ]]; then
    info "$LMOD_SRC_DIR already exists, skipping clone"
else
    run "Cloning Lmod from GitHub" git clone https://github.com/TACC/Lmod.git "$LMOD_SRC_DIR"
fi

stage "Building and installing Lmod" "installs into $LMOD_PREFIX, no root needed below that path"
cd "$LMOD_SRC_DIR" || { warn "Cannot cd into $LMOD_SRC_DIR"; exit 1; }
run "Configuring Lmod (prefix=$LMOD_PREFIX)" ./configure --prefix="$LMOD_PREFIX"
run "Building Lmod" make -j"$(nproc)"
run "Installing Lmod" make install

# NOTE: on Rocky 9.3 this build can fail looking for lua.h. If it does, the usual fix
# is installing Lmod from the EPEL package instead ('dnf -y install Lmod') and skipping
# the source build above - this script does not attempt that automatically.

stage "Wiring Lmod into the shell" "every login shell on this node should get 'ml' automatically"
LMOD_INIT=$(find "$LMOD_PREFIX" -path '*/init/profile' -print -quit 2>/dev/null)
if [[ -z "$LMOD_INIT" ]]; then
    warn "Could not find Lmod's init/profile under $LMOD_PREFIX after install"
    exit 1
fi
info "Found Lmod init script: $LMOD_INIT"
info "Writing $PROFILE_D_FILE"
cat > "$PROFILE_D_FILE" <<EOF
# Written by 04-configuring-lmod.sh - loads Lmod for every login shell
if [ -f "$LMOD_INIT" ]; then
    source "$LMOD_INIT"
fi
EOF
chmod 644 "$PROFILE_D_FILE"

stage "Verifying the install" "confirms ml is callable, not just that the files exist"
source "$LMOD_INIT"
run "Checking module command" ml --version

ok "Stage complete: Lmod installed at $LMOD_PREFIX, loaded for every shell via $PROFILE_D_FILE"
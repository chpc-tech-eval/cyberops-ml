#!/bin/bash
# 07-configure-intel-oneapi-toolkits-and-compiler-suite.sh
# Install the Intel oneAPI toolkit and expose it to Lmod as modules.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
init_logging

ONEAPI_VERSION="${ONEAPI_VERSION:-2026.1.0.192}"
ONEAPI_URL="${ONEAPI_URL:-https://registrationcenter-download.intel.com/akdlm/IRC_NAS/33cb2a22-ddf1-4aa9-8d68-1f5a118acaf2/intel-oneapi-toolkit-${ONEAPI_VERSION}_offline.sh}"
ONEAPI_INSTALLER="$HOME/intel-oneapi-toolkit-${ONEAPI_VERSION}_offline.sh"
ONEAPI_ROOT="$HOME/intel/oneapi"
MODULEFILES_DIR="$HOME/modulefiles"
LMOD_INIT="${LMOD_INIT:-$HOME/lmod/lmod/lmod/init/profile}"
PROFILE_D_FILE=/etc/profile.d/zz-lmod.sh

stage "Installing installer dependencies" "the offline oneAPI installer needs these even run headless"
run "Installing installer prerequisites" dnf -y install libdrm gtk3 libnotify xdg-utils libxcb mesa-libgbm at-spi2-core

stage "Downloading the Intel oneAPI toolkit installer" "version $ONEAPI_VERSION - override ONEAPI_VERSION/ONEAPI_URL above for a different release"
if [[ -f "$ONEAPI_INSTALLER" ]]; then
    info "$ONEAPI_INSTALLER already downloaded, skipping"
else
    run "Downloading installer" wget -O "$ONEAPI_INSTALLER" "$ONEAPI_URL"
fi
run "Making installer executable" chmod +x "$ONEAPI_INSTALLER"

stage "Running the oneAPI installer" "offline, non-interactive, EULA pre-accepted"
if [[ -f "$ONEAPI_ROOT/setvars.sh" ]]; then
    info "oneAPI already installed at $ONEAPI_ROOT, skipping installer"
else
    run "Installing Intel oneAPI toolkit" "$ONEAPI_INSTALLER" -a --cli --eula accept
fi

stage "Loading the oneAPI environment for this script" "needed so modulefiles-setup.sh can see the installed components"
source "$ONEAPI_ROOT/setvars.sh"

stage "Generating Lmod modulefiles for oneAPI" "lets 'ml' load oneAPI compilers and libraries like any other module"
cd "$ONEAPI_ROOT" || { warn "Cannot cd into $ONEAPI_ROOT"; exit 1; }
run "Running modulefiles-setup.sh" ./modulefiles-setup.sh

stage "Making the oneAPI modules available to Lmod" "every login shell should see them, not just this one"
if [[ ! -f "$LMOD_INIT" ]]; then
    warn "Lmod init script not found at $LMOD_INIT - run 04-configuring-lmod.sh first"
    exit 1
fi
source "$LMOD_INIT"
run "Adding $MODULEFILES_DIR to the module path" ml use "$MODULEFILES_DIR"
ensure_line "$PROFILE_D_FILE" "module use $MODULEFILES_DIR"

stage "Verifying the modules" "confirms the generated modulefiles actually load"
run "Listing available modules" ml avail

ok "Stage complete: Intel oneAPI $ONEAPI_VERSION installed at $ONEAPI_ROOT, modules available via ml"
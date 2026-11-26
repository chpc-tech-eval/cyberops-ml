#!/bin/bash
# slurm-munge-client-setup.sh
# Run ON THE HEADNODE. Installs MUNGE on the headnode and every compute node,
# distributes the headnode's munge.key to each compute node, then installs
# and starts the Slurm client (slurmd) on each compute node from RPMs already
# built on the headnode (e.g. via `rpmbuild -ta slurm-$SLURM_VERSION.tar.bz2`).
#
# Requires: passwordless SSH (key-based) from the headnode to SSH_USER@each
# compute node, with passwordless sudo for SSH_USER there.

source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
init_logging

SLURM_VERSION="${SLURM_VERSION:?Set SLURM_VERSION, e.g.: SLURM_VERSION=23.11.6 ./slurm-munge-client-setup.sh}"
COMPUTE_NODES="${COMPUTE_NODES:-10.10.10.101 10.10.10.102}"
RPM_DIR="${RPM_DIR:-$HOME/rpmbuild/RPMS/x86_64}"
SSH_USER="${SSH_USER:-root}"

stage "Installing MUNGE on the headnode" "the headnode's munge.key is the one every node must share"
run dnf -y install munge munge-libs

if [[ ! -f /etc/munge/munge.key ]]; then
    warn "No /etc/munge/munge.key on the headnode - generate one (e.g. 'sudo /usr/sbin/mungekey') before rerunning"
    exit 1
fi

stage "Installing MUNGE on each compute node" "needs to be present before the key can be copied in"
for node in $COMPUTE_NODES; do
    run ssh "${SSH_USER}@${node}" sudo dnf -y install munge munge-libs
done

stage "Distributing the MUNGE key to every compute node" "same key everywhere, or nodes can't authenticate to each other"
for node in $COMPUTE_NODES; do
    run scp /etc/munge/munge.key "${SSH_USER}@${node}:/etc/munge/munge.key"
done

stage "Fixing MUNGE key ownership/permissions and starting munged on each compute node" "munged refuses to start if these are wrong"
for node in $COMPUTE_NODES; do
    run ssh "${SSH_USER}@${node}" sudo chown munge:munge /etc/munge/munge.key
    run ssh "${SSH_USER}@${node}" sudo chmod 400 /etc/munge/munge.key
    run ssh "${SSH_USER}@${node}" sudo systemctl enable --now munge
done

stage "Checking the Slurm client RPMs exist" "catch a missing rpmbuild output before copying anything out"
for pkg in slurm slurm-slurmd slurm-pam_slurm; do
    if ! compgen -G "$RPM_DIR/${pkg}-${SLURM_VERSION}"*.rpm > /dev/null; then
        warn "No RPM matching $RPM_DIR/${pkg}-${SLURM_VERSION}*.rpm - build Slurm $SLURM_VERSION with rpmbuild first"
        exit 1
    fi
done

stage "Installing the Slurm client on each compute node" "slurm, slurmd and pam_slurm packages"
for node in $COMPUTE_NODES; do
    info "Copying Slurm RPMs to $node"
    run ssh "${SSH_USER}@${node}" mkdir -p /tmp/slurm-rpms
    run scp "$RPM_DIR"/slurm-"${SLURM_VERSION}"*.rpm \
            "$RPM_DIR"/slurm-slurmd-"${SLURM_VERSION}"*.rpm \
            "$RPM_DIR"/slurm-pam_slurm-"${SLURM_VERSION}"*.rpm \
            "${SSH_USER}@${node}:/tmp/slurm-rpms/"
    run ssh "${SSH_USER}@${node}" sudo dnf -y localinstall /tmp/slurm-rpms/*.rpm
done

stage "Starting and enabling slurmd on each compute node" "makes the node available to the Slurm controller"
for node in $COMPUTE_NODES; do
    run ssh "${SSH_USER}@${node}" sudo systemctl enable --now slurmd
done

stage "Checking slurmd status on each compute node" "confirms the service actually came up, not just that the command returned"
for node in $COMPUTE_NODES; do
    if ssh "${SSH_USER}@${node}" systemctl is-active --quiet slurmd; then
        ok "slurmd is active on $node"
    else
        warn "slurmd is NOT active on $node - check: ssh ${SSH_USER}@${node} sudo journalctl -u slurmd"
    fi
done

ok "Stage complete: MUNGE key distributed and Slurm client running on: $COMPUTE_NODES"
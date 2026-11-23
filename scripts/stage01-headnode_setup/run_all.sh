#!/bin/bash
# run-all.sh - runs the stages in order and stops at the first failure.
set -e
cd "$(dirname "${BASH_SOURCE[0]}")"
for s in 01_headnode_base.sh 02_hosts_ssh.sh 03_ansible_setup.sh 04_sync_users.sh; do
    echo ">>> running $s"
    bash "$s"
done
echo ">>> all stages finished"
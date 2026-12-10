#!/bin/bash

#this is for the setup of the headnode to run slurm and other neccessary services
sudo dnf install chrony nfs-utils

#to allow ssh to work before doing changes
sudo firewall-cmd --permanent --add-service=ssh
sudo firewall-cmd --reload

#netwok time protocol
sudo systemctl enable chronyd
echo "allow 10.10.10.0/24" >> /etc/chrony,conf

sudo systemctl restart chronyd

#checking that there are no ntp clients before configuration
echo "=== Tracking ==="
tracking=$(sudo chronyc tracking 2>&1)
echo "$tracking"

# "Leap status : Normal" means the clock is synchronized
if echo "$tracking" | grep -q "Leap status *: Normal"; then
    echo "[OK] Clock is synchronized"
    sync_ok=0
else
    echo "[FAIL] Clock is not synchronized"
    sync_ok=1
fi

#checking to see if there are no clients 
echo
echo "=== Clients ==="
clients=$(sudo chronyc clients 2>&1)
echo "$clients"

client_count=$(echo "$clients" | awk 'NR>1 && NF>0' | wc -l)
if (( client_count == 0 )); then
    echo "[OK] No clients connected"
    client_ok=0
else
    echo "[FAIL] $client_count client(s) connected"
    client_ok=1
fi

echo
if (( sync_ok == 0 && client_ok == 0 )); then
    echo "RESULT: PASS"
    exit 0
else
    echo "RESULT: FAIL"
    exit 1

fi

#NFS
#working with firewalld to enable the incoming port 123 for ntp sync
sudo firewall-cmd --permanent --add-service=ntp
sudo firewall-cmd --reload

echo "allow 10.10.10.0/24" >> /etc/chrony.conf
sudo systemctl restart chronyd

sudo chronyc clients

#now is the time for  nftables
echo "/home    10.10.10.0/24(rw,async,no_subtree_check,no_root_squash)" | sudo tee /etc/exports

sudo firewall-cmd --permanent --add-service=nfs
sudo firewall-cmd --reload

#just to verify
sudo firewall-cmd --list-ports
sudo firewall-cmd --list-services
sudo firewall-cmd --list-all

#now to export the directory shares
sudo exportfs -ar
sudo systemctl enable nfs-server

#now using nfs to share ssh keys seamlessly
ssh-keygen -t ed25519

#generating the ssh key
# Generate an ED25519 SSH key non-interactively
set -euo pipefail

KEY="${HOME}/.ssh/id_ed25519"

if [[ -e "$KEY" ]]; then
    echo "Key already exists: $KEY (not overwriting)" >&2
    exit 1
fi

ssh-keygen -t ed25519 -f "$KEY" -N "" -q

#this will make all the nodes have the same authorized keys list to make accessing the nodes easy
cat ~/.ssh/id_ed25519.pub >> authorized_keys

# Add cluster hosts to /etc/hosts, skipping any already present
set -euo pipefail

HOSTS_FILE=/etc/hosts

ENTRIES=(
    "10.10.10.10     headnode"
    "10.10.10.101    computenode01"
    "10.10.10.102    computenode02"
)

for entry in "${ENTRIES[@]}"; do
    name=$(awk '{print $2}' <<< "$entry")
    if grep -qw "$name" "$HOSTS_FILE"; then
        echo "Skipping $name (already present)"
    else
        echo "$entry" | sudo tee -a "$HOSTS_FILE" >/dev/null
        echo "Added $name"
    fi
done

getent hosts headnode computenode01 computenode02

#ANSIBLE
#now to install ansible for system administration
sudo dnf install epel-release
sudo dnf install python ansible

#configuring the ansible invetory
# Write the Ansible-style INI inventory to ~/inventory
set -euo pipefail

# creating the varibles for the directories
PLAYBOOKS="$HOME/anisible-playbooks"
INVENTORY="$HOME/inventory"

if [[ -e "$INVENTORY" ]]; then
    cp "$INVENTORY" "$INVENTORY.bak"
    echo "Backed up existing file to $INVENTORY.bak"
fi

cat > "$INVENTORY" <<'EOF'
[head]
# Only the head node's IP or hostname, when you need strictly management tasks
10.10.10.100

[compute]
# List of all of your COMPUTE nodes
# Depending on your cluster design, your head node may also be compute
10.10.10.101
10.10.10.102
EOF

echo "Wrote $INVENTORY"

ansible -i ~/inventory all --list-hosts

# Check that all compute nodes respond to Ansible ping; report any that don't
set -uo pipefail


# making the actual directories
mkdir -p ~/ansible-playbooks

if ! command -v ansible >/dev/null 2>&1; then
    echo "ansible not found. Install it first." >&2
    exit 2
fi

output=$(ansible -i "$INVENTORY" compute -m ping 2>&1)
echo "$output"

# Hosts that reply show "SUCCESS", unreachable ones show "UNREACHABLE" and failed ones "FAILED"
down=$(grep -E 'UNREACHABLE|FAILED' <<< "$output" | awk '{print $1}' | sort -u)

if [[ -z "$down" ]]; then
    echo "[OK] All compute nodes are up and ready"
else
    echo "[FAIL] Compute nodes not ready:"
    echo "$down"

    # Send a message: write to the system log and the wall (all logged-in terminals)
    msg="Compute node(s) not ready: $(echo $down | tr '\n' ' ')"
    logger -t compute-check "$msg"
    wall "$msg" 2>/dev/null || true
fi


cat > "$PLAYBOOKS/create_sudo_users.yml" <<'EOF'
---
- hosts: all
  become: true
  vars:
    add_sudo_user: zmtshali
    del_user: unwittinguser

  tasks:

    - name: Ensure sudo user is present on system
      user:
        name: "{{ add_sudo_user }}"
        state: present
        groups: wheel
        append: true
        create_home: true

    - name: Remove user from system
      user:
        name: "{{ del_user }}"
        state: absent
        remove: yes
EOF


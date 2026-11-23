#!bin/bash 
# NB NOTE!!! know that we might as a team skip using slurm and just use openmpi directly to eliminate computational overhead
# remember to run this on the headnode only befor you go buckwild on the computenode
sudo dnf install epel-release

#munge install and dependencies 
sudo dnf config-manager --set-enabled crb
sudo dnf install munge munge-libs munge-devel

# munge configs
sudo /usr/sbin/create-munge-key -r
sudo chown munge:munge /etc/munge/munge.key
sudo chmod 600 /etc/munge/munge.key

# Using scp, copy the MUNGE key to your compute node to allow it to authenticate:
sudo cp /etc/munge/munge.key /tmp/munge.key && sudo chown user:user /tmp/munge.key


# Move the file to your compute node
scp /etc/munge/munge.key <compute_node_name_or_ip>:/etc/tmp/munge.key


# Move the file to the correct location
ssh computenode01@10.10.10.101 'sudo mv /tmp/munge.key /etc/munge/munge.key'
ssh computenode01@10.10.10.102 'sudo mv /tmp/munge.key /etc/munge/munge.key'

# if on one node node replace the host io with anouther node that is not the one you are running the script from
munge -n | ssh <different node hostname or ip> unmunge

sudo dnf install gcc openssl openssl-devel pam-devel numactl numactl-devel hwloc lua readline-devel ncurses-devel man2html libibmad libibumad rpm-build perl-Switch libssh2-devel mariadb-devel perl-ExtUtils-MakeMaker rrdtool-devel lua-devel hwloc-devel pmix pmix-devel dbus-devel

wget https://download.schedmd.com/slurm/

export VERSION=25.11.6

rpmbuild --define "_annobin_gcc_plugin %{nil}" --define "_with_pmix --with-pmix=/usr" -ta slurm-$VERSION.tar.bz2

udo dnf localinstall ~/rpmbuild/RPMS/x86_64/slurm-$VERSION*.rpm \
                        ~/rpmbuild/RPMS/x86_64/slurm-devel-$VERSION*.rpm \
                        ~/rpmbuild/RPMS/x86_64/slurm-example-configs-$VERSION*.rpm \
                        ~/rpmbuild/RPMS/x86_64/slurm-perlapi-$VERSION*.rpm \
                        ~/rpmbuild/RPMS/x86_64/slurm-slurmctld-$VERSION*.rpm

sudo cp /etc/slurm/slurm.conf.example /etc/slurm/slurm.conf

# Edit this file (/etc/slurm/slurm.conf) and set appropriate values for:

# ClusterName=      #Name of your cluster (whatever you want)
# ControlMachine=   #DNS name of the head node

# # Populate the node's specification at the bottom with the following lines:

# NodeName=<computenode> Sockets=<num_sockets> CoresPerSocket=<num_cpu_cores> ThreadsPerCore=<num_threads_per_core> State=UNKNOWN

# # Compute nodes then need to be grouped into partitions:

# PartitionName=debug Nodes=ALL Default=YES MaxTime=INFINITE State=UP

sudo mkdir -p /var/spool/slurm/ctld /var/spool/slurm/d /var/log/slurm
sudo chown -R slurm:slurm /var/spool/slurm/ctld /var/spool/slurm/d /var/log/slurm

# after this point go to the computenodes after this and setup and install the needed information with the script named `scripts/slurm_setup/slurnscheduler-client.sh` 

# then come back to the headnode and run the following to send data/configs to the computenodes

scp /etc/slurm/slurm.conf computenode01@10.10.10.101:/etc/slurm/slurm.conf
scp /etc/slurm/slurm.conf computenode01@10.10.10.102:/etc/slurm/slurm.conf

sudo mkdir -p /var/spool/slurm/d
sudo chown slurm:slurm /var/spool/slurm/d

# start slurm
sudo systemctl start slurmd
sudo systemctl enable slurmd

# verify that the slurm is working
sinfo

# verify that the configuration file is valid
# S:C:T column means "sockets, cores, threads"
sinfo -alN


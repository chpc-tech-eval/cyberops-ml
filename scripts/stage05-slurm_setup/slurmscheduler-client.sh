# Setup MUNGE:
sudo dnf install munge munge-libs

sudo scp /etc/munge/munge.key 10.10.10.101:/etc/munge/munge.key
sudo scp /etc/munge/munge.key 10.10.10.102:/etc/munge/munge.key

sudo chown munge:munge /etc/munge/munge.key
sudo chmod 400 /etc/munge/munge.key

# Install Slurm Client
sudo dnf localinstall ~/rpmbuild/RPMS/x86_64/slurm-$VERSION*.rpm \
    ~/rpmbuild/RPMS/x86_64/slurm-slurmd-$VERSION*.rpm \
    ~/rpmbuild/RPMS/x86_64/slurm-pam_slurm-$VERSION*.rpm

# Start and enable the slurmd service
sudo systemctl start slurmd
sudo systemctl enable slurmd
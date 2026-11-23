# Copy a setup configuration script to use as a template
cp setup/Make.Linux_Intel64 ./

# Edit the configuration file to make use of your Intel oneAPI Toolkit
nano Make.Linux_Intel64

# CC       = mpiicx
# OMP_DEFS = -qopenmp
# CCFLAGS  = $(HPL_DEFS) -O3 -w -ansi-alias -z noexecstack -z relro -z now -Wall

make arch=Linux_Intel64

# The slots value indicates the number of processes to run on each node.
# Adjust this number based on the number of CPU cores available on each node.
compute01 slots=1
compute02 slots=1

mpirun -np 2 --hostfile hosts ./xhpl

sudo dnf -y install numactl hwloc hwloc-libs hwloc-gui

lstopo ../logging_artifacts/latest-memory-layout-and-topology.png
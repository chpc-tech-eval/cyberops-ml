# Recompile HPL You must ensure the following Intel oneAPI modules are configure and loaded
ml tbb compiler-rt mkl mpi vtune advisor intel_ipp_intel64

# Should you have a firewall or security groups configured, ensure that you open the appropriate network ports:

# Take note of the relavant nodes where this is required
export I_MPI_HYDRA_SERVICE_PORT=<SERVICE_PORT> # ex: 50000
export I_MPI_PORT_RANGE=<PORT_RANGE> # ex: 50000:50500

# Configure the number of OpenMPI Threads that should spawn with the application:
export OMP_NUM_THREADS=<Threads_per_MPI_Rank>

# Run profiling tool
# template: mpirun -np <NUM_PROCESSORS> -ppn <PROCS_PER_NODE> -f <HOSTSFILE> -gtool "vtune -collect hpc-performance -data-limit=0 -r result_init:<MPI_RANK_TO_MONITOR>" ./xhpl
mpirun -np 1 -ppn 1 -f <HOSTSFILE> -gtool "vtune -collect hpc-performance -data-limit=0 -r result_init:<MPI_RANK_TO_MONITOR>" ./xhpl

# NOTE: Monitor the performance behavior for different configurations: Vary the <NUM_PROCS> vs <PROCS_PER_NODE> vs <NUM+_THREADS> and repeat the experiments
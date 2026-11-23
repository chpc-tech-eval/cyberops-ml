# DNF / YUM (RHEL, Rocky, Alma, Centos Stream)
sudo dnf group install "Development Tools"
sudo dnf install gfortran git gcc wget

# Fetch the source files from the GitHub repository
git clone https://github.com/xianyi/OpenBLAS.git
cd OpenBLAS

# Fetch and unpack the source files
wget https://download.open-mpi.org/release/open-mpi/v4.1/openmpi-4.1.4.tar.gz
tar xf openmpi-4.1.4.tar.gz
cd openmpi-4.1.4

# If you are unsure, you can replace the `cascadelake` architecture option
# with `native`, however you are expected to determine your compute node's
# architecture using `lscpu` or similar tools.
#
# Once again you can adjust the --prefix to install to your preferred path.
# note: remember to check the architecture of the computer cores using `lscpu`
CFLAGS="-Ofast -march=cascadelake -mtune=native" ./configure --prefix=$HOME/opt/openmpi --enable-mpi1-compatibility

cd ~/hpl
cp Make.CYBEROPS Make.compile_BLAS_MPI

nano Make.compile_BLAS_MPI
# please do this in a way that makes the user not have to open a text editor and just edit the information inline

# ARCH         = compile_BLAS_MPI

# MPdir        = $(HOME)/opt/openmpi
# MPinc        = -I$(MPdir)/include
# MPlib        = $(MPdir)/lib/libmpi.so

# LAdir        = $(HOME)/opt/openblas
# LAinc        =
# LAlib        = $(LAdir)/lib/libopenblas.a

# CC           = mpicc
# CCFLAGS      = $(HPL_DEFS) -O3 -march=cascadelake -mtune=cascadelake -fopenmp -fomit-frame-pointer -funroll-loops -W -Wall
# LDFLAGS      = -O3 -fopenmp

# LINKER       = $(CC)

export MPI_HOME=$HOME/opt/openmpi
export PATH=$MPI_HOME/bin:$PATH
export LD_LIBRARY_PATH=$MPI_HOME/lib:$LD_LIBRARY_PATH

# Remember that if you make a mistake and need to recompile, first run
# make clean arch=compile_BLAS_MPI

make arch=compile_BLAS_MPI

cd bin/compile_BLAS_MPI

# As a starting point when running HPL on a single node, with a single CPU
# Try setting Ps = 1 and Qs = 1, and Ns = 21976 and NBs = 164
nano HPL.dat


./xhpl
sudo dnf update -y
sudo dnf config-manager --set-enabled crb

sudo dnf install -y openmpi openmpi-devel openblas openblas-devel gcc gcc-c++ make wget nano

# variable for the HPL.dat directory
HPL_DIR="~/hpl/bin/cyberops"
# Export the path to the OpenMPI Library
export PATH=/usr/lib64/openmpi/bin:$PATH

# Edit your HPL.dat file with the following changes
mkdir -p HPL_DIR
cd HPL_DIR

# Make the following changes to your HPL.dat file:

# 22000                    Ns
# 164                      NBs

# and finally if all goes well, run the xhpl file and record the GFLOPs score
./xhpl
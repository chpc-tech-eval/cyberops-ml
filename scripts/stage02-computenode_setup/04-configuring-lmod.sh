# prerequisites required to build Lmod
sudo dnf install -y epel-release
sudo dnf install -y git gcc make

sudo dnf install -y epel-release
sudo dnf install -y tcl-devel tcl tcllib  bc
sudo dnf install -y lua lua-posix lua-term
sudo dnf --enablerepo=devel install lua-devel

git clone https://github.com/TACC/Lmod.git

cd Lmod

# Run the configuration script and install into you home directory
./configure --prefix=$HOME/lmod

make -j$(nproc)
make install

# If you are on Rocky 9.3 and receive an error about "lua.h",
# You can install Lmod from the DNF / YUM package repos.

# For a generic configuration
source ~/lmod/lmod/lmod/init/profile

# Alternatively you can source a specific profile configuration
# for you shell environment.
#
# Remember to append your local profile or rc file with the
# appropriate configuration.


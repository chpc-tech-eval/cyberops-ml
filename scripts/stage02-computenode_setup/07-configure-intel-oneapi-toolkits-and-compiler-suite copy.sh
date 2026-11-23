sudo dnf install libdrm gtk3 libnotify xdg-utils libxcb mesa-libgbm at-spi2-core

wget https://registrationcenter-download.intel.com/akdlm/IRC_NAS/33cb2a22-ddf1-4aa9-8d68-1f5a118acaf2/intel-oneapi-toolkit-2026.1.0.192_offline.sh

# First make the toolkit executable
chmod +x intel-oneapi-toolkit-2026.1.0.192_offline.sh

# Run Intel oneAPI kit installation script
./intel-oneapi-toolkit-2026.1.0.192_offline.sh -a --cli --eula accept

source ~/intel/oneapi/setvars.sh

# Navigate to the location of your Intel oneAPI installation
cd ~/intel/oneapi/

# Execute the modulefiles setup script
./modulefiles-setup.sh

# Return to the top level of your $HOME directory and
# configure Lmod to make use of the newly created modules
# Alternatively, this line can be appended to /etc/profile or your .bashrc
ml use $HOME/modulefiles

# Make sure the newly created modules are available to use and have been correclty configured
ml avail
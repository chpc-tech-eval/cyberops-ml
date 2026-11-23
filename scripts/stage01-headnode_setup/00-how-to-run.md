To turn all the files into executible files: 
chmod +x *.sh
sudo ./run-all.sh

or one stage at a time, e.g. after fixing something:
sudo ./02-hosts-ssh.sh

to read all the errors from every stage:
sudo cat /var/log/headnode-setup/errors.log

then here on, to do any system administration, you need to use ansible
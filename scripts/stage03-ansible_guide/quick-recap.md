`ansible all -m ping`                                  # are all nodes reachable?

`ansible compute -a "uptime"  `                        # run a command on compute nodes

`ansible cluster -a "df -h /"`                         # disk space everywhere

`ansible compute -b -m dnf -a "name=htop state=present"`   # install a package (-b = use sudo)

`ansible compute -b -m systemd -a "name=chronyd state=restarted"`

`ansible compute -b -m reboot`                         # reboot and wait for it to come back

`ansible computenode01 -a "free -h"`                   # one node only

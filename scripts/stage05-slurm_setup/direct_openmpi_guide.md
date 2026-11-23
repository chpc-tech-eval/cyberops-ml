. What every node needs
The same OpenMPI version everywhere. Mixed versions fail with confusing errors.
The same user and UID on every node. Your Ansible users.yml already handles this.
A shared filesystem. Your program, input files and outputs must be at the same path on every node, which is what NFS-mounted /home gives you.
Passwordless SSH between nodes, per user. mpirun logs in as whoever runs the job. With a shared /home, each user does this once:
bash
ssh-keygen -t ed25519 -N "" -f ~/.ssh/id_ed25519
cat ~/.ssh/id_ed25519.pub >> ~/.ssh/authorized_keys
chmod 600 ~/.ssh/authorized_keys
mpirun and orted findable in non-interactive SSH sessions. Putting them in /usr/local/bin or adding the library path system-wide works. A module load in ~/.bashrc often doesn't, because non-interactive shells skip it. If you see orted: command not found, this is why.
Firewall open between nodes. OpenMPI uses random high TCP ports, so trust the whole cluster subnet in firewalld on every node rather than opening ports one by one.
Hostnames resolve via /etc/hosts on every node, with the same names everywhere.
2. The hostfile

A plain text file listing nodes and slots, where a slot is one process:

headnode      slots=8
computenode01 slots=16
computenode02 slots=16

Set slots to physical cores, not threads, unless you have a reason to use hyperthreads. Keep a master copy at ~/hostfile and let people copy and edit their own.

If you want the headnode to stay free for NFS, Ansible and SSH work, leave it out of the hostfile. Heavy jobs on the headnode can make the whole cluster feel slow.

3. Running jobs
bash
# compile
mpicc -O2 -o myprog myprog.c

# run 32 ranks, filling nodes in order
mpirun --hostfile ~/hostfile -np 32 ./myprog

The options you'll actually use:

Goal	Option
Spread ranks across nodes (round-robin)	--map-by node
Fill each node before the next (default)	--map-by slot
Fixed number of ranks per node	--map-by ppr:4:node
Pin each rank to a core	--bind-to core
Show where ranks landed	--report-bindings
Pass an environment variable to all ranks	-x OMP_NUM_THREADS=4
Use only some nodes without editing the file	--host computenode01:16,computenode02:16
Set the working directory on every node	--wdir /home/you/run1

Hybrid MPI + OpenMP (common for HPC benchmarks): one rank per socket or per few cores, then threads inside it:

bash
mpirun --hostfile ~/hostfile -np 4 --map-by ppr:1:node --bind-to none \
       -x OMP_NUM_THREADS=16 ./myprog

Always include -x for any variable your program needs. Environment variables don't automatically follow ranks to other nodes.

4. Running longer jobs

mpirun dies if your SSH session drops. Start it inside tmux (or screen), or detach it:

bash
nohup mpirun --hostfile ~/hostfile -np 32 ./myprog > run1.log 2>&1 &

Then tail -f run1.log to follow it. For repeat runs, put the command in a small shell script with the hostfile, rank count, and output file, so each run is reproducible.

5. Coordinating without a queue

This is the real cost of skipping Slurm. Nothing stops two jobs landing on the same cores, and oversubscription slows both down badly. For a small team, a few simple rules go a long way:

Check load before you start: ansible cluster -a "uptime" shows load averages. Anything well above the core count means someone is already running.
Claim nodes by agreement. Use a shared notes file or chat channel, and give each person their own hostfile with the nodes they've claimed.
Never leave jobs running unannounced. Ranks keep running if the user walks away.
Benchmark runs need the whole machine. Tell everyone before a timed run. Competition-style runs like HPL give misleading numbers if anyone else is using the cluster.
6. Monitoring and cleaning up
bash
ansible cluster -a "uptime"                              # load on every node
ansible cluster -a "ps -u $USER -o pid,etime,cmd --sort=-%cpu | head"   # your top processes
ansible cluster -b -a "pkill -u someuser myprog"         # kill a stuck program everywhere

If mpirun is killed badly (Ctrl-C twice, a crash, or a dropped session), orphaned ranks and orted processes can remain on the other nodes. They keep using CPU and memory. Check with ps after a messy exit and kill them with the pkill line above. Slurm cleans these up for you, so this is a gap you cover manually.

7. Troubleshooting
Symptom	Usual cause
orted: command not found	MPI not on the PATH for non-interactive SSH (point 5 above)
Hangs at startup	Firewall blocking node-to-node traffic, or MPI picking the wrong network interface
Permission denied (publickey)	The user's key isn't in their own authorized_keys
No such file or directory for your binary	The path isn't the same on that node, so /home isn't mounted there
Host key prompt appears	Add StrictHostKeyChecking accept-new in ~/.ssh/config for the cluster hosts
Slow communication	MPI using the wrong interface (such as a management NIC or Docker bridge)
Ranks on one node only	Hostfile slots too high, or the nodes' hostnames don't match the hostfile names

For network problems, pin the interface so MPI uses only the cluster network. Put these in /etc/openmpi-x86_64/openmpi-mca-params.conf on every node, or pass them as --mca options per run:

btl_tcp_if_include = 10.10.10.0/24
oob_tcp_if_include = 10.10.10.0/24

To debug a launch, add --debug-daemons for more detail from mpirun, or --mca plm_base_verbose 10 to see exactly how it starts the remote helpers.
We will need to have docker, containerd and docker-compose installed on all the nodes that you want to eventually monitor, i.e. your head node and compute node(s).

Dump the metrics that are being monitored from your services

## Prometheus
curl -s localhost:9090/metrics | head

## Node Exporter
curl -s localhost:9100/metrics | head

## Grafana
curl -s localhost:3000 | head

SSH Port Local Forwarding Tunnel
we need to understand the following to be able to start port forwarding for the monitoring services and access the metrics that are being exposed to the ip address

The following is included to demonstrate the concept of TCP Port Forwarding. In the next section, you are:

    Opening a TCP Forwarding Port and listening on Port 3000 on your workstation, i.e. http://localhost:3000
    You are then binding this SOCKET to TCP Port 3000 on your head node.

The following diagram may facilitate the discussion and illustrate the scenario:

[workstation:3000] ---- SSH Forwarding Tunnel ----> [head node:3000] ---- Grafana Service on head node

# Connect to Grafana's (head node) service directly from your workstation
[http://localhost:3000] ---- SSH Forwarding Tunnel ----> [Grafana (head node)]

Make sure that you understand the above concepts, as it will facilitate your understanding of the following considerations:

    If you have successfully configured WireGuard(Tailscale for us)

[workstation:3000] ---- WireGuard VPN ----> [head node:3000] ---- Grafana Service on head node

# Connect to Grafana's (head node) service directly from your workstation
[http://<head node (private wiregaurd ip)>:3000] ---- WireGuard VPN ----> [Grafana (head node)]

Create SSH Port Forwarding Tunnel on your local workstation

Open a new terminal and run the tunnel command (replace 157.114.57.x with your unique IP):

`ssh -L 3000:localhost:3000 rocky@157.114.57.x`

make sure its working then come back to  the following tut4 section (https://github.com/chpc-tech-eval/scc/tree/main/tutorial4#install-docker-engine-containerd-and-docker-compose)
### Create a Dashboard in Grafana


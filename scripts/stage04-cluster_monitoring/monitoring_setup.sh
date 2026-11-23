# enable the docker containerization to be using docker-compose 

# If prompted to accept the GPG key, verify that the fingerprint matches, accept it.
sudo yum install docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
# Add and set up the repository for use.
sudo dnf-config-manager --add-repo https://download.docker.com/linux/rhel/docker-ce.repo
# The yum-utils package which provides the yum-config-manager utility
sudo dnf install -y dnf-utils


sudo systemctl enable --now docker

# now to create a place for the monitoring stack configuration files and move into that directory
sudo mkdir /opt/monitoring_stack/
cd /opt/monitoring_stack/

cat > /opt/monitoring_stack/docker-compose.yml <<'EOF'
version: '3'
services:
  node-exporter:
    image: prom/node-exporter
    ports:
      - "9100:9100"
    restart: always
    networks:
      - monitoring-network

  prometheus:
    image: prom/prometheus
    ports:
      - "9090:9090"
    restart: always
    volumes:
      - /opt/monitoring_stack/prometheus.yml:/etc/prometheus/prometheus.yml
    networks:
      - monitoring-network

  grafana:
    image: grafana/grafana
    ports:
      - "3000:3000"
    restart: always
    environment:
      GF_SECURITY_ADMIN_PASSWORD: hpc@admin00
    volumes:
      - /opt/monitoring_stack/prometheus-datasource.yaml:/etc/grafana/provisioning/datasources/prometheus-datasource.yaml
    networks:
      - monitoring-network

networks:
  monitoring-network:
    driver: bridge
EOF

cat > /opt/monitoring_stack/prometheus.yml << 'EOF'
global:
  scrape_interval: 15s

scrape_configs:
  - job_name: 'node-exporter'
    static_configs:
      - targets: ['node-exporter:9100']
EOF

cat > /opt/monitoring_stack/prometheus-datasource.yaml << 'EOF'
apiVersion: 1
datasources:
  - name: Prometheus
    type: prometheus
    access: proxy
    url: http://prometheus:9090 
EOF

sudo docker compose up -d
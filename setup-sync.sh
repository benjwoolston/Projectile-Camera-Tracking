#!/bin/sh
# Run once on the Mac. Both cameras share one Pi, so sync traffic stays local.
ssh -t benpi '
set -eu
ip_path=$(command -v ip)
service=camera-sync-route.service

sudo -v
sudo tee "/etc/systemd/system/$service" >/dev/null <<EOF
[Unit]
Description=Route camera sync multicast through loopback
After=network.target

[Service]
Type=oneshot
ExecStart=$ip_path -4 route replace 239.255.255.250/32 dev lo
RemainAfterExit=yes

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable "$service"
sudo systemctl restart "$service"
systemctl is-enabled "$service"
systemctl is-active "$service"
ip -4 route get 239.255.255.250 | grep "dev lo"
'

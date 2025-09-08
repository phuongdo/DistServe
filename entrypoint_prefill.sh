#!/usr/bin/env bash
set -euo pipefail

# Expose only GPU 0 to this container (Compose also sets NVIDIA_VISIBLE_DEVICES=0)
export NVIDIA_VISIBLE_DEVICES="${NVIDIA_VISIBLE_DEVICES:-0}"

# Optional: filesystem spill dir (leave commented if you don't need it yet)
# mkdir -p /tmp/ray_spill

# Start Ray head. Do NOT pass --system-config unless you need cluster-wide tweaks.
# If you later want object spilling, add the two commented lines below.
ray start --head --port=6379 --dashboard-host=0.0.0.0 \
  --num-cpus=1 --num-gpus=1 \
  --resources='{"GPU_PREFILL": 1}'
  # --object-store-memory=1200000000 \
  # --system-config='{"object_spilling_config":"{\"type\":\"filesystem\",\"params\":{\"directory_path\":\"/tmp/ray_spill\"}}"}'

# Run the Serve app. This script keeps PID 1 alive **inside Python** (see serve_federated.py).
export RAY_HEAD="auto"
exec python serve_federated.py
# exec python -m http.server 8000

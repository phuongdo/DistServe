#!/usr/bin/env bash
set -euo pipefail

# Expose only GPU 1 to this container (Compose also sets NVIDIA_VISIBLE_DEVICES=1)
export NVIDIA_VISIBLE_DEVICES="${NVIDIA_VISIBLE_DEVICES:-1}"

# Optional: same spill dir path if you enable spilling on the head
# mkdir -p /tmp/ray_spill

# Join the head; DO NOT pass --system-config here (head sets cluster config).
# --block keeps PID 1 alive in this container.
: "${RAY_HEAD_ADDR:=prefill:6379}"
exec ray start --address="${RAY_HEAD_ADDR}" \
  --num-cpus=8 --num-gpus=1 \
  --resources='{"GPU_DECODE": 1}' \
  --block

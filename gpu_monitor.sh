#!/usr/bin/env bash
set -euo pipefail
mkdir -p logs
docker exec prefill nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv -l 1 > logs/gpu_prefill.csv &
docker exec decode  nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv -l 1 > logs/gpu_decode.csv &
echo "GPU monitors running. Press Ctrl+C to stop."

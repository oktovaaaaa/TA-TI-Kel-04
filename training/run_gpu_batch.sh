#!/usr/bin/env bash
# Wrapper ke runner persistent (1 proses Python + 1 CUDA context per GPU)
# agar antrean tidak terputus antar-model jika container terkena bug NVML cgroup.
#
# Contoh:
#   bash training/run_gpu_batch.sh 3 h1 h2 h3 h4 h5
#   bash training/run_gpu_batch.sh 4 h6 h7 h8 h9 c1
#   bash training/run_gpu_batch.sh 5 c2 c3 v4 v5 v6
set -uo pipefail
GPU_ID="$1"
shift
MODELS=("$@")

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "$REPO_ROOT"

exec python3 training/run_batch_persistent.py \
  --gpu "$GPU_ID" \
  --models "${MODELS[@]}" \
  --workers 20

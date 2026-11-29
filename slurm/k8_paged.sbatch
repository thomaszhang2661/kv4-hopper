#!/bin/bash
# 11-21: C1 in the plugin, stages 1-2: K8 store + paged K8 decode checks and speed (bench/k8_paged_check.py).
# Runs from a separate checkout (~/kv4-k8dev) with its own extension cache, so the main tree and its queued jobs are
# untouched until the K8 code is verified:
#   cd ~/kv4-k8dev && sbatch -J kv4k8p -p gpu-short,gpu --gres=gpu:h200:1 --exclude=d4077 --export=ALL,KV4_COMMIT=<hash> slurm/k8_paged.sbatch --tag v1
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 00:55:00
#SBATCH -o logs/%x-%j.out

set -uo pipefail
module load cuda/12.8.0 2>/dev/null || true
source /scratch/$USER/envs/kv4base/bin/activate
export PYTHONPATH=$SLURM_SUBMIT_DIR
export TORCH_EXTENSIONS_DIR=${KV4_EXT_DIR:-/scratch/$USER/torch_ext_k8}
export TORCH_CUDA_ARCH_LIST=9.0a
export MAX_JOBS=8
cd "$SLURM_SUBMIT_DIR"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
echo "KV4_COMMIT=${KV4_COMMIT:-unset}"
python bench/k8_paged_check.py "$@"

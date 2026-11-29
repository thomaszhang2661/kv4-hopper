#!/bin/bash
# 11-21 G = 8 register fix, final check: bench/k8_paged_check.py (store + paged decode checks, threshold 5e-3, and its
# speed table G 4 / 8 vs paged NVFP4) and bench/k8g8_bench.py time (32 x 16K, 128 x 16K, every split), one job, from
# ~/kv4-k8g8 with its own extension directory:
#   sbatch -J kv4g8f -p gpu-short,gpu --gres=gpu:h200:1 --exclude=d4077 --export=ALL,KV4_COMMIT=<hash> slurm/k8g8_final.sbatch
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
export TORCH_EXTENSIONS_DIR=/scratch/$USER/torch_ext_k8g8
export TORCH_CUDA_ARCH_LIST=9.0a MAX_JOBS=8
cd "$SLURM_SUBMIT_DIR"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
hostname
echo "KV4_COMMIT=${KV4_COMMIT:-unset}"
python bench/k8_paged_check.py --tag g8fix
python bench/k8g8_bench.py time --tag v2 --shapes 32x16384,128x16384

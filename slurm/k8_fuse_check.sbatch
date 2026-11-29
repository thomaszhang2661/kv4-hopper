#!/bin/bash
# 11-21: C1 q prep in one launch (merge.cu prep_q_rot8) vs the two-launch path: bit-exactness + CUDA-graph timing
# (bench/k8_fuse_check.py). Runs from its own checkout (~/kv4-k8fuse) with its own extension cache:
#   cd ~/kv4-k8fuse && sbatch -J kv4k8fc -p gpu-short,gpu,sharing --gres=gpu:h200:1 --export=ALL,KV4_COMMIT=<hash> slurm/k8_fuse_check.sbatch
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 00:40:00
#SBATCH -o logs/%x-%j.out

set -uo pipefail
module load cuda/12.8.0 2>/dev/null || true
source /scratch/$USER/envs/kv4base/bin/activate
export PYTHONPATH=$SLURM_SUBMIT_DIR
export TORCH_EXTENSIONS_DIR=${KV4_EXT_DIR:-/scratch/$USER/torch_ext_k8fuse}
export TORCH_CUDA_ARCH_LIST=9.0a
export MAX_JOBS=8
cd "$SLURM_SUBMIT_DIR"
echo "host $(hostname) job ${SLURM_JOB_ID:-none}"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
echo "KV4_COMMIT=${KV4_COMMIT:-unset}"
python bench/k8_fuse_check.py "$@"

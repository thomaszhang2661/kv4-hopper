#!/bin/bash
# 11-22: decode with shared prefix pages, ours (paged NVFP4, paged K8) vs XQA FP8 (bench/shared_prefix.py,
# docs/shared_prefix_log.md). Runs from its own checkout (~/kv4-shpfx) with its own extension cache:
#   cd ~/kv4-shpfx && sbatch -J kv4shp -p gpu-short,gpu --gres=gpu:h200:1 --exclude=d4052,d4077 --export=ALL,KV4_COMMIT=<hash> slurm/shared_prefix.sbatch --tag v1
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 00:45:00
#SBATCH -o logs/%x-%j.out

set -uo pipefail
module load cuda/12.8.0 2>/dev/null || true
source /scratch/$USER/envs/kv4base/bin/activate
export PYTHONPATH=$SLURM_SUBMIT_DIR
export TORCH_EXTENSIONS_DIR=${KV4_EXT_DIR:-/scratch/$USER/torch_ext_shpfx}
export TORCH_CUDA_ARCH_LIST=9.0a
export MAX_JOBS=8
export FLASHINFER_WORKSPACE_BASE=/scratch/$USER/flashinfer_cache
cd "$SLURM_SUBMIT_DIR"
mkdir -p results logs
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
echo "KV4_COMMIT=${KV4_COMMIT:-unset} node $(hostname)"
python bench/shared_prefix.py "$@"

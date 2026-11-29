#!/bin/bash
# 11-21 G = 8 diagnosis: check + time decode_fp4_k8.cu builds with -DK8V=<n> against paged NVFP4 in one job
# (bench/k8g8_variants.py). Own extension directory (the variant builds share the source with the default one).
#   sbatch -J kv4g8vt -p gpu-short,gpu --gres=gpu:h200:1 --exclude=d4077 --export=ALL,KV4_COMMIT=<hash> slurm/k8g8_variants.sbatch 0,1,2,3,7
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 00:50:00
#SBATCH -o logs/%x-%j.out
set -uo pipefail
module load cuda/12.8.0 2>/dev/null || true
source /scratch/$USER/envs/kv4base/bin/activate
export PYTHONPATH=$SLURM_SUBMIT_DIR
export TORCH_EXTENSIONS_DIR=/scratch/$USER/torch_ext_k8g8v
export TORCH_CUDA_ARCH_LIST=9.0a MAX_JOBS=8
cd "$SLURM_SUBMIT_DIR"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
hostname
echo "KV4_COMMIT=${KV4_COMMIT:-unset}"
# variants as the first script argument (a comma list inside --export would be split into separate variables)
python bench/k8g8_variants.py --variants ${1:-0,1,2,3,7} --shapes ${SHAPES:-32x16384,128x16384}

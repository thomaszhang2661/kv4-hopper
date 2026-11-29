#!/bin/bash
# 11-22 split merge v2 (KV4_MERGE=v2, docs/smallbatch_merge_log.md), vLLM env (our kernels JIT-built for its torch):
#   MODE=kernel   bench/merge_v2_check.py --check --timing (exit 1 if the check fails, before any timing)
#   MODE=forward  bench/vllm_forward_mergev2.py (vllm bench forward, Llama-3.1-8B, old vs v2 merge, one job)
#   sbatch -J kv4mv2 -p gpu-short,gpu --gres=gpu:h200:1 --exclude=d4052,d4077 \
#     --export=ALL,MODE=kernel,KV4_COMMIT=<hash> slurm/merge_v2.sbatch
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH -t 00:45:00
#SBATCH -o logs/%x-%j.out
set -uo pipefail
module load cuda/13.2.0 2>/dev/null || true
export HF_HOME=/scratch/$USER/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_CACHE_ROOT=/scratch/$USER/vllm_cache
COMPAT=$(dirname $(find /scratch/$USER/envs/cuda13compat -name "libcuda.so.1" | head -1))
DRV=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
if [ "${DRV:-0}" -lt 580 ]; then export LD_LIBRARY_PATH=$COMPAT:${LD_LIBRARY_PATH:-}; fi
source /scratch/$USER/envs/vllm/bin/activate
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH=$SLURM_SUBMIT_DIR:$SLURM_SUBMIT_DIR/integrations/vllm_plugin TORCH_EXTENSIONS_DIR=/scratch/$USER/torch_ext_vllm$([ "$(basename $SLURM_SUBMIT_DIR)" = kv4-hopper ] || echo _$(basename $SLURM_SUBMIT_DIR)) TORCH_CUDA_ARCH_LIST=9.0a MAX_JOBS=16
echo "host $(hostname) job ${SLURM_JOB_ID:-none}"; nvidia-smi --query-gpu=name,driver_version,clocks.max.sm --format=csv,noheader
echo "KV4_COMMIT=${KV4_COMMIT:-unset} MODE=${MODE:-unset}"
mkdir -p results/merge_v2
case "${MODE:-}" in
  kernel)  python bench/merge_v2_check.py --check --timing || exit 1 ;;
  forward) KV4_CALIB=results/calib/Llama-3.1-8B.pt python bench/vllm_forward_mergev2.py \
             --configs ${CONFIGS:-plugin_recipe,plugin_recipe_mv2,plugin_recipe_mv2_s33,plugin_recipe_mv2_s64,plugin_recipe_rep} \
             --cases b1_16k=1*1@16384 b1_64k=1*1@65536 b4_32k=4*1@32768 b8_16k=8*1@16384 --out-dir results/merge_v2 ;;
  *) echo "MODE must be kernel or forward"; exit 1 ;;
esac
echo done

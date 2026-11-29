#!/bin/bash
# 11-22: `vllm bench forward` per decode step on Llama-3.1-8B, the paper's 9 cases, both vLLM builds in ONE job on one
# node (docs/fa4_baseline_log.md):
#   1. vLLM 0.33.0 env (as slurm/vllm_kv4.sbatch, our plugin): CONFIGS033 (default fp8,fp8_fi_xqa,plugin_recipe)
#   2. vllm_fa4 env (vLLM wheel @0d8b46bf + flash-attention #206 + vLLM #63139): CONFIGSFA4 (default fp8,fp8_fa,fp8_fi_xqa)
# Env CASES (space-separated, default: bench/vllm_forward_matrix.py's), OUT (default results/vllm_forward_fa4).
#   sbatch -J kv4fa4fwd -p gpu-short,gpu --gres=gpu:h200:1 --exclude=d4052,d4077 \
#     --export=ALL,KV4_COMMIT=<hash>,KV4_CALIB=results/calib/Llama-3.1-8B.pt slurm/fa4_vllm_forward.sbatch
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH -t 01:30:00
#SBATCH -o logs/%x-%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
OUT=${OUT:-results/vllm_forward_fa4}
C033=${CONFIGS033-fp8,fp8_fi_xqa,plugin_recipe}   # set empty to skip
CFA4=${CONFIGSFA4-fp8,fp8_fa,fp8_fi_xqa}
C033=${C033//:/,}; CFA4=${CFA4//:/,}   # ":" separates configs in --export
[ "$C033" = none ] && C033=; [ "$CFA4" = none ] && CFA4=   # 11-23: "none" skips an env (empty may not survive --export)
CA=()
[ -n "${CASES:-}" ] && CA=(--cases ${CASES//:/ })   # ":" separates cases in --export
echo "host $(hostname) job ${SLURM_JOB_ID:-none} KV4_COMMIT=${KV4_COMMIT:-unset}"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
if [ -n "$C033" ]; then
( module load cuda/13.2.0 2>/dev/null || true
  export HF_HOME=/scratch/$USER/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_CACHE_ROOT=/scratch/$USER/vllm_cache
  COMPAT=$(dirname $(find /scratch/$USER/envs/cuda13compat -name "libcuda.so.1" | head -1))
  DRV=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
  if [ "${DRV:-0}" -lt 580 ]; then export LD_LIBRARY_PATH=$COMPAT:${LD_LIBRARY_PATH:-}; fi
  source /scratch/$USER/envs/vllm/bin/activate
  export PYTHONPATH=$SLURM_SUBMIT_DIR:$SLURM_SUBMIT_DIR/integrations/vllm_plugin
  export TORCH_EXTENSIONS_DIR=/scratch/$USER/torch_ext_vllm_$(basename $SLURM_SUBMIT_DIR) TORCH_CUDA_ARCH_LIST=9.0a MAX_JOBS=16
  echo "### vLLM 0.33.0 env, nvcc $(nvcc --version | tail -1)"
  python bench/vllm_forward_fa4.py --configs $C033 --out-dir $OUT/v033 "${CA[@]}" )
fi
if [ -n "$CFA4" ]; then
( source slurm/fa4_env.sh
  export PYTHONPATH=$SLURM_SUBMIT_DIR   # no plugin in this env
  echo "### vllm_fa4 env, nvcc $(nvcc --version | tail -1)"
  python bench/vllm_forward_fa4.py --configs $CFA4 --out-dir $OUT/pr63139 "${CA[@]}" )
fi

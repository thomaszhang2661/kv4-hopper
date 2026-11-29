#!/bin/bash
# 11-22 measurement jobs for docs/prefill_smallbatch_profile.md (vLLM env, plugin + FlashInfer FP8 in one job):
#   MODE=prefill  bench/prefill_profile.py (cases a, b, c; recipe vs fp8_fi_xqa)
#   MODE=decode   bench/decode_smallbatch_profile.py (B = 1 x 16K, 1 x 64K, 4 x 32K in vLLM), then
#                 bench/smallbatch_splits.py (kernel-level split sweep), same node
#   sbatch -J kv4prof -p gpu-short,gpu --gres=gpu:h200:1 --exclude=d4052,d4077 \
#     --export=ALL,MODE=prefill,KV4_COMMIT=<hash> slurm/prof_11-22.sbatch
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH -t 01:00:00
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
echo "KV4_COMMIT=${KV4_COMMIT:-unset} vllm $(python -c 'import vllm; print(vllm.__version__)' 2>/dev/null) MODE=${MODE:-unset}"
mkdir -p results/profile_11-22
case "${MODE:-}" in
  prefill) python bench/prefill_profile.py ${CONFIGS:-recipe,fp8_fi_xqa} --cases ${CASES:-a,b,c} ;;
  decode)  python bench/decode_smallbatch_profile.py ${CONFIGS:-recipe,recipe_s32,fp8_fi_xqa}
           python bench/smallbatch_splits.py ;;
  decodeonly) python bench/decode_smallbatch_profile.py ${CONFIGS:-recipe,fp8_fi_xqa} --shapes ${SHAPES:-1x16384,1x65536,4x32768,8x16384} ;;
  splits)  python bench/smallbatch_splits.py ;;
  *) echo "MODE must be prefill, decode or splits"; exit 1 ;;
esac
echo done

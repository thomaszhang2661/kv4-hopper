#!/bin/bash
# 12-03 polish P3 + P4 (docs/plan_EN.md "12-03 polish plan"): (P4) regression check of bench/ncu_target.py after the
# lambda inputs were bound at definition: --time per implementation at 32 x 16K, against the 12-03 times; (P3) one
# call per implementation under torch.profiler (--kineto): grid, block, registers, shared memory per kernel, from
# which blocks resident per SM follow. UltraQuant runs last, in the vLLM environment.
#   sbatch -J kv4p34 -p gpu-short --gres=gpu:h200:1 --exclude=d4053,d4077 slurm/p34_check.sbatch
#SBATCH -p gpu-short
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 00:30:00
#SBATCH -o logs/%x-%j.out

set -uo pipefail
cd "$SLURM_SUBMIT_DIR"; export PYTHONPATH=$SLURM_SUBMIT_DIR
OUT=results/p34; mkdir -p $OUT; J=${SLURM_JOB_ID:-none}
echo "host $(hostname) job $J KV4_COMMIT=${KV4_COMMIT:-unset} $(date +%T)"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
(
  module load cuda/12.8.0 2>/dev/null || true
  source /scratch/$USER/envs/kv4base/bin/activate
  export FLASHINFER_WORKSPACE_BASE=/scratch/$USER/flashinfer_cache TORCH_EXTENSIONS_DIR=/scratch/$USER/torch_ext
  for impl in ${P34_IMPLS:-ref_read cuda_nvfp4 fi_nvfp4 fi_fp8 xqa_p16 bd_int4 ours_nvfp4}; do
    echo "== $impl $(date +%T)"
    python bench/ncu_target.py --impl $impl --time --time-csv $OUT/time_$J.csv 2>&1 | grep -E "^TIME|Error|error" | tail -3
    python bench/ncu_target.py --impl $impl --kineto 2>&1 | grep -E "^KINETO|Error|error" | tail -6
  done
)
(
  module load cuda/13.2.0 2>/dev/null || true
  export HF_HOME=/scratch/$USER/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_CACHE_ROOT=/scratch/$USER/vllm_cache
  COMPAT=$(dirname $(find /scratch/$USER/envs/cuda13compat -name "libcuda.so.1" | head -1))
  DRV=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
  if [ "${DRV:-0}" -lt 580 ]; then export LD_LIBRARY_PATH=$COMPAT:${LD_LIBRARY_PATH:-}; fi
  source /scratch/$USER/envs/vllm/bin/activate
  echo "== uq_stock $(date +%T)"
  python bench/ncu_target.py --impl uq_stock --time --time-csv $OUT/time_$J.csv 2>&1 | grep -E "^TIME|sanity|Error|error" | tail -3
  python bench/ncu_target.py --impl uq_stock --kineto 2>&1 | grep -E "^KINETO|Error|error" | tail -8
)
echo "== done $(date +%T)"

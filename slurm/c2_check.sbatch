#!/bin/bash
# 11-22 C2 (docs/c2_log.md): bench/c2_check.py check (store bit-exact, dequant, paged C2 decode vs an emulation of the
# kernel's arithmetic, sinks, store -> decode); only if every check passes: speed at the 11 table shapes (paged NVFP4,
# paged K8, paged C2, XQA FP8; one process, best split) and NVBit opcode_hist of one decode call per impl (32 x 16K,
# splits 1). Runs from ~/kv4-c2 with its own extension directory (prebuilt by slurm/c2_build.sbatch):
#   sbatch -J kv4c2 -p gpu-short,gpu --gres=gpu:h200:1 --exclude=d4052,d4077 --export=ALL,KV4_COMMIT=<hash>,TAG=v1 slurm/c2_check.sbatch
# SPEED=0 / NVBIT=0 skip those parts; SHAPES overrides the timed shapes.
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 01:20:00
#SBATCH -o logs/%x-%j.out

set -uo pipefail
module load cuda/12.8.0 2>/dev/null || true
source /scratch/$USER/envs/kv4base/bin/activate
export PYTHONPATH=$SLURM_SUBMIT_DIR
export TORCH_EXTENSIONS_DIR=/scratch/$USER/torch_ext_c2
export TORCH_CUDA_ARCH_LIST=9.0a MAX_JOBS=8
export FLASHINFER_WORKSPACE_BASE=/scratch/$USER/flashinfer_cache
cd "$SLURM_SUBMIT_DIR"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
hostname
echo "KV4_COMMIT=${KV4_COMMIT:-unset}"
python bench/c2_check.py check 2>&1 | tee logs/c2check-$SLURM_JOB_ID.log
# the speed / NVBit part needs a correct decode kernel; its pages come from pack_pages_c2, not from the store
grep -q "^decode checks ok" logs/c2check-$SLURM_JOB_ID.log || { echo "decode checks failed: no speed / NVBit"; exit 1; }

if [ "${SPEED:-1}" = 1 ]; then
  python bench/c2_check.py time --tag ${TAG:-v1} ${SHAPES:+--shapes $SHAPES}
fi
if [ "${NVBIT:-1}" = 1 ]; then
  TOOL=$(find /scratch/$USER/src/nvbit_release_x86_64/tools/opcode_hist/build -name "opcode_hist.so" | head -1)
  d=logs/nvbit-c2-$SLURM_JOB_ID; mkdir -p $d
  for impl in paged_nvfp4g4 paged_k8g4 paged_c2g4 paged_k8g8 paged_c2g8; do
    CUDA_INJECTION64_PATH=$TOOL MANGLED_NAMES=0 python bench/c2_check.py one --impl $impl --batch 32 --ctx 16384 \
      --splits 1 > $d/$impl.log 2>&1
    echo "nvbit $impl rc=$? $(grep -c '^kernel ' $d/$impl.log) kernels logged"
  done
  python bench/nvbit_summary.py $d/*.log
  for impl in paged_k8g4 paged_c2g4 paged_c2g8; do
    echo "== opcodes $impl (decode kernel)"
    awk '/==KV4 BEGIN/{on=1} /==KV4 END/{on=0} on && /^kernel .*decode/{k=1; next} on && /^kernel /{k=0} on && k && / = /' \
      $d/$impl.log | sort -t= -k2 -n -r | head -30
  done
fi

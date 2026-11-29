#!/bin/bash
# 11-21 G = 8 diagnosis (docs/c1_plugin_log.md): paged NVFP4 vs paged K8, G = 4 and 8, every split, in one job
# (bench/k8g8_bench.py time), then NVBit opcode_hist of one decode call each (32 x 16K, splits 1). Runs from
# ~/kv4-k8g8 with its own extension directory (prebuilt by slurm/k8g8_sass.sbatch):
#   sbatch -J kv4g8 -p gpu-short,gpu --gres=gpu:h200:1 --exclude=d4077 --export=ALL,KV4_COMMIT=<hash>,TAG=v1 slurm/k8g8_gpu.sbatch
# NVBIT=0 skips the NVBit part; SHAPES overrides the timed shapes.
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
export TORCH_EXTENSIONS_DIR=/scratch/$USER/torch_ext_k8g8
export TORCH_CUDA_ARCH_LIST=9.0a MAX_JOBS=8
cd "$SLURM_SUBMIT_DIR"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
hostname
echo "KV4_COMMIT=${KV4_COMMIT:-unset}"
python bench/k8g8_bench.py time --tag ${TAG:-v1} --shapes ${SHAPES:-32x16384,128x16384}

if [ "${NVBIT:-1}" = 1 ]; then
  TOOL=$(find /scratch/$USER/src/nvbit_release_x86_64/tools/opcode_hist/build -name "opcode_hist.so" | head -1)
  d=logs/nvbit-g8-$SLURM_JOB_ID; mkdir -p $d
  for impl in paged_nvfp4g4 paged_nvfp4g8 paged_k8g4 paged_k8g8; do
    CUDA_INJECTION64_PATH=$TOOL MANGLED_NAMES=0 python bench/k8g8_bench.py one --impl $impl --batch 32 --ctx 16384 \
      --splits 1 > $d/$impl.log 2>&1
    echo "nvbit $impl rc=$? $(grep -c '^kernel ' $d/$impl.log) kernels logged"
  done
  python bench/nvbit_summary.py $d/*.log
  # opcodes of the decode kernel per byte, per impl (LDL/STL = spills; SYNCS/NANOSLEEP = barrier spinning)
  for impl in paged_nvfp4g4 paged_nvfp4g8 paged_k8g4 paged_k8g8; do
    echo "== opcodes $impl"
    awk '/==KV4 BEGIN/{on=1} /==KV4 END/{on=0} on && /^kernel .*decode/{k=1; next} on && /^kernel /{k=0} on && k && / = /' \
      $d/$impl.log | sort -t= -k2 -n -r | head -40
  done
fi

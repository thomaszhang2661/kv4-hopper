#!/bin/bash
# 12-02 (outside reviews of v3: an independent prediction test of the issue budget, and FServe's footing):
# one job on the H100 SXM node d4041 (driver 545.23.08; budget ~10 thread instructions per byte). Predictions in
# docs/plan_EN.md, 12-02 "H100 budget test", committed before submission. Needs slurm/h100_prep.sbatch first.
#   0. FlashInfer JIT under driver 545: a control build with FlashInfer's default nvcc flags, then the same module
#      without fatbin compression (tools/nvcc_nocompress.sh); each in its own workspace and process
#   (a) bench/bench_flashinfer.py exactly as tab:crossgpu (FlashInfer 0.7.3 decode, BF16 / FP8 / NVFP4, page 16, every
#      decode configuration), H200's nine batch >= 8 shapes
#   (b) bench/fa4_fp8_bench.py --part paged (our paged NVFP4, C1, C2, contiguous NVFP4, XQA FP8) and --part fa3
#      (FlashAttention-3 3.0.1 FP8 with vLLM 0.33's arguments) at the seven batch >= 8 shapes of the kernel tables
#   (c) NVBit opcode counts (bench/ncu_target.py, 32 x 16K) for FlashInfer BF16 / FP8 / NVFP4, timing first
#   sbatch -J kv4h100 -p sharing --gres=gpu:h100:1 --export=ALL,KV4_COMMIT=<hash> slurm/h100_budget.sbatch
#SBATCH -p sharing
#SBATCH --gres=gpu:h100:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 00:45:00
#SBATCH -o logs/%x-%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
J=${SLURM_JOB_ID:-none}
echo "host $(hostname) job $J KV4_COMMIT=${KV4_COMMIT:-unset} $(date +%T)"
nvidia-smi --query-gpu=name,driver_version,clocks.max.sm,clocks.max.mem,memory.total --format=csv,noheader
module load cuda/12.8.0 2>/dev/null || true
source /scratch/$USER/envs/kv4base/bin/activate
export PYTHONPATH=$SLURM_SUBMIT_DIR:/scratch/$USER/pylibs/fa3_cu126
export TORCH_EXTENSIONS_DIR=/scratch/$USER/torch_ext_h100 TORCH_CUDA_ARCH_LIST=9.0a MAX_JOBS=8
mkdir -p results/nvbit_h100 logs/nvbit_h100

echo "== 0. FlashInfer JIT under this driver $(date +%T)"
FLASHINFER_WORKSPACE_BASE=/scratch/$USER/fi_ws_h100_ctl python bench/h100_driver_probe.py --label default_flags
export FLASHINFER_WORKSPACE_BASE=/scratch/$USER/fi_ws_h100 FLASHINFER_NVCC=$SLURM_SUBMIT_DIR/tools/nvcc_nocompress.sh
python bench/h100_driver_probe.py --label nocompress

echo "== (a) FlashInfer NVFP4 vs FP8, tab:crossgpu script $(date +%T)"
python bench/bench_flashinfer.py --batch 8 32 64 --ctx 4096 16384 65536 --page 16 --no-ours --tag h100bud_$J \
  || echo "PART a FAILED"

SH=8x65536,16x32768,16x131072,32x4096,32x16384,64x16384,128x16384
echo "== (b) paged kernels + XQA, then FA3 FP8 $(date +%T)"
python bench/fa4_fp8_bench.py --part paged --tag h100_$J --shapes $SH || echo "PART paged FAILED"
python bench/fa4_fp8_bench.py --part fa3 --tag h100_$J --shapes $SH || echo "PART fa3 FAILED"
python bench/fa4_fp8_bench.py --merge --gpu-tag H100 --tag h100_$J --shapes $SH || echo "MERGE FAILED"

echo "== (c) NVBit at 32 x 16K $(date +%T)"
TOOL=/scratch/$USER/src/nvbit_release_x86_64/tools/opcode_hist/build/opcode_hist.so
LOGS=""
for impl in fi_nvfp4 fi_fp8 fi_bf16; do
  python bench/ncu_target.py --impl $impl --time --time-csv results/nvbit_h100/time_H100_$J.csv 2>&1 \
    | grep -E "^TIME|Error|error" | tail -3
  CUDA_INJECTION64_PATH=$TOOL MANGLED_NAMES=0 python bench/ncu_target.py --impl $impl > logs/nvbit_h100/$impl-$J.log 2>&1
  echo "$impl rc=$? $(grep -c '^kernel ' logs/nvbit_h100/$impl-$J.log) kernels logged"
  LOGS="$LOGS logs/nvbit_h100/$impl-$J.log"
done
python bench/nvbit_summary.py $LOGS | tee results/nvbit_h100/nvbit_count_H100_$J.txt
echo "== done $(date +%T)"

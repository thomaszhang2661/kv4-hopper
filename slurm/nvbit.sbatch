#!/bin/bash
# Executed instructions per kernel, by opcode, with NVBit's opcode_hist (no performance counters needed;
# Nsight Compute is blocked on Explorer). One decode call per implementation (bench/ncu_target.py).
#   sbatch -J kv4nvbit -p gpu-short,gpu --gres=gpu:h200:1 --exclude=d4077 slurm/nvbit.sbatch [impl ...]
# Logs go to logs/nvbit/<impl>.log; bench/nvbit_summary.py makes the table.
# 11-22: NVBIT_ENV=vllm runs in the vLLM 0.33.0 env (CUDA 13, compat libs on drivers < 580, as slurm/vllm_kv4.sbatch)
# for vLLM's own kernels (uq_stock); NVBIT_TIME=1 first times each impl without NVBit in the same job
# (ncu_target.py --time). Unset: unchanged.
# 12-02: NVBIT_B / NVBIT_S set the shape (ncu_target.py --batch / --ctx); unset: 32 x 16K as before.
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 00:45:00
#SBATCH -o logs/%x-%j.out

set -uo pipefail
if [ "${NVBIT_ENV:-}" = vllm ]; then
    module load cuda/13.2.0 2>/dev/null || true
    export HF_HOME=/scratch/$USER/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_CACHE_ROOT=/scratch/$USER/vllm_cache
    COMPAT=$(dirname $(find /scratch/$USER/envs/cuda13compat -name "libcuda.so.1" | head -1))
    DRV=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
    if [ "${DRV:-0}" -lt 580 ]; then export LD_LIBRARY_PATH=$COMPAT:${LD_LIBRARY_PATH:-}; fi
    source /scratch/$USER/envs/vllm/bin/activate
    python -c 'import vllm, triton, torch; print("vllm", vllm.__version__, "triton", triton.__version__, "torch", torch.__version__)' 2>&1 | tail -1
else
    module load cuda/12.8.0 2>/dev/null || true
    source /scratch/$USER/envs/kv4base/bin/activate
    export FLASHINFER_WORKSPACE_BASE=/scratch/$USER/flashinfer_cache
    export TORCH_EXTENSIONS_DIR=/scratch/$USER/torch_ext
fi
export PYTHONPATH=$SLURM_SUBMIT_DIR
cd "$SLURM_SUBMIT_DIR"
LD=${NVBIT_LOGDIR:-logs/nvbit}   # 11-28: per-GPU log dir (the H200 logs stay in logs/nvbit)
mkdir -p $LD
DRV=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
if [ "${NVBIT_ENV:-}" != vllm ] && [ "${DRV:-0}" -lt 570 ]; then echo "DRIVER TOO OLD ($DRV) for FlashInfer JIT with nvcc 12.8"; exit 3; fi
echo "host $(hostname) job ${SLURM_JOB_ID:-none}"; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
echo "KV4_COMMIT=${KV4_COMMIT:-unset}"
TOOL=$(find /scratch/$USER/src/nvbit_release_x86_64/tools/opcode_hist/${NVBIT_BUILD:-build} -name "opcode_hist.so" | head -1)   # 11-28: NVBIT_BUILD=build_multi off Hopper
echo "tool $TOOL"

SHAPE="--batch ${NVBIT_B:-32} --ctx ${NVBIT_S:-16384}"
IMPLS=${*:-ours_bf16 ours_fp8 ours_int4_tok ours_int4a_tok ours_nvfp4 ours_mxfp4 fi_bf16 fi_fp8 fi_nvfp4 bd_int4}
LOGS=""
for impl in $IMPLS; do
    if [ "${NVBIT_TIME:-0}" = 1 ]; then
        echo "== time $impl $(date +%T)"
        python bench/ncu_target.py --impl "$impl" $SHAPE --time 2>&1 | grep -E "^TIME|sanity|Error|error" | tail -5
    fi
    echo "== $impl $(date +%T)"
    # PyTorch can overwrite LD_PRELOAD; CUDA_INJECTION64_PATH is NVBit's documented alternative.
    CUDA_INJECTION64_PATH=$TOOL MANGLED_NAMES=0 python bench/ncu_target.py --impl "$impl" $SHAPE > "$LD/$impl.log" 2>&1
    echo "rc=$? $(grep -c '^kernel ' $LD/$impl.log) kernels logged"
    grep -E "sanity" "$LD/$impl.log" | head -2
    grep -A3 "==KV4 BEGIN" "$LD/$impl.log" | head -4
    LOGS="$LOGS $LD/$impl.log"
done
python bench/nvbit_summary.py $LOGS

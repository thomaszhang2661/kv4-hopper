#!/bin/bash
# 12-03 head-dim-256 step 0 (docs/prereg_hd256_step0_12-03.md). One H200 SXM per job.
#   MODE=kernels  bench/hd256_kernels.py (kv4base env, FlashInfer XQA / fa2 at D = 256)
#     sbatch -J hd256k -p gpu-short,gpu --gres=gpu:h200:1 --exclude=d4077 -t 00:50:00 \
#       --export=ALL,MODE=kernels,KV4_COMMIT=<hash> slurm/hd256_step0.sbatch
#   MODE=vllm     bench/hd256_vllm_profile.py (vLLM 0.33 env, dummy weights; config + tokenizer downloaded first)
#     sbatch -J hd256v -p gpu-short,gpu --gres=gpu:h200:1 --exclude=d4077 -t 01:20:00 \
#       --export=ALL,MODE=vllm,KV4_COMMIT=<hash> slurm/hd256_step0.sbatch
#   smoke: MODE=vllm MODEL=Qwen/Qwen3.5-4B SHAPES=2x4096 MAXLEN=8192 (sharing partition), MODE=kernels KSHAPES=8x16384 ROUNDS=1 (no commas or spaces in --export values)
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH -o logs/%x-%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
echo "host $(hostname) job ${SLURM_JOB_ID:-none} MODE=${MODE:-unset} KV4_COMMIT=${KV4_COMMIT:-unset}"
nvidia-smi --query-gpu=name,driver_version,clocks.max.sm --format=csv,noheader
case "${MODE:-}" in
  kernels)
    module load cuda/12.8.0 2>/dev/null || true
    source /scratch/$USER/envs/kv4base/bin/activate
    export PYTHONPATH=$SLURM_SUBMIT_DIR FLASHINFER_WORKSPACE_BASE=/scratch/$USER/flashinfer_cache \
           FLASHINFER_CUDA_ARCH_LIST=9.0a MAX_JOBS=16
    python bench/hd256_kernels.py --tag ${TAG:-v1} --rounds ${ROUNDS:-3} ${KSHAPES:+--shapes $KSHAPES}
    ;;
  vllm)
    module load cuda/13.2.0 2>/dev/null || true
    export HF_HOME=/scratch/$USER/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_CACHE_ROOT=/scratch/$USER/vllm_cache
    COMPAT=$(dirname $(find /scratch/$USER/envs/cuda13compat -name "libcuda.so.1" | head -1))
    DRV=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
    if [ "${DRV:-0}" -lt 580 ]; then export LD_LIBRARY_PATH=$COMPAT:${LD_LIBRARY_PATH:-}; fi
    source /scratch/$USER/envs/vllm/bin/activate
    export PYTHONPATH=$SLURM_SUBMIT_DIR TORCH_CUDA_ARCH_LIST=9.0a MAX_JOBS=16
    python bench/hd256_vllm_profile.py ${CONFIGS:-fp8_default,fp8_fi_xqa} --model ${MODEL:-Qwen/Qwen3.5-27B-FP8} \
      --shapes ${SHAPES:-8x32768,32x16384,32x32768} --max-model-len ${MAXLEN:-33024}
    ;;
  *) echo "MODE must be kernels or vllm"; exit 1 ;;
esac
echo done

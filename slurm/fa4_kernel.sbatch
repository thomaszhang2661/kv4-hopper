#!/bin/bash
# 11-22: kernel level, FA4 native FP8 (flash-attention #206) vs XQA FP8 vs our NVFP4 and K8 kernels, one job on one GPU
# (bench/fa4_fp8_bench.py, docs/fa4_baseline_log.md). Env TAG (default v1), SHAPES (default: the 11 table shapes),
# PARTS (kv4base parts, default "ours"; "paged" = the v2 final table's plugin kernels, 11-23).
#   sbatch -J kv4fa4k -p gpu-short,gpu --gres=gpu:h200:1 --exclude=d4052,d4077 \
#     --export=ALL,KV4_COMMIT=<hash> slurm/fa4_kernel.sbatch
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 01:30:00
#SBATCH -o logs/%x-%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
TAG=${TAG:-v1}
SH=()
[ -n "${SHAPES:-}" ] && SH=(--shapes "${SHAPES//:/,}")   # ":" separates shapes in --export
echo "host $(hostname) job ${SLURM_JOB_ID:-none} KV4_COMMIT=${KV4_COMMIT:-unset} TAG=$TAG"
nvidia-smi --query-gpu=name,driver_version,clocks.max.sm,clocks.max.mem --format=csv,noheader
export PYTHONPATH=$SLURM_SUBMIT_DIR
# 1. ours + XQA, kv4base env (as slurm/k8_proto.sbatch), extensions prebuilt by slurm/setup_fa4_env.sbatch
( module load cuda/12.8.0 2>/dev/null || true
  source /scratch/$USER/envs/kv4base/bin/activate
  export TORCH_EXTENSIONS_DIR=/scratch/$USER/torch_ext_$(basename $SLURM_SUBMIT_DIR) TORCH_CUDA_ARCH_LIST=9.0a MAX_JOBS=8
  export FLASHINFER_WORKSPACE_BASE=/scratch/$USER/flashinfer_cache
  for part in ${PARTS:-ours}; do   # 11-23: PARTS="paged" = plugin's paged NVFP4 / C1 / C2 + contiguous NVFP4 + XQA
    python bench/fa4_fp8_bench.py --part $part --tag $TAG "${SH[@]}" || echo "PART $part FAILED"
  done 
  # 11-24: FINAL_TABLE=1 also runs bench/final_table.py (FlashInfer BF16 / FA2 FP8 / NVFP4 and our contiguous kernels,
  # eager timer) in the same job, so FlashInfer NVFP4 can be set against the best FP8 kernel of this job (Figure 2)
  [ "${FINAL_TABLE:-0}" = 1 ] && { python bench/final_table.py --tag $TAG ${SHAPES:+--shapes "${SHAPES//:/,}"} || echo "PART final_table FAILED"; }
  true )
# 2. FA4 native FP8, vllm_fa4 env
( source slurm/fa4_env.sh
  python bench/fa4_fp8_bench.py --part fa4 --tag $TAG "${SH[@]}" ) || echo "PART fa4 FAILED"
# 3. merge + ratio table
( source /scratch/$USER/envs/kv4base/bin/activate
  python bench/fa4_fp8_bench.py --merge --tag $TAG "${SH[@]}" )

#!/bin/bash
# 12-01: XQA FP8 with enable_pdl default (on) vs off under the paper's timers (bench/xqa_pdl_check.py,
# docs/fa4_baseline_log.md 12-01). kv4base env = flashinfer 0.7.3, as tab:fa4 (12076295).
#   sbatch -J kv4xqapdl --export=ALL,KV4_COMMIT=<hash> slurm/xqa_pdl_check.sbatch --tag v1
#SBATCH -p gpu-short,gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --exclude=d4077
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 00:25:00
#SBATCH -o logs/%x-%j.out
set -uo pipefail
module load cuda/12.8.0 2>/dev/null || true
source /scratch/$USER/envs/kv4base/bin/activate
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH=$SLURM_SUBMIT_DIR FLASHINFER_WORKSPACE_BASE=/scratch/$USER/flashinfer_cache MAX_JOBS=8
echo "host $(hostname) job ${SLURM_JOB_ID:-none} KV4_COMMIT=${KV4_COMMIT:-unset}"
nvidia-smi --query-gpu=name,driver_version,clocks.max.sm --format=csv,noheader
python bench/xqa_pdl_check.py "$@"

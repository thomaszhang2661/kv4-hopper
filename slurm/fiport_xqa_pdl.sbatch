#!/bin/bash
# 11-30: XQA variance: enable_pdl on vs off (released flashinfer-python 0.7.3, kv4base, no source tree).
# Graph-timed, 10 calls per config at 16K, B = 16..48, enable_pdl None / False / True.
# Account on the sbatch line (-A). Predictions: docs/notes/flashinfer_port_plan.md.
#SBATCH -p gpu-short,gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --exclude=d4077
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 00:25:00
#SBATCH -J fiport_xqapdl
#SBATCH -o /home/%u/flashinfer-port/.kv4port/%x-%j.out
set -uo pipefail
module load cuda/12.8.0 2>/dev/null || true
source /scratch/$USER/envs/kv4base/bin/activate
unset PYTHONPATH
export FLASHINFER_WORKSPACE_BASE=/scratch/$USER/fiport_ws_stock073 FLASHINFER_CUDA_ARCH_LIST=9.0a MAX_JOBS=8
C=$HOME/flashinfer-port/.kv4port/xqa_cause.py
OUT=$HOME/flashinfer-port/.kv4port/xqapdl-$SLURM_JOB_ID; mkdir -p $OUT
cd /tmp
hostname; nvidia-smi --query-gpu=name,driver_version,clocks.max.sm --format=csv,noheader
python -c "import flashinfer, os; print('flashinfer', flashinfer.__version__, os.path.dirname(flashinfer.__file__))"
echo "== pdl on/off (graph-timed, 10 calls each)"; date +%T
timeout 1200 python $C pdl 2>&1 | grep -v "cold_l2\|return bench" | tee $OUT/pdl.txt
echo "== done"; date +%T

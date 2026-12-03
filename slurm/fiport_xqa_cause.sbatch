#!/bin/bash
# 11-30: cause of XQA's call-to-call variance (released flashinfer-python 0.7.3 in kv4base, no source tree).
# (1) ncu: per launch, gpu time and per-SM CTA counts at 32x16K (40 launches), 16x16K and 128x16K (20 each);
# (2) batch / context sweep with graph timing. Account on the sbatch line (-A). Predictions: flashinfer_port_plan.md.
#SBATCH -p gpu-short,gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --exclude=d4077
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 00:35:00
#SBATCH -J fiport_xqac
#SBATCH -o /home/%u/flashinfer-port/.kv4port/%x-%j.out
set -uo pipefail
module load cuda/12.8.0 2>/dev/null || true
source /scratch/$USER/envs/kv4base/bin/activate
unset PYTHONPATH
export FLASHINFER_WORKSPACE_BASE=/scratch/$USER/fiport_ws_stock073 FLASHINFER_CUDA_ARCH_LIST=9.0a MAX_JOBS=8
C=$HOME/flashinfer-port/.kv4port/xqa_cause.py
OUT=$HOME/flashinfer-port/.kv4port/xqac-$SLURM_JOB_ID; mkdir -p $OUT
cd /tmp
hostname; nvidia-smi --query-gpu=name,driver_version,clocks.max.sm --format=csv,noheader; ncu --version | tail -1
python -c "import flashinfer, os; print('flashinfer', flashinfer.__version__, os.path.dirname(flashinfer.__file__))"
M=gpu__time_duration.sum,sm__ctas_launched.max,sm__ctas_launched.min,sm__ctas_launched.sum,launch__grid_size,launch__block_size,launch__occupancy_limit_shared_mem,launch__occupancy_limit_registers,launch__occupancy_limit_warps,launch__occupancy_limit_blocks,launch__shared_mem_per_block_dynamic,launch__waves_per_multiprocessor
for cfg in "32 16384 40" "16 16384 20" "128 16384 20"; do
  set -- $cfg
  echo "== ncu B=$1 S=$2 n=$3"; date +%T
  timeout 600 ncu --profile-from-start off --kernel-name regex:kernel_mha --clock-control none --cache-control none \
      --metrics $M --csv --page raw python $C ncu $1 $2 $3 > $OUT/ncu_$1_$2.csv 2> $OUT/ncu_$1_$2.err
  echo "rc=$? $(grep -c kernel_mha $OUT/ncu_$1_$2.csv) launches"; grep -i "pass\|error\|warn" $OUT/ncu_$1_$2.err | grep -v cold_l2 | head -5
  python $C summ $OUT/ncu_$1_$2.csv 2>&1 | grep -v "^  dur" | tee -a $OUT/summary.txt
done
echo "== sweep"; date +%T
timeout 900 python $C sweep 2>&1 | grep -v "cold_l2\|return bench" | tee $OUT/sweep.txt
echo "== done"; date +%T

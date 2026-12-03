#!/bin/bash
# 11-30 diagnostic (H200 SXM, one job): XQA FP8 at 32x16K measured 0.264 ms (11-22, 11-26) and 0.291-0.312 ms
# (three jobs 11-30); XQA sources identical in both trees. Separates library / benchmark history / per-job state:
#   1. xqa_diag.py on the new tree (b2ba4f87)     2. xqa_diag.py on the old tree (4d5bebd7)
#   3. old tree's benchmark (as 12117787)         4. new tree's benchmark (as 12255880)
#   5. xqa_diag.py on the new tree again (drift within the job)
# Account given on the sbatch command line (-A). Predictions: kv4-hopper docs/notes/flashinfer_port_plan.md (11-30).
#SBATCH -p gpu-short,gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --exclude=d4077
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 00:50:00
#SBATCH -J fiport_xqad
#SBATCH -o /home/%u/flashinfer-port/.kv4port/%x-%j.out
set -uo pipefail
module load cuda/12.8.0 2>/dev/null || true
source /scratch/$USER/envs/kv4base/bin/activate
D=$HOME/flashinfer-port/.kv4port/xqa_diag.py
OUT=$HOME/flashinfer-port/.kv4port/xqad-$SLURM_JOB_ID
mkdir -p $OUT
T_NEW=/scratch/$USER/fiport_rb_b2ba4f87
T_OLD=/scratch/$USER/fiport_diag_4d5bebd7
rm -rf $T_OLD && mkdir -p $T_OLD && tar -xzf ~/fiport_rebased/fiport_a_4d5bebd7.tar.gz -C $T_OLD
rsync -a ~/flashinfer-port/3rdparty/ $T_OLD/3rdparty/
rsync -a ~/flashinfer-port/flashinfer/data/ $T_OLD/flashinfer/data/
export FLASHINFER_CUDA_ARCH_LIST=9.0a FLASHINFER_DISABLE_VERSION_CHECK=1 MAX_JOBS=8
hostname; nvidia-smi --query-gpu=name,driver_version,clocks.max.sm --format=csv,noheader
CUPTI=""; PYTHONPATH=/scratch/$USER/fiport_pylib python -c "import cupti" 2>/dev/null && CUPTI="--cupti"; echo "cupti: ${CUPTI:-not available}"
filt() { grep -v "^\[" | grep -v -i "warning\|sm90_nvfp4_\| - INFO - \|return bench"; }
new() { PYTHONPATH=$T_NEW:/scratch/$USER/fiport_pylib FLASHINFER_WORKSPACE_BASE=/scratch/$USER/fiport_ws_rb "$@"; }
old() { PYTHONPATH=$T_OLD:/scratch/$USER/fiport_pylib FLASHINFER_WORKSPACE_BASE=/scratch/$USER/fiport_ws_diag_old "$@"; }

echo "== 1. diag, new tree"; date +%T
(cd $T_NEW && new timeout 600 python $D b2ba4f87 2>&1 | filt | tee $OUT/1_diag_new.txt)
echo "== 2. diag, old tree"; date +%T
(cd $T_OLD && old timeout 900 python $D 4d5bebd7 2>&1 | filt | tee $OUT/2_diag_old.txt)
echo "== 3. benchmark, old tree (as 12117787)"; date +%T
(cd $T_OLD && old timeout 1200 python benchmarks/bench_sm90_nvfp4_decode.py --sweep $CUPTI > $OUT/3_bench_old.txt 2>&1; echo "exit $?")
filt < $OUT/3_bench_old.txt | grep -E "^ +[0-9]+ +[0-9]+ \||xqa  " | head -20
echo "== 4. benchmark, new tree (as 12255880)"; date +%T
(cd $T_NEW && new timeout 1200 python benchmarks/bench_sm90_nvfp4_decode.py --sweep $CUPTI > $OUT/4_bench_new.txt 2>&1; echo "exit $?")
filt < $OUT/4_bench_new.txt | grep -E "^ +[0-9]+ +[0-9]+ \||xqa  " | head -20
echo "== 5. diag, new tree again"; date +%T
(cd $T_NEW && new timeout 600 python $D b2ba4f87 2>&1 | filt | tee $OUT/5_diag_new.txt)
echo "== done"; date +%T

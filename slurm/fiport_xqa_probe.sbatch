#!/bin/bash
# 11-30: XQA variance cause, instrumented build (ncu is not usable on Explorer: ERR_NVGPUCTRPERM).
# main c15d50bc + tools/fiport/xqa_probe.patch (each CTA records %smid and %globaltimer start/end at scratch+256 MiB),
# then: (1) probe: 40 launches per config, CTAs per SM vs kernel span; (2) graph-timed sweep on the probe build.
# Account on the sbatch line (-A). Predictions: docs/notes/flashinfer_port_plan.md.
#SBATCH -p gpu-short,gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --exclude=d4077
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 00:35:00
#SBATCH -J fiport_xqap
#SBATCH -o /home/%u/flashinfer-port/.kv4port/%x-%j.out
set -uo pipefail
module load cuda/12.8.0 2>/dev/null || true
source /scratch/$USER/envs/kv4base/bin/activate
K=$HOME/flashinfer-port/.kv4port
OUT=$K/xqap-$SLURM_JOB_ID; mkdir -p $OUT
T=/scratch/$USER/fiport_probe_c15d50bc
rm -rf $T && mkdir -p $T && tar -xzf ~/fiport_rebased/fiport_main_c15d50bc.tar.gz -C $T || { echo "TREE MISSING"; exit 1; }
rsync -a ~/flashinfer-port/3rdparty/ $T/3rdparty/
rsync -a ~/flashinfer-port/flashinfer/data/ $T/flashinfer/data/
(cd $T && patch -p1 < $K/xqa_probe.patch) || { echo "PATCH FAILED"; exit 1; }
grep -c XQA_PROBE $T/csrc/xqa/mha_sm90.cu
export PYTHONPATH=$T FLASHINFER_WORKSPACE_BASE=/scratch/$USER/fiport_ws_probe FLASHINFER_CUDA_ARCH_LIST=9.0a \
       FLASHINFER_DISABLE_VERSION_CHECK=1 MAX_JOBS=8
cd $T
hostname; nvidia-smi --query-gpu=name,driver_version,clocks.max.sm --format=csv,noheader
python -c "import flashinfer, os; print('flashinfer from', os.path.dirname(flashinfer.__file__))"
echo "== probe"; date +%T
timeout 1200 python $K/xqa_cause.py probe 2>&1 | grep -v "cold_l2\|return bench" | tee $OUT/probe.txt
echo "== sweep (probe build)"; date +%T
timeout 600 python $K/xqa_cause.py sweep 2>&1 | grep -v "cold_l2\|return bench" | tee $OUT/sweep.txt
echo "== done"; date +%T

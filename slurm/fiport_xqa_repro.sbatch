#!/bin/bash
# 11-30: clean-install repro for the XQA variance issue draft (docs/drafts/flashinfer_issue_xqa_variance.md):
# collect_env + tools/fiport/xqa_variance_repro.py on (A) the released flashinfer-python 0.7.3 wheel in kv4base
# (no PYTHONPATH tree) and (B) unmodified main c15d50bc (git archive). Account on the sbatch line (-A).
#SBATCH -p gpu-short,gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --exclude=d4077
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 00:30:00
#SBATCH -J fiport_xqar
#SBATCH -o /home/%u/flashinfer-port/.kv4port/%x-%j.out
set -uo pipefail
module load cuda/12.8.0 2>/dev/null || true
source /scratch/$USER/envs/kv4base/bin/activate
R=$HOME/flashinfer-port/.kv4port/xqa_variance_repro.py
OUT=$HOME/flashinfer-port/.kv4port/xqar-$SLURM_JOB_ID; mkdir -p $OUT
T=/scratch/$USER/fiport_main_c15d50bc
rm -rf $T && mkdir -p $T && tar -xzf ~/fiport_rebased/fiport_main_c15d50bc.tar.gz -C $T || { echo "MAIN TREE MISSING: part B skipped"; TREE_BAD=1; }
rsync -a ~/flashinfer-port/3rdparty/ $T/3rdparty/
rsync -a ~/flashinfer-port/flashinfer/data/ $T/flashinfer/data/
export FLASHINFER_CUDA_ARCH_LIST=9.0a FLASHINFER_DISABLE_VERSION_CHECK=1 MAX_JOBS=8
hostname; nvidia-smi --query-gpu=name,driver_version,clocks.max.sm --format=csv,noheader
filt() { grep -v "^\[" | grep -v -i " - INFO - "; }
PARTS=${PARTS:-AB}; echo "parts: $PARTS"
if [[ $PARTS == *A* ]]; then
echo "== A. released wheel"; date +%T
(cd /tmp && unset PYTHONPATH; export FLASHINFER_WORKSPACE_BASE=/scratch/$USER/fiport_ws_stock073
 python -c "import flashinfer, os; print('flashinfer', flashinfer.__version__, os.path.dirname(flashinfer.__file__))"
 python -m flashinfer.collect_env > $OUT/A_collect_env.txt 2>&1; echo "collect_env exit $?"
 timeout 900 python $R 10 2>&1 | filt | tee $OUT/A_repro.txt)
fi
if [[ $PARTS == *B* && -z ${TREE_BAD:-} ]]; then
echo "== B. main c15d50bc"; date +%T
(cd $T && export PYTHONPATH=$T FLASHINFER_WORKSPACE_BASE=/scratch/$USER/fiport_ws_main
 python -c "import flashinfer, os; print('flashinfer', flashinfer.__version__, os.path.dirname(flashinfer.__file__))"
 python -m flashinfer.collect_env > $OUT/B_collect_env.txt 2>&1; echo "collect_env exit $?"
 timeout 900 python $R 10 2>&1 | filt | tee $OUT/B_repro.txt)
fi
echo "== done"; date +%T

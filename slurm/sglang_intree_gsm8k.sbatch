#!/bin/bash
# 12-17: GSM8K through the in-tree SGLang port (branch sm90-nvfp4-kv at ~/sglang-kv4 on PYTHONPATH, no plugin), any H200.
#   sbatch -J sglig -p gpu-short --gres=gpu:h200:1 -c 16 --mem=64G -t 00:50:00 slurm/sglang_intree_gsm8k.sbatch
#SBATCH -o logs/%x-%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
echo "host $(hostname) job ${SLURM_JOB_ID:-none} KV4_COMMIT=${KV4_COMMIT:-unset}"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
export HF_HOME=/scratch/$USER/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
module load cuda/13.2.0 2>/dev/null || true
LIB=$(readlink -e /scratch/$USER/envs/cuda13compat/cuda-compat/libcuda.so.1) || { echo "compat libcuda missing"; exit 3; }
DRV=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
if [ "${DRV:-0}" -lt 580 ]; then export LD_LIBRARY_PATH=$(dirname $LIB):${LD_LIBRARY_PATH:-}; fi
V=/scratch/$USER/envs/sglang_main_d1598dfe2419
export PATH=$V/bin:$PATH
export PYTHONPATH=$HOME/sglang-kv4/python:/scratch/$USER/envs/pytest_overlay SGLANG_JIT_CACHE_DIR=/scratch/$USER/sgl_jit_cache_kv4
python -c 'import sglang; print("sglang from", sglang.__file__)'
# TESTS: pytest files (relative to ~/sglang-kv4) run first; any failure stops the job before GSM8K
for T in ${TESTS:-}; do
  echo "=== pytest $T"
  (cd $HOME/sglang-kv4 && python -m pytest -q -x -p no:cacheprovider $T 2>&1 | tail -40; exit ${PIPESTATUS[0]})
  rc=$?; echo "RESULT rc pytest $T $rc"
  [ $rc -eq 0 ] || exit 5
done
OUT=results/sglang_kv4
mkdir -p $OUT
for SPEC in ${SPECS:-"meta-llama/Llama-3.1-8B:Llama-3.1-8B"}; do
  M=${SPEC%%:*}; T=${SPEC##*:}
  for C in ${CONFIGS:-nvfp4 nvfp4rot fp8}; do
    echo "=== $T $C"
    python bench/sglang_gsm8k.py --config $C --model $M ${LIMIT:+--limit $LIMIT} --out $OUT/intree_gsm8k_${T}_${C}_${SLURM_JOB_ID}.json 2>&1 | grep -E "^RESULT|Error|error|Traceback|raise|NotImplemented" | head -40
    echo "RESULT rc $T $C ${PIPESTATUS[0]}"
  done
done

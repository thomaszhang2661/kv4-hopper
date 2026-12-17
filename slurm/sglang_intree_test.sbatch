#!/bin/bash
# 12-17: pytest of the in-tree SGLang port (branch sm90-nvfp4-kv, rsynced to ~/sglang-kv4) on any SM90 GPU, with the
# SGLang main env's packages; our python/ tree goes first on PYTHONPATH. TESTS = test files relative to ~/sglang-kv4.
#   sbatch -J sglit -p sharing --gres=gpu:h200:1 -c 8 --mem=48G -t 00:40:00 slurm/sglang_intree_test.sbatch
#SBATCH -o logs/%x-%j.out
set -uo pipefail
echo "host $(hostname) job ${SLURM_JOB_ID:-none}"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
export HF_HOME=/scratch/$USER/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
module load cuda/13.2.0 2>/dev/null || true
LIB=$(readlink -e /scratch/$USER/envs/cuda13compat/cuda-compat/libcuda.so.1) || { echo "compat libcuda missing"; exit 3; }
DRV=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
if [ "${DRV:-0}" -lt 580 ]; then export LD_LIBRARY_PATH=$(dirname $LIB):${LD_LIBRARY_PATH:-}; fi
V=/scratch/$USER/envs/sglang_main_d1598dfe2419
export PATH=$V/bin:$PATH
SRC=$HOME/sglang-kv4
export PYTHONPATH=$SRC/python:/scratch/$USER/envs/pytest_overlay
export SGLANG_JIT_CACHE_DIR=/scratch/$USER/sgl_jit_cache_kv4 SGLANG_JIT_LOG_RESOURCE_USAGE=${LOGRES:-0}
cd $SRC
python -c 'import sglang, sys; print("sglang from", sglang.__file__)'
for T in ${TESTS:-test/registered/kernels/ops/attention/test_sm90_nvfp4_decode.py}; do
  echo "=== $T"
  python -m pytest -q -x -p no:cacheprovider ${PYARGS:-} $T 2>&1 | tail -${TAIL:-40}
  echo "RESULT rc $T ${PIPESTATUS[0]}"
done

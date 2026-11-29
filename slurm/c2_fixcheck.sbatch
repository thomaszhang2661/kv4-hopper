#!/bin/bash
# 11-23 C2 store fix iteration (docs/c2_log.md): one job, one node: bench/c2_check.py check + small (kv4base env: store
# bit-exactness, kernel checks, isolated store timing), then the in-graph decode profile k8 vs c2 at 1 x 16K
# (vLLM env, bench/decode_smallbatch_profile.py). The profile runs only if the checks pass.
#   sbatch -J kv4c2fx -p sharing --gres=gpu:h200:1 --export=ALL,KV4_COMMIT=<hash> slurm/c2_fixcheck.sbatch
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH -t 00:50:00
#SBATCH -o logs/%x-%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
echo "host $(hostname) job ${SLURM_JOB_ID:-none} KV4_COMMIT=${KV4_COMMIT:-unset}"
(
  module load cuda/12.8.0 2>/dev/null || true
  source /scratch/$USER/envs/kv4base/bin/activate
  export PYTHONPATH=$SLURM_SUBMIT_DIR TORCH_EXTENSIONS_DIR=/scratch/$USER/torch_ext_c2_$(basename $SLURM_SUBMIT_DIR) TORCH_CUDA_ARCH_LIST=9.0a MAX_JOBS=16
  python bench/c2_check.py check
  python bench/c2_check.py small
) 2>&1 | tee logs/c2fixcheck-$SLURM_JOB_ID.log
grep -q "^all checks ok" logs/c2fixcheck-$SLURM_JOB_ID.log || { echo "checks failed: no profile"; exit 1; }
module load cuda/13.2.0 2>/dev/null || true
export HF_HOME=/scratch/$USER/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_CACHE_ROOT=/scratch/$USER/vllm_cache
COMPAT=$(dirname $(find /scratch/$USER/envs/cuda13compat -name "libcuda.so.1" | head -1))
DRV=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
if [ "${DRV:-0}" -lt 580 ]; then export LD_LIBRARY_PATH=$COMPAT:${LD_LIBRARY_PATH:-}; fi
source /scratch/$USER/envs/vllm/bin/activate
export PYTHONPATH=$SLURM_SUBMIT_DIR:$SLURM_SUBMIT_DIR/integrations/vllm_plugin TORCH_EXTENSIONS_DIR=/scratch/$USER/torch_ext_vllm_$(basename $SLURM_SUBMIT_DIR) TORCH_CUDA_ARCH_LIST=9.0a MAX_JOBS=16
mkdir -p results/profile_c2
python bench/decode_smallbatch_profile.py k8,c2 --shapes 1x16384 --out results/profile_c2
echo done

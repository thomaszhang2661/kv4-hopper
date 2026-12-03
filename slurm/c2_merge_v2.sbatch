#!/bin/bash
# 11-22 (later) C2 v2-style sink merge (docs/c2_log.md, "C2 v2 sink merge"). PARTS ('+' list, default check+fwd):
#   build  CPU (-p short): JIT-build decode_fp4_k8 (+ merge, store_fp4) in both envs into the dirs the other parts use
#          (compile errors without holding a GPU; import may fail without a driver, the build is cached)
#   check  kv4base env: bench/c2_merge_v2_check.py --check --timing (old vs v2 C2 merge, fp32; e2e at 16 / 33 splits;
#          kernel timing at B = 1). Later parts run only if it passes.
#   e2e    vLLM env: bench/plugin_cached_kv_check.py with KV4_K8=2 KV4_C2_MERGE=v2 (prefix-cache and chunked needles).
#   fwd    vLLM env: vllm bench forward, Llama-3.1-8B, fp8_fi_xqa / plugin_recipe_k8 (main defaults) /
#          plugin_recipe_c2 (old C2 merge) / plugin_recipe_c2m2 (KV4_C2_MERGE=v2), the 9 cases, one node.
#   sbatch -J kv4c2m2 -p gpu-short,gpu --gres=gpu:h200:1 --exclude=d4077 --export=ALL,KV4_COMMIT=<h>,PARTS=check+fwd slurm/c2_merge_v2.sbatch
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH -t 00:45:00
#SBATCH -o logs/%x-%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
# PARTS separated by '+' (a ',' inside --export=...,PARTS=a,b ends the variable: 12076355 / 12076356 got PARTS=check)
PARTS=${PARTS:-check+fwd}
has() { [[ "+${PARTS//,/+}+" == *"+$1+"* ]]; }
echo "host $(hostname) job ${SLURM_JOB_ID:-none} KV4_COMMIT=${KV4_COMMIT:-unset} PARTS=$PARTS"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null || echo "no GPU"
if has build; then
  for envn in kv4base vllm; do
    (
      if [ $envn = kv4base ]; then
        module load cuda/12.8.0 2>/dev/null || true; source /scratch/$USER/envs/kv4base/bin/activate
        export TORCH_EXTENSIONS_DIR=/scratch/$USER/torch_ext_c2_$(basename $SLURM_SUBMIT_DIR)
      else
        module load cuda/13.2.0 2>/dev/null || true; source /scratch/$USER/envs/vllm/bin/activate
        export TORCH_EXTENSIONS_DIR=/scratch/$USER/torch_ext_vllm_$(basename $SLURM_SUBMIT_DIR)
      fi
      export PYTHONPATH=$SLURM_SUBMIT_DIR TORCH_CUDA_ARCH_LIST=9.0a MAX_JOBS=16
      for e in decode_fp4_k8 merge store_fp4 decode_fp4; do
        python -c "import importlib; importlib.import_module('kv4_hopper.cuda.$e').ext()" > logs/c2m2build-$SLURM_JOB_ID-$envn-$e.log 2>&1
        if grep -q -E "error:|Error building" logs/c2m2build-$SLURM_JOB_ID-$envn-$e.log; then echo "BUILD $envn $e FAILED"; grep -m5 -E "error" logs/c2m2build-$SLURM_JOB_ID-$envn-$e.log; exit 1; fi
        echo "BUILD $envn $e ok (import: $(tail -1 logs/c2m2build-$SLURM_JOB_ID-$envn-$e.log | cut -c1-120))"
      done
    ) || exit 1
  done
fi
if has check; then
  (
    module load cuda/12.8.0 2>/dev/null || true
    source /scratch/$USER/envs/kv4base/bin/activate
    export PYTHONPATH=$SLURM_SUBMIT_DIR TORCH_EXTENSIONS_DIR=/scratch/$USER/torch_ext_c2_$(basename $SLURM_SUBMIT_DIR) TORCH_CUDA_ARCH_LIST=9.0a MAX_JOBS=16
    python bench/c2_merge_v2_check.py --check --timing
  ) 2>&1 | tee logs/c2m2check-$SLURM_JOB_ID.log
  grep -q "^CHECK all PASS" logs/c2m2check-$SLURM_JOB_ID.log || { echo "checks failed: stopping"; exit 1; }
fi
module load cuda/13.2.0 2>/dev/null || true
export HF_HOME=/scratch/$USER/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_CACHE_ROOT=/scratch/$USER/vllm_cache
COMPAT=$(dirname $(find /scratch/$USER/envs/cuda13compat -name "libcuda.so.1" | head -1))
DRV=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
if [ "${DRV:-0}" -lt 580 ]; then export LD_LIBRARY_PATH=$COMPAT:${LD_LIBRARY_PATH:-}; fi
source /scratch/$USER/envs/vllm/bin/activate
export PYTHONPATH=$SLURM_SUBMIT_DIR:$SLURM_SUBMIT_DIR/integrations/vllm_plugin TORCH_EXTENSIONS_DIR=/scratch/$USER/torch_ext_vllm_$(basename $SLURM_SUBMIT_DIR) TORCH_CUDA_ARCH_LIST=9.0a MAX_JOBS=16
if has e2e; then
  KV4_K8=2 KV4_C2_MERGE=v2 KV4_CALIB=results/calib/Llama-3.1-8B.pt python bench/plugin_cached_kv_check.py
  echo "=== e2e exit $?"
fi
if has fwd; then
  KV4_CALIB=results/calib/Llama-3.1-8B.pt python bench/vllm_forward_matrix.py --model meta-llama/Llama-3.1-8B \
    --configs fp8_fi_xqa,plugin_recipe_k8,plugin_recipe_c2,plugin_recipe_c2m2 --out-dir results/vllm_forward_c2_mergev2
  echo "=== fwd exit $?"
fi
echo done

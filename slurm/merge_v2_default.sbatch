#!/bin/bash
# 11-22 check before making KV4_MERGE=v2 (+ 33 splits at B = 1) the default (docs/smallbatch_merge_log.md), one job,
# H200 SXM. With KV4_MERGE=v2 KV4_MAX_SPLITS_B1=33 exported for the test parts; the comparisons name both paths:
#   1. vllm bench forward (timed first): Llama-3.1-8B and Qwen2.5-7B-Instruct, old merge / v2 at 16 / v2 at 33 (B=1)
#      / old again
#   2. wikitext-2 perplexity (16 x 8192, prompt logprobs = prefill), recipe with v1 vs v2, both models
#   3. decode-path check (bench/merge_v2_decode_check.py, greedy 128 tokens, B = 1 x 16K and B = 8 x 4K), both models
#   4. bench/merge_v2_check.py --check, bench/plugin_cached_kv_check.py (prefix + chunked) with v2 on
#   5. python -m pytest tests (kernel env), v2 on (tests/gpu now includes merge_v2_check)
# Last line: MERGE V2 DEFAULT CHECK PASSED / FAILED.
#   sbatch -J kv4mv2d -p gpu-short,gpu --gres=gpu:h200:1 --exclude=d4052,d4077 \
#     --export=ALL,KV4_COMMIT=<hash> slurm/merge_v2_default.sbatch
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH -t 01:55:00
#SBATCH -o logs/%x-%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
D=$(basename $SLURM_SUBMIT_DIR)
echo "host $(hostname) job ${SLURM_JOB_ID:-none} KV4_COMMIT=${KV4_COMMIT:-unset}"
nvidia-smi --query-gpu=name,driver_version,clocks.max.sm --format=csv,noheader
mkdir -p results/merge_v2_default
OUT=results/merge_v2_default
LL=meta-llama/Llama-3.1-8B QW=Qwen/Qwen2.5-7B-Instruct
LLC=results/calib/Llama-3.1-8B.pt QWC=results/calib/Qwen2.5-7B-Instruct.pt
# 11-22: PARTS selects sections (default all), so the timed part runs on SXM and the untimed ones can go to sharing
# (joined by +, e.g. PARTS=1+5: --export splits on commas)
want() { [[ "+${PARTS:-1+2+3+4+5}+" == *"+$1+"* ]]; }
echo "PARTS=${PARTS:-1+2+3+4+5}"
rc=0
if want 1 || want 2 || want 3 || want 4; then
(
  module load cuda/13.2.0 2>/dev/null || true
  export HF_HOME=/scratch/$USER/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_CACHE_ROOT=/scratch/$USER/vllm_cache
  COMPAT=$(dirname $(find /scratch/$USER/envs/cuda13compat -name "libcuda.so.1" | head -1))
  DRV=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
  if [ "${DRV:-0}" -lt 580 ]; then export LD_LIBRARY_PATH=$COMPAT:${LD_LIBRARY_PATH:-}; fi
  source /scratch/$USER/envs/vllm/bin/activate
  export PYTHONPATH=$SLURM_SUBMIT_DIR:$SLURM_SUBMIT_DIR/integrations/vllm_plugin TORCH_EXTENSIONS_DIR=/scratch/$USER/torch_ext_vllm_$D \
         TORCH_CUDA_ARCH_LIST=9.0a MAX_JOBS=16
  F=plugin_recipe_mv1,plugin_recipe_mv2_16,plugin_recipe_mv2_b1,plugin_recipe_mv1_rep
  ok=0
  if want 1; then
    echo "=== 1. forward"
    KV4_CALIB=$LLC python bench/vllm_forward_mergev2.py --configs $F --model $LL --out-dir $OUT \
      --cases b1_16k=1*1@16384 b1_32k=1*1@32768 b1_64k=1*1@65536 b4_32k=4*1@32768 b8_16k=8*1@16384 b32_16k=32*1@16384
    KV4_CALIB=$QWC python bench/vllm_forward_mergev2.py --configs $F --model $QW --out-dir $OUT --max-model-len 32768 \
      --cases b1_16k=1*1@16384 b1_31k=1*1@31744 b8_16k=8*1@16384
  fi
  if want 2; then
    echo "=== 2. perplexity"
    KV4_CALIB=$LLC python bench/vllm_prompt_ppl.py --configs plugin_recipe_mv1,plugin_recipe_mv2 --model $LL
    KV4_CALIB=$QWC python bench/vllm_prompt_ppl.py --configs plugin_recipe_mv1,plugin_recipe_mv2 --model $QW
  fi
  if want 3; then
    echo "=== 3. decode-path check"
    KV4_CALIB=$LLC python bench/merge_v2_decode_check.py --model $LL --out $OUT || ok=1
    KV4_CALIB=$QWC python bench/merge_v2_decode_check.py --model $QW --out $OUT || ok=1
  fi
  if want 4; then
    echo "=== 4. merge check, cached-KV plugin check (v2 on)"
    python bench/merge_v2_check.py --check || ok=1
    KV4_MERGE=v2 KV4_MAX_SPLITS_B1=33 python bench/plugin_cached_kv_check.py || ok=1
  fi
  exit $ok
) || rc=1
fi
if want 5; then
(
  echo "=== 5. pytest tests (v2 on)"
  module load cuda/12.8.0 2>/dev/null || true
  source /scratch/$USER/envs/kv4base/bin/activate
  export PYTHONPATH=$SLURM_SUBMIT_DIR TORCH_EXTENSIONS_DIR=/scratch/$USER/torch_ext_$D TORCH_CUDA_ARCH_LIST=9.0a MAX_JOBS=16
  KV4_MERGE=v2 KV4_MAX_SPLITS_B1=33 python -m pytest -q -rs tests
) || rc=1
fi
if want 6; then  # 11-22: the format / Triton tests that failed in 12073147, with the old merge (they never use it)
(
  echo "=== 6. pytest tests/test_formats.py tests/test_kernels.py (KV4_MERGE=v1)"
  module load cuda/12.8.0 2>/dev/null || true
  source /scratch/$USER/envs/kv4base/bin/activate
  export PYTHONPATH=$SLURM_SUBMIT_DIR TORCH_EXTENSIONS_DIR=/scratch/$USER/torch_ext_$D TORCH_CUDA_ARCH_LIST=9.0a MAX_JOBS=16
  KV4_MERGE=v1 python -m pytest -q -rs tests/test_formats.py tests/test_kernels.py
) || rc=1
fi
echo "MERGE V2 DEFAULT CHECK (parts ${PARTS:-1+2+3+4+5}) $([ $rc = 0 ] && echo PASSED || echo FAILED)"
exit $rc

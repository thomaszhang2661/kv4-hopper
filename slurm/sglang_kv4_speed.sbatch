#!/bin/bash
# SGLang decode-step speed (12-16): bf16 (FA3), fp8_e4m3 (FA3), kv4 (plugin) in one job on one H200 SXM, through
# SGLang's static-batch benchmark (sglang.benchmark.model_batch, which does not load plugins itself: loaded here first).
# Same engine settings for all configs; median decode latency per (batch, context) from its jsonl.
#   sbatch -J kv4sgs -p gpu-short --gres=gpu:h200:1 --exclude=d4077 -c 16 --mem=96G -t 01:00:00 \
#     --export=ALL,KV4_COMMIT=$(git rev-parse --short HEAD) slurm/sglang_kv4_speed.sbatch
#SBATCH -o logs/%x-%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/sglang_env.sh
OUT=results/sglang_kv4
mkdir -p $OUT
for C in ${CONFIGS:-bf16 fp8 kv4}; do
  case $C in
    kv4) A="--kv-cache-dtype kv4_nvfp4 --attention-backend kv4" ;;
    fp8) A="--kv-cache-dtype fp8_e4m3 --attention-backend fa3" ;;
    bf16) A="--attention-backend fa3" ;;
  esac
  # shape sets "batch sizes|context lengths", ";"-separated: model_batch prefills a whole batch at once, so <= ~262K
  # tokens per set
  IFS=";" read -ra SA <<< "${SETS:-1 8|16384 32768;32|4096 8192;64|4096}"
  for SET in "${SA[@]}"; do
    echo "=== $C ${SET}"
    python -c 'import sys, runpy; from sglang.srt.plugins import load_plugins; load_plugins(); sys.argv = ["model_batch"] + sys.argv[1:]; runpy.run_module("sglang.benchmark.model_batch", run_name="__main__", alter_sys=True)' \
      --model-path $MODEL --page-size 64 --mem-fraction-static ${MEMF:-0.60} $A \
      --batch-size ${SET%%|*} --input-len ${SET##*|} --output-len ${OL:-64} \
      --run-name ${C}_${SLURM_JOB_ID} --result-filename $OUT/speed_${SLURM_JOB_ID}.jsonl 2>&1 | grep -E "^Decode\.|^Prefill\.|max_total_num_tokens|Error|error|Traceback|Batch size: [0-9]+, latency" | grep -v "^Decode [1-9]"
    echo "RESULT rc $C ${SET} ${PIPESTATUS[0]}"
  done
done
grep -h . $OUT/speed_${SLURM_JOB_ID}.jsonl | sed 's/^/RESULT /'

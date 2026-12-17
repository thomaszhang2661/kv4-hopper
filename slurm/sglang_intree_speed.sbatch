#!/bin/bash
# 12-17: decode-step speed of the in-tree SGLang port (branch sm90-nvfp4-kv at ~/sglang-kv4 on PYTHONPATH, no plugin):
# bf16 (FA3), fp8_e4m3 (FA3), nvfp4 (sm90_nvfp4) in one job on one H200 SXM; same shapes and settings as
# slurm/sglang_kv4_speed.sbatch (job 12685823).
#   sbatch -J sglis -p gpu-short --gres=gpu:h200:1 --exclude=d4077 -c 16 --mem=96G -t 00:50:00 slurm/sglang_intree_speed.sbatch
#SBATCH -o logs/%x-%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
echo "host $(hostname) job ${SLURM_JOB_ID:-none}"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
export HF_HOME=/scratch/$USER/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
module load cuda/13.2.0 2>/dev/null || true
V=/scratch/$USER/envs/sglang_main_d1598dfe2419
export PATH=$V/bin:$PATH
export PYTHONPATH=$HOME/sglang-kv4/python:/scratch/$USER/envs/pytest_overlay SGLANG_JIT_CACHE_DIR=/scratch/$USER/sgl_jit_cache_kv4
MODEL=${MODEL:-meta-llama/Llama-3.1-8B}
OUT=results/sglang_kv4
mkdir -p $OUT
for C in ${CONFIGS:-bf16 fp8 nvfp4}; do
  case $C in
    nvfp4) A="--kv-cache-dtype nvfp4" ;;
    fp8) A="--kv-cache-dtype fp8_e4m3 --attention-backend fa3" ;;
    bf16) A="--attention-backend fa3" ;;
  esac
  IFS=";" read -ra SA <<< "${SETS:-1 8|16384 32768;32|4096 8192;64|4096}"
  for SET in "${SA[@]}"; do
    echo "=== $C ${SET}"
    python -m sglang.benchmark.model_batch --model-path $MODEL --page-size 64 --mem-fraction-static ${MEMF:-0.60} $A \
      --batch-size ${SET%%|*} --input-len ${SET##*|} --output-len ${OL:-64} \
      --run-name ${C}_${SLURM_JOB_ID} --result-filename $OUT/intree_speed_${SLURM_JOB_ID}.jsonl 2>&1 | grep -E "^Decode\.|max_total_num_tokens|Error|error|Traceback" | head -20
    echo "RESULT rc $C ${SET} ${PIPESTATUS[0]}"
  done
done
grep -h . $OUT/intree_speed_${SLURM_JOB_ID}.jsonl | sed 's/^/RESULT /'

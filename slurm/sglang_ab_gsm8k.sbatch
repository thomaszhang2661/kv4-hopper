#!/bin/bash
# 12-17: GSM8K for the two upstream versions in SGLang, two models in one job (accuracy only, any H200):
# bf16 (FA3), fp8_e4m3 (FA3), kv4a = plain NVFP4 K, kv4b = Hadamard-rotated K (both global scale 1.0, no calibration),
# kv4 = rotated K + calibrated scales + K mean (the 12-16 config).
#   sbatch -J kv4ab -p sharing --gres=gpu:h200:1 -c 16 --mem=64G -t 00:50:00 \
#     --export=ALL,KV4_COMMIT=$(git rev-parse --short HEAD) slurm/sglang_ab_gsm8k.sbatch
#SBATCH -o logs/%x-%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/sglang_env.sh
OUT=results/sglang_kv4
mkdir -p $OUT
for SPEC in ${SPECS:-"meta-llama/Llama-3.1-8B:Llama-3.1-8B" "Qwen/Qwen2.5-7B-Instruct:Qwen2.5-7B-Instruct"}; do
  M=${SPEC%%:*}; T=${SPEC##*:}
  for C in ${CONFIGS:-bf16 fp8 kv4a kv4b kv4}; do
    echo "=== $T $C"
    KV4_CALIB=results/calib/$T.pt python bench/sglang_gsm8k.py --config $C --model $M --out $OUT/ab_gsm8k_${T}_${C}_${SLURM_JOB_ID}.json
    echo "RESULT rc $T $C $?"
  done
done

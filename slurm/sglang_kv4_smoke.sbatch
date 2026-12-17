#!/bin/bash
# SGLang kv4 plugin smoke test (12-16): kv4 then bf16 (FA3) in one job; SCRIPT=bench/sglang_gsm8k.py CONFIGS="bf16 fp8 kv4" for GSM8K, SGLang main d1598dfe2419 env (CUDA 13.2).
# The plugin is not pip-installed into the shared env: its entry point comes from a dist-info in an overlay dir on
# PYTHONPATH (importlib.metadata finds it there), so other users of the env never load it.
#   sbatch -J kv4sgl -p sharing --gres=gpu:h200:1 -c 16 --mem=64G -t 00:55:00 \
#     --export=ALL,KV4_COMMIT=$(git rev-parse --short HEAD) slurm/sglang_kv4_smoke.sbatch
#SBATCH -o logs/%x-%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/sglang_env.sh
OUT=results/sglang_kv4
mkdir -p $OUT
for C in ${CONFIGS:-kv4 bf16}; do
  echo "=== $C"
  S=${SCRIPT:-bench/sglang_kv4_smoke.py}
  python $S --config $C --model $MODEL --out $OUT/$(basename $S .py)_${C}_${SLURM_JOB_ID}.json
  echo "RESULT rc $C $?"
done

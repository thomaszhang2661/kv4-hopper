#!/bin/bash
# 12-03: run-to-run flips per KV format from existing MATH-500 outputs (no new generation, CPU only).
# Pre-registration: kv-silent-failures docs/plan.md, 12-03 entry. Script: bench/flip_pairs.py.
#   sbatch -J kv4flips -p short --export=ALL,KV4_COMMIT=<h> slurm/flip_pairs.sbatch
#SBATCH -p short
#SBATCH -c 2
#SBATCH --mem=4G
#SBATCH -t 00:30:00
#SBATCH -o logs/%x-%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
echo "host $(hostname) job ${SLURM_JOB_ID:-none} KV4_COMMIT=${KV4_COMMIT:-unset}"
PY=/scratch/$USER/envs/kv4base/bin/python
R=results/vllm_reasoning
UQ=ultraquant_4bit_KV4_VLLM1_KV4_FORMATnvfp4

$PY bench/flip_pairs.py --model "Qwen2.5-7B-Instruct (500)" \
  bf16="${R}_q25_7bi_500*_auto.csv" \
  fp8_at0="${R}_q25_7bi_500*_fp8_skip0.csv" \
  nvfp4_stock_at0="${R}_q25_7bi_500nv*_nvfp4_skip0.csv" \
  nvfp4_stock="${R}_q25_7bi_500nv*_nvfp4.csv" \
  nvfp4_plugin_at0="${R}_q25_7bi_500*_${UQ}_KV4_BOUNDARY0.csv" \
  recipe="${R}_q25_7bi_500_${UQ}_KV4_KMEAN1_KV4_SINKS1_KV4_BOUNDARY0.csv|${R}_q25_7bi_500[rs][0-9]_${UQ}_KV4_BOUNDARY0_KV4_KMEAN1_KV4_SINKS1.csv"
echo
$PY bench/flip_pairs.py --model "R1-Distill-Qwen-7B (500)" \
  bf16="${R}_r1q7b_500*_auto.csv" \
  fp8_at0="${R}_r1q7b_500*_fp8_skip0.csv" \
  recipe="${R}_r1q7b_500*_${UQ}_*KMEAN1*.csv"
echo
$PY bench/flip_pairs.py --model "R1-Distill-Llama-8B (500, tokenizer fixed)" \
  bf16="${R}_r1llama8b_tf500*_auto.csv" \
  nvfp4_stock="${R}_r1llama8b_tf500nv*_nvfp4.csv" \
  recipe="${R}_r1llama8b_tf500*_${UQ}_*KMEAN1*.csv"
echo
$PY bench/flip_pairs.py --model "Phi-4 (500)" \
  bf16="${R}_phi-4_500*_auto.csv" \
  nvfp4_stock="${R}_phi-4_500nv*_nvfp4.csv" \
  recipe="${R}_phi-4_500_${UQ}_KV4_KMEAN1_KV4_SINKS1_KV4_BOUNDARY0.csv|${R}_phi-4_500s[12]_${UQ}_KV4_KMEAN1_KV4_SINKS1_KV4_BOUNDARY0.csv"
echo
$PY bench/flip_pairs.py --model "Qwen3-32B thinking (200)" \
  bf16="${R}_Qwen3-32B_think200s*_auto.csv" \
  fp8_at0="${R}_Qwen3-32B_think200s*_fp8_skip0.csv" \
  recipe="${R}_Qwen3-32B_think200s*_${UQ}_*KMEAN1*.csv"
echo "done"

#!/bin/bash
# Per-pipe issue budget of the Table 3 kernels + ours (review r3 #8, 12-02): bench/pipe_budget.py over existing
# NVBit opcode_hist logs (H200 SXM, B = 32, S = 16K) with the measured times of the same shape. CPU only, seconds.
#   sbatch -J kv4pipeb slurm/pipe_budget.sbatch
#SBATCH -p short
#SBATCH -c 1
#SBATCH --mem=2G
#SBATCH -t 00:10:00
#SBATCH -o logs/%x-%j.out
set -uo pipefail
source /scratch/$USER/envs/kv4base/bin/activate
cd "$SLURM_SUBMIT_DIR"
echo "host $(hostname) job $SLURM_JOB_ID KV4_COMMIT=${KV4_COMMIT:-?} $(date +%T)"
# times (ms) at 32 x 16K, unrounded, from the CSVs behind Table 3 and the cumulative ablation:
#   Triton NVFP4   results/bench_decode_H200_t38_b32.csv kernel_nvfp4         0.7236
#   FlashInfer     results/bench_flashinfer_H200_p32.csv nvfp4 fa2 tc=1         0.6666
#   UltraQuant     results/nvbit_uq/uq_time_H200.csv uq_stock (SXM, 12073570)   1.444
#   BitDecoding    results/bench_bitdecoding_H200_b32.csv                       0.4683
#   XQA (page 16)  results/xqa_compare_H200_v1.csv xqa_fp8_p16                  0.2565
#   ours (shipped) results/ablation_cumul_H200_v1.csv abl7 (Table cumul)        0.1882
python -c "import py_compile; py_compile.compile('bench/pipe_budget.py', doraise=True)" && echo "py_compile ok"
python bench/pipe_budget.py \
  triton_nvfp4=logs/nvbit/ours_nvfp4.log@0.7236 \
  fi_nvfp4=logs/nvbit/fi_nvfp4.log@0.6666 \
  uq_stock=results/nvbit_uq/uq_stock_12073570.log@1.444 \
  bd_int4=logs/nvbit/bd_int4.log@0.4683 \
  xqa_p16=logs/nvbit/xqa_p16.log@0.2565 \
  ours_shipped=$HOME/kv4-p2/logs/nvbit-p2-12070236/abl7_32x16384.log@0.1882
echo "== done $(date +%T)"

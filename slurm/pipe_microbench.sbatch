#!/bin/bash
# 11-23: per-instruction throughput/latency and read-only vs copy bandwidth (bench/pipe_microbench.cu).
#   sbatch -J kv4pipe -p gpu-short,gpu --gres=gpu:h200:1 --exclude=d4077 --export=ALL,KV4_COMMIT=<hash> slurm/pipe_microbench.sbatch
#SBATCH -p gpu-short
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 00:20:00
#SBATCH -o logs/%x-%j.out

set -uo pipefail
module load cuda/12.8.0 2>/dev/null || true
cd "$SLURM_SUBMIT_DIR"
nvidia-smi --query-gpu=name,driver_version,clocks.max.sm --format=csv,noheader
echo "KV4_COMMIT=${KV4_COMMIT:-unset} host $(hostname) job ${SLURM_JOB_ID:-none}"
OUT=results/pipe_microbench; mkdir -p $OUT
BIN=/tmp/pipe_microbench_$SLURM_JOB_ID
nvcc -O3 -arch=sm_90a -o $BIN bench/pipe_microbench.cu || exit 1
# SASS check: the opcodes inside each throughput kernel's loop
cuobjdump -sass $BIN > $OUT/sass_${SLURM_JOB_ID}.txt
for k in lop3 prmt iadd shf imad ffma hmul2 f2fp ex2; do
  echo "SASS tput_$k: $(awk -v k="tput_$k" '/Function :/{f=($0 ~ k"P")} f' $OUT/sass_${SLURM_JOB_ID}.txt | grep -o -E '^ +/\*[0-9a-f]+\*/ +[A-Z][A-Z0-9_.]+' | awk '{print $2}' | sort | uniq -c | sort -rn | head -4 | tr '\n' ' ')"
done
# sample the SM clock while the benchmark runs
( for i in $(seq 1 60); do nvidia-smi --query-gpu=clocks.sm --format=csv,noheader,nounits; sleep 1; done ) > $OUT/clocks_${SLURM_JOB_ID}.txt &
CLK=$!
$BIN | tee $OUT/microbench_${SLURM_JOB_ID}.txt
kill $CLK 2>/dev/null
echo "SM clock samples (MHz): $(sort -n $OUT/clocks_${SLURM_JOB_ID}.txt | uniq -c | tr '\n' ' ')"
rm -f $BIN

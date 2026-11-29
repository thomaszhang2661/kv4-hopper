#!/bin/bash
# 11-22 P2 cumulative kernel ablation (bench/ablation_cumul.py, docs/plan_EN.md "P2"), one job on H200 SXM:
# correctness of every variant against the reference (gate), then time at 32 x 16K and 1 x 64K (split fixed at the
# full kernel's best), then NVBit opcode_hist of one call per variant at both shapes (same split).
# Runs from ~/kv4-p2 with its own extension directory (prebuilt by slurm/ablation_cumul_build.sbatch):
#   sbatch -J kv4p2 -p gpu-short,gpu --gres=gpu:h200:1 --exclude=d4077 --export=ALL,KV4_COMMIT=<hash>,TAG=v1 slurm/ablation_cumul.sbatch
# CHECK_ONLY=1 stops after the check.
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 01:00:00
#SBATCH -o logs/%x-%j.out

set -uo pipefail
module load cuda/12.8.0 2>/dev/null || true
source /scratch/$USER/envs/kv4base/bin/activate
export PYTHONPATH=$SLURM_SUBMIT_DIR
export TORCH_EXTENSIONS_DIR=/scratch/$USER/torch_ext_p2
export TORCH_CUDA_ARCH_LIST=9.0a MAX_JOBS=8
cd "$SLURM_SUBMIT_DIR"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
hostname
echo "KV4_COMMIT=${KV4_COMMIT:-unset}"
TAG=${TAG:-v1}
LOG=logs/p2check-$SLURM_JOB_ID.log
# 12070168: default descriptor convention verified (all variants bit-identical to L3); the SWP fallback 13 reads out
# of range (illegal address), so the fallbacks are no longer checked
python bench/ablation_cumul.py check --abls 0,1,3,7,5 2>&1 | tee $LOG
line=$(grep "^CHECK " $LOG)
ok() { echo "$line" | grep -q " $1:ok"; }
ok 7 && ok 3 || { echo "full or L2 failed: stop"; exit 1; }
# staged variants: default descriptor convention, else the swapped one (same layout, LBO / SBO fields exchanged)
if ok 0 && ok 1; then ABLS=0,1,3,7; X=5; else echo "staged variants failed: stop"; exit 1; fi
ok $X && ABLS=$ABLS,$X
echo "ABLS=$ABLS"
[ "${CHECK_ONLY:-0}" = 1 ] && exit 0

python bench/ablation_cumul.py time --tag $TAG --abls $ABLS
CSV=results/ablation_cumul_H200_$TAG.csv
TOOL=$(find /scratch/$USER/src/nvbit_release_x86_64/tools/opcode_hist/build -name "opcode_hist.so" | head -1)
d=logs/nvbit-p2-$SLURM_JOB_ID; mkdir -p $d
for shape in 32x16384 1x65536; do
  b=${shape%x*}; s=${shape#*x}
  sp=$(awk -F, -v b=$b -v s=$s '$4=="L3_full" && $6==b && $7==s {print $8}' $CSV)
  for a in ${ABLS//,/ }; do
    CUDA_INJECTION64_PATH=$TOOL MANGLED_NAMES=0 python bench/ablation_cumul.py one --abl $a --batch $b --ctx $s \
      --splits ${sp:-1} > $d/abl${a}_${shape}.log 2>&1
    echo "nvbit abl=$a $shape splits=${sp:-1} rc=$? $(grep -c '^kernel ' $d/abl${a}_${shape}.log) kernels logged"
  done
  python bench/nvbit_summary.py $d/*_${shape}.log
done
for a in ${ABLS//,/ }; do
  echo "== opcodes abl $a (decode kernel, 32x16384)"
  awk '/==KV4 BEGIN/{on=1} /==KV4 END/{on=0} on && /^kernel .*decode/{k=1; next} on && /^kernel /{k=0} on && k && / = /' \
    $d/abl${a}_32x16384.log | sort -t= -k2 -n -r | head -25
done

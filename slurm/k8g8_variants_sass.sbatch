#!/bin/bash
# 11-21 G = 8 diagnosis: ptxas -v and hot-loop SASS of decode_fp4_k8.cu for each experiment switch K8V (bits: 1 PV
# into O, 2 chained QK, 4 also for G = 4), compiled in parallel. CPU only.
#   sbatch -J kv4g8v -p short --export=ALL,KV4_COMMIT=<hash>,VARIANTS="0 1 2 3 7" slurm/k8g8_variants_sass.sbatch
#SBATCH -p short
#SBATCH -c 8
#SBATCH --mem=16G
#SBATCH -t 00:30:00
#SBATCH -o logs/%x-%j.out
set -uo pipefail
module load cuda/12.8.0 2>/dev/null || true
source /scratch/$USER/envs/kv4base/bin/activate
cd "$SLURM_SUBMIT_DIR"
echo "KV4_COMMIT=${KV4_COMMIT:-unset}"
INC=$(python -c "import torch.utils.cpp_extension as c, sysconfig; print(' '.join('-I'+p for p in c.include_paths()) + ' -I' + sysconfig.get_paths()['include'])")
VARIANTS=${VARIANTS:-0 1 2 3 7}
for v in $VARIANTS; do
  ( obj=/tmp/g8v_${USER}_${SLURM_JOB_ID}_$v.o
    nvcc -std=c++20 -O3 --expt-relaxed-constexpr -gencode=arch=compute_90a,code=sm_90a --use_fast_math -lineinfo \
      -DK8V=$v -Xptxas=-v,-warn-spills -Ikv4_hopper/cuda $INC \
      -U__CUDA_NO_HALF_OPERATORS__ -U__CUDA_NO_HALF_CONVERSIONS__ -U__CUDA_NO_HALF2_OPERATORS__ \
      -DTORCH_EXTENSION_NAME=probe -D_GLIBCXX_USE_CXX11_ABI=1 -c kv4_hopper/cuda/decode_fp4_k8.cu -o $obj > logs/g8v-$SLURM_JOB_ID-$v.ptxas 2>&1
    out=logs/sass-$SLURM_JOB_ID-v$v; mkdir -p $out
    cuobjdump -sass $obj | awk -v d=$out '
      /Function : / { n++; f = d "/" n ".sass"; print n, $3 >> (d "/index.txt") }
      n { print > f }'
    rm -f $obj ) &
done
wait
for v in $VARIANTS; do
  echo "==== K8V=$v"
  grep -i -E "Compiling entry|registers|spill|serializ|Performance|error" logs/g8v-$SLURM_JOB_ID-$v.ptxas | grep -v "^$" \
    | grep -v prep_q8 | sed -E 's/_ZN[^ ]*decode_k8_kernelILb([01])ELi([48])E[^ ]*/decode_k8<PAGED=\1,G=\2>/'
  python bench/sass_loop.py logs/sass-$SLURM_JOB_ID-v$v --match "decode_k8_kernel<(bool)1"
done

#!/bin/bash
# 11-21 G = 8 diagnosis (docs/c1_plugin_log.md): ptxas -v (registers, spills, wgmma serialization advisories) and the
# static hot-loop SASS of decode_fp4_k8.cu and decode_fp4.cu, then prebuild the JIT extensions the GPU job needs into
# this checkout's own extension directory. CPU only. Runs from ~/kv4-k8g8:
#   sbatch -J kv4g8s -p short --export=ALL,KV4_COMMIT=<hash> slurm/k8g8_sass.sbatch
#SBATCH -p short
#SBATCH -c 16
#SBATCH --mem=32G
#SBATCH -t 00:45:00
#SBATCH -o logs/%x-%j.out
set -uo pipefail
module load cuda/12.8.0 2>/dev/null || true
source /scratch/$USER/envs/kv4base/bin/activate
cd "$SLURM_SUBMIT_DIR"
echo "KV4_COMMIT=${KV4_COMMIT:-unset} $(nvcc --version | tail -1)"
INC=$(python -c "import torch.utils.cpp_extension as c, sysconfig; print(' '.join('-I'+p for p in c.include_paths()) + ' -I' + sysconfig.get_paths()['include'])")
for src in kv4_hopper/cuda/decode_fp4_k8.cu kv4_hopper/cuda/decode_fp4.cu; do
  tag=$(basename $src .cu)
  obj=/tmp/g8_${USER}_${SLURM_JOB_ID}_$tag.o
  echo "==== ptxas $src"
  nvcc -std=c++20 -O3 --expt-relaxed-constexpr -gencode=arch=compute_90a,code=sm_90a --use_fast_math -lineinfo \
    -Xptxas=-v,-warn-spills,-warn-lmem-usage -Ikv4_hopper/cuda $INC \
    -U__CUDA_NO_HALF_OPERATORS__ -U__CUDA_NO_HALF_CONVERSIONS__ -U__CUDA_NO_HALF2_OPERATORS__ \
    -DTORCH_EXTENSION_NAME=probe -D_GLIBCXX_USE_CXX11_ABI=1 -c "$src" -o $obj 2>&1 \
    | grep -i -E "Compiling entry|registers|spill|lmem|serializ|Performance|error" | grep -v "^$" \
    | sed -E 's/_ZN[^ ]*decode_k8_kernelILb([01])ELi([48])E[^ ]*/decode_k8<PAGED=\1,G=\2>/; s/_ZN[^ ]*decode_nvfp4_kernelILi2ELb([01])ELb([01])ELi([0-9])ELb([01])ELi([48])E[^ ]*/decode_nvfp4<MX=\1,ILP=\2,DIAG=\3,PAGED=\4,G=\5>/'
  out=logs/sass-$SLURM_JOB_ID-$tag; mkdir -p $out
  cuobjdump -sass $obj | awk -v d=$out '
    /Function : / { n++; f = d "/" n ".sass"; print n, $3 >> (d "/index.txt") }
    n { print > f }'
  rm -f $obj
  echo "==== hot loops $tag"
  python bench/sass_loop.py $out --match "decode_"
done

echo "==== prebuild JIT extensions"
export PYTHONPATH=$SLURM_SUBMIT_DIR TORCH_CUDA_ARCH_LIST=9.0a MAX_JOBS=16
export TORCH_EXTENSIONS_DIR=/scratch/$USER/torch_ext_k8g8
for e in kv4_hopper.cuda.decode_fp4_k8 kv4_hopper.cuda.decode_fp4 kv4_hopper.cuda.merge; do
  python -c "import importlib; importlib.import_module('$e').ext()" > /dev/null 2>logs/g8build-$SLURM_JOB_ID-$e.err \
    && echo "BUILD $e ok" || { echo "BUILD $e: import failed (expected on a CPU node if the build itself passed)"; grep -E "error|Error" logs/g8build-$SLURM_JOB_ID-$e.err | head -5; }
done

#!/bin/bash
# 11-22 C2 (docs/c2_log.md): CPU-only compile check before any GPU job. ptxas -v (registers, spills, local memory,
# wgmma serialization) of decode_fp4_k8.cu for the C2V variants 0 and 3 and of store_fp4.cu, then prebuild the JIT
# extensions into this checkout's own extension directory (ENV=kv4base for bench/c2_check.py; ENV=vllm for the
# plugin jobs). Runs from ~/kv4-c2:
#   sbatch -J kv4c2b -p short --export=ALL,KV4_COMMIT=<hash> slurm/c2_build.sbatch
#SBATCH -p short
#SBATCH -c 16
#SBATCH --mem=32G
#SBATCH -t 00:50:00
#SBATCH -o logs/%x-%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
ENV=${ENV:-kv4base}
if [ "$ENV" = vllm ]; then
  module load cuda/13.2.0 2>/dev/null || true
  source /scratch/$USER/envs/vllm/bin/activate
  export TORCH_EXTENSIONS_DIR=/scratch/$USER/torch_ext_vllm_$(basename $SLURM_SUBMIT_DIR)
else
  module load cuda/12.8.0 2>/dev/null || true
  source /scratch/$USER/envs/kv4base/bin/activate
  export TORCH_EXTENSIONS_DIR=/scratch/$USER/torch_ext_c2
fi
echo "KV4_COMMIT=${KV4_COMMIT:-unset} env $ENV $(nvcc --version | tail -1)"
INC=$(python -c "import torch.utils.cpp_extension as c, sysconfig; print(' '.join('-I'+p for p in c.include_paths()) + ' -I' + sysconfig.get_paths()['include'])")
demangle() {
  sed -E 's/_ZN[^ ]*decode_k8_kernelILb([01])ELi([48])ELb([01])E[^ ]*/decode_k8<PAGED=\1,G=\2,C2=\3>/;
          s/_ZN[^ ]*store_fp4_kernelILb([01])ELb([01])ELb([01])ELb([01])E[^ ]*/store_fp4<NV=\1,QUAD=\2,K8=\3,C2=\4>/;
          s/_ZN[^ ]*dequant_fp4_kernelILb([01])ELb([01])ELb([01])E[^ ]*/dequant_fp4<NV=\1,K8=\2,C2=\3>/'
}
if [ "$ENV" = kv4base ]; then
  for v in 0 3; do
    obj=/tmp/c2_${USER}_${SLURM_JOB_ID}_k8_$v.o
    echo "==== ptxas decode_fp4_k8.cu C2V=$v"
    nvcc -std=c++20 -O3 --expt-relaxed-constexpr -gencode=arch=compute_90a,code=sm_90a --use_fast_math -lineinfo \
      -Xptxas=-v,-warn-spills,-warn-lmem-usage -Ikv4_hopper/cuda $INC -DC2V=$v \
      -U__CUDA_NO_HALF_OPERATORS__ -U__CUDA_NO_HALF_CONVERSIONS__ -U__CUDA_NO_HALF2_OPERATORS__ \
      -DTORCH_EXTENSION_NAME=probe -D_GLIBCXX_USE_CXX11_ABI=1 -c kv4_hopper/cuda/decode_fp4_k8.cu -o $obj 2>&1 \
      | grep -i -E "Compiling entry|registers|spill|lmem|serializ|Performance|error|warning" | grep -v "^$" | demangle
    if [ -f $obj ]; then
      out=logs/sass-$SLURM_JOB_ID-c2v$v; mkdir -p $out
      cuobjdump -sass $obj | awk -v d=$out '
        /Function : / { n++; f = d "/" n ".sass"; print n, $3 >> (d "/index.txt") }
        n { print > f }'
      rm -f $obj
      echo "==== hot loops C2V=$v"
      python bench/sass_loop.py $out --match "decode_" 2>&1 | demangle | head -80
    fi
  done
  echo "==== ptxas store_fp4.cu"
  nvcc -std=c++20 -O3 -gencode=arch=compute_90a,code=sm_90a -Xptxas=-v,-warn-spills -Ikv4_hopper/cuda $INC \
    -U__CUDA_NO_BFLOAT16_CONVERSIONS__ -DTORCH_EXTENSION_NAME=probe -D_GLIBCXX_USE_CXX11_ABI=1 -c kv4_hopper/cuda/store_fp4.cu \
    -o /tmp/c2_${USER}_${SLURM_JOB_ID}_st.o 2>&1 | grep -i -E "Compiling entry|registers|spill|error|warning" | demangle
  rm -f /tmp/c2_${USER}_${SLURM_JOB_ID}_st.o
fi
echo "==== prebuild JIT extensions into $TORCH_EXTENSIONS_DIR"
export PYTHONPATH=$SLURM_SUBMIT_DIR TORCH_CUDA_ARCH_LIST=9.0a MAX_JOBS=16
for e in kv4_hopper.cuda.decode_fp4_k8 kv4_hopper.cuda.store_fp4 kv4_hopper.cuda.decode_fp4 kv4_hopper.cuda.merge; do
  python -c "import importlib; importlib.import_module('$e').ext()" > /dev/null 2>logs/c2build-$SLURM_JOB_ID-$e.err \
    && echo "BUILD $e ok" || { echo "BUILD $e: import failed (expected on a CPU node if the build itself passed)"; grep -E "error|Error" logs/c2build-$SLURM_JOB_ID-$e.err | head -8; }
done

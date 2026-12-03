#!/bin/bash
# 11-22 P2 cumulative ablation, CPU part: ptxas -v of the ablation variants (registers, spills), proof that the
# shipped kernels' SASS is unchanged by the ABL switch (old source in tmp_p2/decode_fp4_orig.cu, from git 0ffb5d1),
# then prebuild the JIT extensions the GPU job (slurm/ablation_cumul.sbatch) needs into ~/kv4-p2's own directory.
#   sbatch -J kv4p2b -p short --export=ALL,KV4_COMMIT=<hash> slurm/ablation_cumul_build.sbatch
#SBATCH -p short
#SBATCH -c 16
#SBATCH --mem=32G
#SBATCH -t 00:50:00
#SBATCH -o logs/%x-%j.out
set -uo pipefail
module load cuda/12.8.0 2>/dev/null || true
source /scratch/$USER/envs/kv4base/bin/activate
cd "$SLURM_SUBMIT_DIR"
echo "KV4_COMMIT=${KV4_COMMIT:-unset} $(nvcc --version | tail -1)"
INC=$(python -c "import torch.utils.cpp_extension as c, sysconfig; print(' '.join('-I'+p for p in c.include_paths()) + ' -I' + sysconfig.get_paths()['include'])")
out=logs/p2sass-$SLURM_JOB_ID; mkdir -p $out
for src in tmp_p2/decode_fp4_orig.cu kv4_hopper/cuda/decode_fp4.cu; do
  tag=$(basename $src .cu)
  obj=/tmp/p2_${USER}_${SLURM_JOB_ID}_$tag.o
  echo "==== ptxas $src"
  nvcc -std=c++20 -O3 --expt-relaxed-constexpr -gencode=arch=compute_90a,code=sm_90a --use_fast_math -lineinfo \
    -Xptxas=-v,-warn-spills,-warn-lmem-usage -Ikv4_hopper/cuda $INC \
    -U__CUDA_NO_HALF_OPERATORS__ -U__CUDA_NO_HALF_CONVERSIONS__ -U__CUDA_NO_HALF2_OPERATORS__ \
    -DTORCH_EXTENSION_NAME=probe -D_GLIBCXX_USE_CXX11_ABI=1 -c "$src" -o $obj 2> $out/$tag.ptxas
  echo "rc=$?"
  grep -i -E "error" $out/$tag.ptxas | head -20
  grep -E "Compiling entry|registers|spill|serializ" $out/$tag.ptxas \
    | sed -E 's/.*decode_nvfp4_kernelILi2ELb0ELb0ELi0ELb0ELi4ELi([0-9]+)E.*/ABL=\1/' | grep -B1 -A2 "^ABL=" | head -60
  cuobjdump -sass $obj > $out/$tag.sass
  rm -f $obj
done
echo "==== shipped kernels: old vs new SASS"
python tools/sass_same.py $out/decode_fp4_orig.sass $out/decode_fp4.sass decode_nvfp4_kernel

echo "==== prebuild JIT extensions"
export PYTHONPATH=$SLURM_SUBMIT_DIR TORCH_CUDA_ARCH_LIST=9.0a MAX_JOBS=16
export TORCH_EXTENSIONS_DIR=/scratch/$USER/torch_ext_p2
for e in kv4_hopper.cuda.decode_fp4 kv4_hopper.cuda.merge; do
  python -c "import importlib; importlib.import_module('$e').ext()" > /dev/null 2>logs/p2build-$SLURM_JOB_ID-$e.err \
    && echo "BUILD $e ok" || { echo "BUILD $e: import failed (expected on a CPU node if the build itself passed)"; grep -E "error|Error" logs/p2build-$SLURM_JOB_ID-$e.err | head -8; }
done

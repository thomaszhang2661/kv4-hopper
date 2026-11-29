#!/bin/bash
# Build NVBit's opcode_hist tool (CPU only). NVBit 1.8.1 must already be unpacked in /scratch/$USER/src:
#   curl -sL https://github.com/NVlabs/NVBit/releases/download/v1.8.1/nvbit-Linux-x86_64-1.8.1.tar.bz2 | tar xj
#   sbatch -J kv4nvbitbuild slurm/build_nvbit.sbatch
#SBATCH -p short
#SBATCH -c 8
#SBATCH --mem=16G
#SBATCH -t 00:20:00
#SBATCH -o logs/%x-%j.out

set -euo pipefail
module load cuda/12.8.0 cmake/3.30.2
T=/scratch/$USER/src/nvbit_release_x86_64/tools
# 11-28: NVBIT_ARCHS / NVBIT_BUILD for other GPUs (the sm_90a-only build cannot instrument sm_89 / sm_80 kernels);
# defaults keep the H200 build in build/ unchanged.
A=${NVBIT_ARCHS:-90a}; BD=$T/opcode_hist/${NVBIT_BUILD:-build}
cmake -S $T/opcode_hist -B $BD -DNVBIT_TOOL_CUDA_ARCHITECTURES="$A"
cmake --build $BD -j 8
find $BD -name "*.so"

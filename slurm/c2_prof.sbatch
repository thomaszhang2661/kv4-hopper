#!/bin/bash
# 11-23 C2 in vLLM (docs/c2_log.md, step 1): where C2 loses ~10-14 us per layer at B <= 8. One job, one node:
#  1. bench/decode_smallbatch_profile.py k8,c2: real decode steps through llm_engine.step(), per-kernel times inside
#     the CUDA graph from torch.profiler (CUPTI), per config and shape (CSVs in results/profile_c2/).
#  2. the same child under nsys (--cuda-graph-trace=node, capture range = the profiled steps) for k8 and c2 at 1 x 16K;
#     `nsys stats` per-kernel sums (8 steps).
#   sbatch -J kv4c2p -p gpu-short,gpu --gres=gpu:h200:1 --exclude=d4052,d4077 --export=ALL,KV4_COMMIT=<hash> slurm/c2_prof.sbatch
# SHAPES (default 1x16384,8x16384,32x16384), NSYS=0 skips part 2.
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH -t 00:59:00
#SBATCH -o logs/%x-%j.out
set -uo pipefail
module load cuda/13.2.0 2>/dev/null || true
export HF_HOME=/scratch/$USER/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_CACHE_ROOT=/scratch/$USER/vllm_cache
COMPAT=$(dirname $(find /scratch/$USER/envs/cuda13compat -name "libcuda.so.1" | head -1))
DRV=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
if [ "${DRV:-0}" -lt 580 ]; then export LD_LIBRARY_PATH=$COMPAT:${LD_LIBRARY_PATH:-}; fi
source /scratch/$USER/envs/vllm/bin/activate
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH=$SLURM_SUBMIT_DIR:$SLURM_SUBMIT_DIR/integrations/vllm_plugin TORCH_EXTENSIONS_DIR=/scratch/$USER/torch_ext_vllm_$(basename $SLURM_SUBMIT_DIR) TORCH_CUDA_ARCH_LIST=9.0a MAX_JOBS=16
echo "host $(hostname) job ${SLURM_JOB_ID:-none}"; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
echo "KV4_COMMIT=${KV4_COMMIT:-unset} vllm $(python -c 'import vllm; print(vllm.__version__)' 2>/dev/null) nsys $(nsys --version 2>&1 | tail -1)"
OUT=results/profile_c2; mkdir -p $OUT
python bench/decode_smallbatch_profile.py k8,c2 --shapes ${SHAPES:-1x16384,8x16384,32x16384} --out $OUT

if [ "${NSYS:-1}" = 1 ]; then
  for cfg in k8 c2; do
    # the child's environment as decode_smallbatch_profile.py's parent builds it (recipe + KV4_K8)
    K8=$([ $cfg = c2 ] && echo 2 || echo 1)
    rep=$OUT/nsys_${cfg}_1x16384_${SLURM_JOB_ID}
    env KV4_VLLM=1 KV4_FORMAT=nvfp4 KV4_KMEAN=1 KV4_SINKS=1 KV4_BOUNDARY=0 KV4_CALIB=results/calib/Llama-3.1-8B.pt \
        KV4_K8=$K8 VLLM_ENABLE_V1_MULTIPROCESSING=0 KV4_PROF_MODE=nsys \
      nsys profile -o $rep -f true --trace=cuda,nvtx --cuda-graph-trace=node --capture-range=cudaProfilerApi \
        --capture-range-end=stop python bench/decode_smallbatch_profile.py --child $cfg --shapes 1x16384 --out $OUT \
      2>&1 | grep -E "^TIME|Traceback|Error|nsys|Generat" | head -20
    echo "== nsys kernel sums $cfg (8 steps)"
    nsys stats --report cuda_gpu_kern_sum --format csv -o $rep $rep.nsys-rep > /dev/null 2>&1
    head -40 ${rep}_cuda_gpu_kern_sum.csv | cut -c1-260
  done
fi
echo done

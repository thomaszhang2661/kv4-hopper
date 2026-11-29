# 11-22: sourced by the FA4 job scripts. Activates /scratch/$USER/envs/vllm_fa4 (vLLM wheel at #63139's merge base +
# flash-attention #206 + vLLM #63139, slurm/setup_fa4_env.sbatch) the way slurm/vllm_kv4.sbatch activates the vLLM 0.33
# env: nvcc 13.2 (FlashInfer JIT), CUDA 13 forward-compat libs only on drivers < 580, offline HF cache.
module load cuda/13.2.0 2>/dev/null || true
export HF_HOME=/scratch/$USER/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_CACHE_ROOT=/scratch/$USER/vllm_cache_fa4
export FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED=1 FLASH_ATTENTION_CUTE_DSL_CACHE_DIR=/scratch/$USER/fa4_cute_cache
export FLASHINFER_WORKSPACE_BASE=/scratch/$USER/flashinfer_cache_fa4
COMPAT=$(dirname $(find /scratch/$USER/envs/cuda13compat -name "libcuda.so.1" | head -1))
DRV=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
if [ "${DRV:-0}" -lt 580 ]; then export LD_LIBRARY_PATH=$COMPAT:${LD_LIBRARY_PATH:-}; fi
source /scratch/$USER/envs/vllm_fa4/bin/activate

# Sourced by the SGLang kv4 job scripts (12-16): SGLang main d1598dfe2419 env (CUDA 13.2), the plugin via an overlay
# dist-info on PYTHONPATH (never pip-installed into the shared env), our extensions built before any engine starts.
echo "host $(hostname) job ${SLURM_JOB_ID:-none} KV4_COMMIT=${KV4_COMMIT:-unset}"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
export HF_HOME=/scratch/$USER/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
module load cuda/13.2.0 2>/dev/null || true
LIB=$(readlink -e /scratch/$USER/envs/cuda13compat/cuda-compat/libcuda.so.1) || { echo "compat libcuda missing"; exit 3; }
DRV=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
if [ "${DRV:-0}" -lt 580 ]; then export LD_LIBRARY_PATH=$(dirname $LIB):${LD_LIBRARY_PATH:-}; fi
V=/scratch/$USER/envs/sglang_main_d1598dfe2419
export PATH=$V/bin:$PATH
which ninja nvcc || { echo "ninja / nvcc missing"; exit 3; }

OV=/scratch/$USER/envs/overlay_kv4sgl_$(basename $SLURM_SUBMIT_DIR)
DI=$OV/kv4_sglang-0.0.1.dist-info
mkdir -p $DI
printf 'Metadata-Version: 2.1\nName: kv4-sglang\nVersion: 0.0.1\n' > $DI/METADATA
printf '[sglang.srt.plugins]\nkv4 = kv4_sglang:register\n' > $DI/entry_points.txt
export PYTHONPATH=$OV:$SLURM_SUBMIT_DIR:$SLURM_SUBMIT_DIR/integrations/sglang_plugin:$SLURM_SUBMIT_DIR/integrations/vllm_plugin
export TORCH_EXTENSIONS_DIR=/scratch/$USER/torch_ext_sgl_$(basename $SLURM_SUBMIT_DIR) TORCH_CUDA_ARCH_LIST=9.0a MAX_JOBS=16
export KV4_CALIB=${KV4_CALIB:-results/calib/Llama-3.1-8B.pt} KV4_KMEAN=${KV4_KMEAN:-1}
MODEL=${MODEL:-meta-llama/Llama-3.1-8B}
python -c 'import torch, sglang; print("torch", torch.__version__, "sglang", sglang.__version__)'
python -c 'from importlib.metadata import entry_points; print("entry points", [e.value for e in entry_points(group="sglang.srt.plugins")])'
# build our extensions before the engine starts (the scheduler would otherwise compile inside its first forward)
python -c 'from kv4_hopper.cuda import store_fp4, decode_fp4, merge; [m.ext() for m in (store_fp4, decode_fp4, merge)]; print("RESULT kv4 extensions built")' || exit 4

#!/bin/bash
# 12-02: CPU preparation for slurm/h100_budget.sbatch (H100 d4041, driver 545; plan_EN 12-02 "H100 budget test"):
#  (1) FlashAttention-3 3.0.1 from PyTorch's cu126 wheel index (abi3, built with CUDA 12.6) into its own target
#      directory /scratch/$USER/pylibs/fa3_cu126 (kv4base is not changed; the GPU job puts it on PYTHONPATH). vLLM's
#      own FA3 (vllm_flash_attn) exists only in CUDA 13 wheels, which cannot run under driver 545 (error 803).
#  (2) our four JIT extensions (decode_fp4, decode_fp4_k8, merge, store_fp4) with nvcc 12.8 for sm_90a into
#      TORCH_EXTENSIONS_DIR=/scratch/$USER/torch_ext_h100, so the GPU job does not compile.
#   sbatch -J kv4h100prep -p short --export=ALL,KV4_COMMIT=<hash> slurm/h100_prep.sbatch
#SBATCH -p short
#SBATCH -c 16
#SBATCH --mem=32G
#SBATCH -t 00:40:00
#SBATCH -o logs/%x-%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
echo "host $(hostname) job ${SLURM_JOB_ID:-none} KV4_COMMIT=${KV4_COMMIT:-unset} $(date +%T)"
module load cuda/12.8.0 2>/dev/null || true
source /scratch/$USER/envs/kv4base/bin/activate
T=/scratch/$USER/pylibs/fa3_cu126
mkdir -p "$T"
pip install --no-deps --target "$T" "flash_attn_3==3.0.1" --index-url https://download.pytorch.org/whl/cu126 2>&1 | tail -3
python -c "import einops" 2>/dev/null && echo "einops: in kv4base" || pip install --no-deps --target "$T" einops 2>&1 | tail -1
ls "$T"
grep -n "^def \|^    num_splits\|scheduler_metadata\|page_table\|q_descale" "$T"/flash_attn_interface.py | head -60
python -m py_compile bench/fa4_fp8_bench.py bench/h100_driver_probe.py bench/bench_flashinfer.py bench/ncu_target.py && echo "py_compile ok"
export PYTHONPATH=$SLURM_SUBMIT_DIR TORCH_EXTENSIONS_DIR=/scratch/$USER/torch_ext_h100 TORCH_CUDA_ARCH_LIST=9.0a MAX_JOBS=16
echo "nvcc $(nvcc --version | tail -1)"
for e in decode_fp4 decode_fp4_k8 merge store_fp4; do
  python - "$e" <<'PY'
import importlib, sys
name = sys.argv[1]
try:
    importlib.import_module(f"kv4_hopper.cuda.{name}").ext()
    print(f"BUILD {name}: built and imported")
except Exception as ex:  # noqa: BLE001
    msg = str(ex)
    print(f"BUILD {name}: {'compile error' if 'Error building' in msg else 'built, import failed (no GPU?)'}: "
          f"{msg.splitlines()[-1][:200] if msg else type(ex).__name__}")
PY
done
ls /scratch/$USER/torch_ext_h100/*/*.so 2>&1
grep -l "compress" /scratch/$USER/torch_ext_h100/*/build.ninja 2>/dev/null || echo "no compression flags in the extension builds"

#!/bin/bash
# 12-04: is the INSTALLED kv4-hopper 0.2.0 deterministic at a fixed submission order? Pre-registration:
# docs/notes/prereg_determinism_0.2.0_12-04.md. Qwen2.5-7B-Instruct, MATH-500 (500), greedy, 4096 new tokens, no
# KV4_* (default recipe, bundled calibration); engines BF16 A1, recipe K1 K2 K3, BF16 A2; then bench/same_order_diff.py.
#   sbatch -J kv4det --export=ALL,KV4_COMMIT=<h> slurm/det_020.sbatch
#SBATCH -p sharing
#SBATCH --gres=gpu:h200:1
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH -t 00:40:00
#SBATCH -o logs/%x-%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
V=/scratch/$USER/envs/kv4pkg_wheel
echo "host $(hostname) job ${SLURM_JOB_ID:-none} KV4_COMMIT=${KV4_COMMIT:-unset} env $V"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
module load cuda/13.2.0 2>/dev/null || true
export HF_HOME=/scratch/$USER/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_CACHE_ROOT=/scratch/$USER/vllm_cache_pkg
COMPAT=$(dirname $(find /scratch/$USER/envs/cuda13compat -name "libcuda.so.1" | head -1))
DRV=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
if [ "${DRV:-0}" -lt 580 ]; then export LD_LIBRARY_PATH=$COMPAT:${LD_LIBRARY_PATH:-}; fi
export PATH=$V/bin:$PATH VIRTUAL_ENV=$V TORCH_EXTENSIONS_DIR=/scratch/$USER/torch_ext_pkg_wheel
for k in $(env | grep -oE '^KV4_[A-Z0-9_]+' | grep -v '^KV4_COMMIT$'); do unset "$k"; done  # package defaults only
OUT=$SLURM_SUBMIT_DIR/results/det020
mkdir -p "$OUT"
W=$(mktemp -d /tmp/kv4det.XXXXXX)
mkdir "$W/bench"; touch "$W/bench/__init__.py"
cp bench/vllm_reasoning_check.py bench/reasoning_eval.py bench/accuracy_kl.py bench/same_order_diff.py "$W/bench/"
cd "$W"
export PYTHONPATH=$W   # only the copied bench/ (not the repo: kv4_hopper / kv4_vllm must come from site-packages)
PY=$V/bin/python
$PY - <<'EOF' || { echo "DET020 FAILED: imports"; exit 1; }
import kv4_hopper, kv4_vllm, vllm, torch, bench.reasoning_eval
from kv4_hopper.cuda import _build
print("kv4_hopper", kv4_hopper.__file__, "| kv4_vllm", kv4_vllm.__file__, "| vllm", vllm.__version__, "| torch", torch.__version__)
assert "site-packages" in kv4_hopper.__file__ and "site-packages" in kv4_vllm.__file__
mods = {m: _build.prebuilt(m) for m in _build.PREBUILT}
print({m: (x.__file__ if x else None) for m, x in mods.items()})
assert all(x is not None for x in mods.values()), "prebuilt modules missing"
EOF
T=$OUT/q25_7bi_500_${SLURM_JOB_ID:-local}
run() {  # $1 = run label, $2 = dtype
  echo; echo "==== $1 ($2) $(date +%T)"
  $PY bench/vllm_reasoning_check.py --model Qwen/Qwen2.5-7B-Instruct --dtypes "$2" --n 500 --new 4096 --out "${T}_$1.csv"
}
run A1 auto; run K1 ultraquant_4bit; run K2 ultraquant_4bit; run K3 ultraquant_4bit; run A2 auto
echo; echo "==== files"; ls -l ${T}_*.csv
f() { echo "${T}_$1_$2.csv"; }
echo; echo "==== same_order_diff"
$PY bench/same_order_diff.py A1-A2=$(f A1 auto),$(f A2 auto) K1-K2=$(f K1 ultraquant_4bit),$(f K2 ultraquant_4bit) \
  K1-K3=$(f K1 ultraquant_4bit),$(f K3 ultraquant_4bit) K2-K3=$(f K2 ultraquant_4bit),$(f K3 ultraquant_4bit) \
  && echo "DET020 DONE" || echo "DET020 FAILED: diff"

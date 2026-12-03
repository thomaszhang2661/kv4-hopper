#!/bin/bash
# 0.2.0 (12-01): `kv4-bench` (integrations/vllm_plugin/kv4_vllm/bench.py), the paper's kernel table (tab:fa4) from the
# package code, on one H200 SXM in the vLLM env (/scratch/$USER/envs/vllm: vllm 0.33, its FlashInfer) with this tree on
# PYTHONPATH, as slurm/gpu_tests.sbatch runs the plugin. Three steps:
#  1. tests/test_pkg_bench.py as a script (that env has no pytest): --help / bad shape / entry point; 2 small shapes in
#     both timing modes with CSV + correctness checks; a deliberately wrong kv4 output scale must exit 1
#  2. kv4-bench --timing paper         (11 shapes) -> results/kv4_bench/kv4_bench_H200_paper_<job>.csv
#  3. kv4-bench --timing back-to-back  (11 shapes) -> results/kv4_bench/kv4_bench_H200_b2b_<job>.csv
# Predictions: docs/drafts/pip_package_plan_11-24.md, "kv4-bench (0.2.0)".
#   sbatch -J kv4bench --export=ALL,KV4_COMMIT=$(git rev-parse --short HEAD) slurm/pkg_bench.sbatch
# Last line: PKG BENCH PASSED / FAILED (exit status likewise).
#SBATCH -p gpu-short
#SBATCH --gres=gpu:h200:1
#SBATCH --exclude=d4077
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 01:30:00
#SBATCH -o logs/%x-%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
echo "host $(hostname) job ${SLURM_JOB_ID:-none} KV4_COMMIT=${KV4_COMMIT:-unset}"
nvidia-smi --query-gpu=name,driver_version,clocks.max.sm,clocks.max.mem --format=csv,noheader
module load cuda/13.2.0 2>/dev/null || true   # nvcc for the kernels' JIT build and FlashInfer's XQA / FA2 JIT
export HF_HOME=/scratch/$USER/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_CACHE_ROOT=/scratch/$USER/vllm_cache
COMPAT=$(dirname $(find /scratch/$USER/envs/cuda13compat -name "libcuda.so.1" | head -1))
DRV=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
if [ "${DRV:-0}" -lt 580 ]; then export LD_LIBRARY_PATH=$COMPAT:${LD_LIBRARY_PATH:-}; fi  # as slurm/gpu_tests.sbatch
source /scratch/$USER/envs/vllm/bin/activate
export PYTHONPATH=$SLURM_SUBMIT_DIR:$SLURM_SUBMIT_DIR/integrations/vllm_plugin TORCH_EXTENSIONS_DIR=/scratch/$USER/torch_ext_vllm \
       TORCH_CUDA_ARCH_LIST=9.0a MAX_JOBS=8
for k in $(env | grep -oE '^KV4_[A-Z0-9_]+' | grep -v '^KV4_COMMIT$'); do unset "$k"; done  # plugin defaults only
fail=0
step() { echo; echo "==== $*"; }
bad() { echo "CHECK FAILED: $*"; fail=1; }
python - <<'EOF' || bad "imports"
import kv4_hopper, kv4_vllm, torch, flashinfer, vllm
print("kv4_hopper", kv4_hopper.__file__, "| kv4_vllm", kv4_vllm.__file__)
print("torch", torch.__version__, "cuda", torch.version.cuda, "| flashinfer", flashinfer.__version__, "| vllm", vllm.__version__)
EOF

step "1. tests/test_pkg_bench.py"
python tests/test_pkg_bench.py || bad "test_pkg_bench"

OUT=results/kv4_bench
mkdir -p $OUT
G=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | grep -oE 'H200|H100' | head -1)
P=$OUT/kv4_bench_${G:-gpu}_paper_${SLURM_JOB_ID:-local}.csv
B=$OUT/kv4_bench_${G:-gpu}_b2b_${SLURM_JOB_ID:-local}.csv

step "2. kv4-bench --timing paper (11 shapes)"
python -m kv4_vllm.bench --timing paper --out "$P" || bad "kv4-bench paper mode (exit $?)"

step "3. kv4-bench --timing back-to-back (11 shapes)"
python -m kv4_vllm.bench --timing back-to-back --out "$B" || bad "kv4-bench back-to-back mode (exit $?)"

step "CSV files"
for f in "$P" "$B"; do [ -s "$f" ] && echo "$(realpath "$f") ($(grep -vc '^#' "$f") lines)" || bad "missing $f"; done
echo "PKG BENCH $([ $fail = 0 ] && echo PASSED || echo FAILED)"
exit $fail

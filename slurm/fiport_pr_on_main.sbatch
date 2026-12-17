#!/bin/bash
# GPU job (H200), 12-03: FlashInfer PR #10152 head 1d717d48 merged locally onto upstream main 20f6c8be
# (git merge-tree, clean; tree = main + the PR's 12 files). Same tree layout and prep as rebased_tests.sbatch
# (run rebased_prep.sbatch with H=<merge commit> first). Steps: lint on our files, our tests, and a short benchmark:
#   (a) --shapes 1x64 --xqa-pages 128 --fa2-pages 64: no XQA page size runs (CodeRabbit 4790340663), the summary
#       must show the FA2 FP8 ratio, not nan (fix 1d717d4);
#   (b) --shapes 8x65536 --rounds 1: one normal shape, all baselines run, as a smoke test of the benchmark.
# Account given on the sbatch command line (-A).
#SBATCH -p gpu-short,gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --exclude=d4077
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 00:45:00
#SBATCH -J fiport_main
#SBATCH -o /home/%u/flashinfer-port/.kv4port/%x-%j.out
set -uo pipefail
H=${H:?set H=<merge commit>}
module load cuda/12.8.0 2>/dev/null || true
source /scratch/$USER/envs/kv4base/bin/activate
T=/scratch/$USER/fiport_rb_$H
[ -f $T/.prep_ok ] || { echo "no $T/.prep_ok: run rebased_prep.sbatch first"; exit 2; }
cd $T
export PYTHONPATH=$T:/scratch/$USER/fiport_pylib FLASHINFER_WORKSPACE_BASE=/scratch/$USER/fiport_ws_main \
       FLASHINFER_CUDA_ARCH_LIST=9.0a FLASHINFER_DISABLE_VERSION_CHECK=1 MAX_JOBS=8
hostname; nvidia-smi --query-gpu=name,driver_version,clocks.max.sm --format=csv,noheader
python -c "import flashinfer, os; print('flashinfer from', os.path.dirname(flashinfer.__file__))"
echo "== lint"
L=/scratch/$USER/fmt_tools
OURPY="flashinfer/experimental/sm90_nvfp4_decode/*.py tests/experimental/test_sm90_nvfp4_decode.py benchmarks/bench_sm90_nvfp4_decode.py examples/sm90_nvfp4_decode.py"
PYTHONPATH=$L $L/bin/ruff format --check $OURPY flashinfer/decode.py 2>&1 | tail -3
PYTHONPATH=$L $L/bin/ruff check --output-format concise $OURPY flashinfer/decode.py 2>&1 | tail -5
for f in flashinfer/experimental/sm90_nvfp4_decode/csrc/*; do PYTHONPATH=$L $L/bin/clang-format --dry-run --Werror $f 2>&1 | head -2; done; echo "clang-format checked"
echo "== pytest"
python -m pytest -q -rf -p no:cacheprovider -W ignore::DeprecationWarning tests/experimental/test_sm90_nvfp4_decode.py 2>&1 | grep -E "passed|failed|error|FAILED|ERROR" | tail -8
echo "== example"
python examples/sm90_nvfp4_decode.py 2>&1 | grep -v -i warning | tail -5; echo "example exit ${PIPESTATUS[0]}"
echo "== bench (a): no XQA page size runs"
timeout 600 python benchmarks/bench_sm90_nvfp4_decode.py --shapes 1x64 --xqa-pages 128 --fa2-pages 64 --rounds 1 2>&1 \
  | grep -v "^\[" | grep -v -i "warning\| - INFO - " | sed -n '1,/^detail/p' | tail -12; echo "bench (a) exit ${PIPESTATUS[0]}"
echo "== bench (b): 8x65536, one round"
timeout 900 python benchmarks/bench_sm90_nvfp4_decode.py --shapes 8x65536 --rounds 1 2>&1 \
  | grep -v "^\[" | grep -v -i "warning\| - INFO - \|RuntimeError: Check failed: head_dim_qk" | sed -n '1,/^detail/p' | tail -12; echo "bench (b) exit ${PIPESTATUS[0]}"
echo "== done"

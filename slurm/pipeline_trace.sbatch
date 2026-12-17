#!/bin/bash
# 12-03 pipeline trace (docs/prereg_pipeline_trace_12-03.md, bench/trace_pipeline.py): which side of the paged
# NVFP4 kernel's pipeline sets its time. vLLM env (as slurm/pkg_bench.sbatch), run from its own copy ~/kv4-trace with
# its own torch-extension directory, so queued jobs in ~/kv4-hopper are not touched.
#   MODE=build (CPU, short): compile the three variants (base, trace, pf) into the extension cache
#     sbatch -J kv4trb -p short -c 16 --mem=32G -t 00:40:00 --export=ALL,MODE=build,KV4_COMMIT=<hash> slurm/pipeline_trace.sbatch
#   MODE=run (default, H200 SXM): 3 processes, then the pre-registered summary
#     sbatch -J kv4tr --dependency=afterok:<build job> --export=ALL,KV4_COMMIT=<hash> slurm/pipeline_trace.sbatch
# Last line of a run: the RESULT line of `trace_pipeline.py summarize`, then PIPELINE TRACE PASSED / FAILED.
#SBATCH -p gpu-short
#SBATCH --gres=gpu:h200:1
#SBATCH --exclude=d4077,d4053
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 00:50:00
#SBATCH -o logs/%x-%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
MODE=${MODE:-run}
echo "host $(hostname) job ${SLURM_JOB_ID:-none} mode $MODE KV4_COMMIT=${KV4_COMMIT:-unset}"
module load cuda/13.2.0 2>/dev/null || true
source /scratch/$USER/envs/vllm/bin/activate
export PYTHONPATH=$SLURM_SUBMIT_DIR:$SLURM_SUBMIT_DIR/integrations/vllm_plugin \
       TORCH_EXTENSIONS_DIR=/scratch/$USER/torch_ext_vllm_trace TORCH_CUDA_ARCH_LIST=9.0a MAX_JOBS=16
for k in $(env | grep -oE '^KV4_[A-Z0-9_]+' | grep -v '^KV4_COMMIT$'); do unset "$k"; done
echo "nvcc: $(nvcc --version | tail -1)"

if [ "$MODE" = build ]; then
  fail=0
  for v in base trace pf; do
    python - "$v" <<'PY' || fail=1
import sys, traceback
from bench.trace_pipeline import build
v = sys.argv[1]
try:
    build(v)
    print(f"BUILD {v}: built and imported")
except Exception as ex:  # noqa: BLE001
    built = "Error building" not in str(ex)
    print(f"BUILD {v}: {'built, import failed (no GPU?)' if built else 'COMPILE ERROR'}")
    for l in [l for l in str(ex).splitlines() if "error" in l.lower()][:10]:
        print("   ", l[:300])
    sys.exit(0 if built else 1)
PY
  done
  # registers / spills of the paged instantiations are in the ptxas -v lines above (grep "decode_nvfp4_kernelILi2ELb0ELb0ELi0ELb1ELi4E")
  echo "PIPELINE TRACE BUILD $([ $fail = 0 ] && echo PASSED || echo FAILED)"
  exit $fail
fi

COMPAT=$(dirname $(find /scratch/$USER/envs/cuda13compat -name "libcuda.so.1" | head -1))
DRV=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
if [ "${DRV:-0}" -lt 580 ]; then export LD_LIBRARY_PATH=$COMPAT:${LD_LIBRARY_PATH:-}; fi
nvidia-smi --query-gpu=name,driver_version,clocks.sm,clocks.max.sm,clocks.mem --format=csv,noheader
OUT=results/pipeline_trace
mkdir -p $OUT
fail=0
for p in 0 1 2; do
  echo; echo "==== process $p"
  python bench/trace_pipeline.py run --proc $p --out $OUT/run_${SLURM_JOB_ID}_$p.json 2>&1 | grep -v "^\[" \
    || { echo "process $p FAILED"; fail=1; }
  [ -s $OUT/run_${SLURM_JOB_ID}_$p.json ] || fail=1
done
echo; echo "==== summary"
python bench/trace_pipeline.py summarize $OUT/run_${SLURM_JOB_ID}_*.json --out $OUT/summary_${SLURM_JOB_ID}.json || fail=1
echo "PIPELINE TRACE $([ $fail = 0 ] && echo PASSED || echo FAILED)"
exit $fail

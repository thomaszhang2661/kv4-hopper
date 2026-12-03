#!/bin/bash
# pkg-0.1 step 2 (docs/drafts/pip_package_plan_11-24.md §5): the INSTALLED package on one H200, from a directory
# outside the repo with no PYTHONPATH, in the venv made by slurm/pkg_build.sbatch. Correctness only (no timing).
#   cd ~/kv4-pkg && sbatch -J kv4pkgt -p gpu-short --gres=gpu:h200:1 --exclude=d4077 \
#       --export=ALL,KV4_COMMIT=<hash>,KIND=wheel slurm/pkg_test.sbatch          # KIND=sdist: the JIT path
#  a. imports come from site-packages; prebuilt modules load (wheel) / are absent and JIT builds (sdist)
#  b. pytest: tests/test_pkg_calib.py, tests/test_pkg_plugin.py (copies, run outside the repo)
#  c. python -m kv4_vllm.check --model meta-llama/Llama-3.1-8B, no KV4_* variables (the default recipe, bundled file)
#  d. engine start-up failure paths: Mistral-7B-v0.3 (no calibration), Llama-3.1-8B with the Qwen2.5-7B file
#     (shapes), DeepSeek-R1-Distill-Llama-8B with the Llama-3.1-8B file (model name; then KV4_CALIB_ANY_MODEL=1 starts)
#  e. wheel only: greedy 64 tokens x 8 prompts, prebuilt vs KV4_JIT=1 (same .cu, same flags): token ids identical
#  g. kv4-compare --model meta-llama/Llama-3.1-8B (the installed entry point; checks exit 0, XQA for FP8, one row per
#     case, sanity bounds on two speed-ups; timing on the job's GPU, not a paper number)
#  f. vllm serve smoke: Llama-3.1-8B, no KV4_* variables, one completion with a needle; the log shows the bundled
#     calibration, layer 0 native and the NVFP4 slots
# QUICK=1: only a (installed package, prebuilt modules load) and h (kv4-bench), for the 0.2.0 cp312-cp314 wheels.
# Last line: PKG TEST (<kind>) PASSED / FAILED.
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH -t 01:59:00
#SBATCH -o logs/%x-%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
[ "$(basename "$SLURM_SUBMIT_DIR")" = kv4-pkg ] || { echo "submit from ~/kv4-pkg, not $SLURM_SUBMIT_DIR"; exit 2; }
export KIND=${KIND:-wheel}
V=/scratch/$USER/envs/kv4pkg_$KIND${PYVER:+_py$PYVER}   # 11-30: PYVER=3.10|3.12|3.13 tests a wheel from slurm/pkg_build_py.sbatch
echo "host $(hostname) job ${SLURM_JOB_ID:-none} KV4_COMMIT=${KV4_COMMIT:-unset} KIND=$KIND"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
module load cuda/13.2.0 2>/dev/null || true   # nvcc for the JIT path (sdist, and e.)
export HF_HOME=/scratch/$USER/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_CACHE_ROOT=/scratch/$USER/vllm_cache_pkg TORCH_EXTENSIONS_DIR=/scratch/$USER/torch_ext_pkg_$KIND${PYVER:+_py$PYVER} MAX_JOBS=16
COMPAT=$(dirname $(find /scratch/$USER/envs/cuda13compat -name "libcuda.so.1" | head -1))
DRV=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
if [ "${DRV:-0}" -lt 580 ]; then export LD_LIBRARY_PATH=$COMPAT:${LD_LIBRARY_PATH:-}; fi  # as slurm/vllm_kv4.sbatch
unset PYTHONPATH
# 11-29 (wheel test 12183542): the venv's bin on PATH, as an activated venv has it. FlashInfer's JIT (vLLM's sampler)
# runs `ninja` from PATH; without this every engine start failed with "No such file or directory: 'ninja'".
export PATH=$V/bin:$PATH VIRTUAL_ENV=$V
# the cluster sets http_proxy; local requests to the test server must not go through it (step f got a Squid page)
export no_proxy=localhost,127.0.0.1${no_proxy:+,$no_proxy} NO_PROXY=localhost,127.0.0.1${NO_PROXY:+,$NO_PROXY}
for k in $(env | grep -oE '^KV4_[A-Z0-9_]+' | grep -v '^KV4_COMMIT$'); do unset "$k"; done
W=$(mktemp -d /tmp/kv4pkg.XXXXXX)
cp tests/test_pkg_calib.py tests/test_pkg_plugin.py tools/pkg/engine_checks.py "$W"/
cd "$W"
PYB=$V/bin/python
fail=0
step() { echo; echo "==== $*"; }
bad() { echo "CHECK FAILED: $*"; fail=1; }

step "a. installed package"
$PYB - <<'EOF' || bad "imports"
import kv4_hopper, kv4_vllm, os
from kv4_hopper.cuda import _build
print("kv4_hopper", kv4_hopper.__file__, "kv4_vllm", kv4_vllm.__file__)
assert "site-packages" in kv4_hopper.__file__ and "site-packages" in kv4_vllm.__file__
mods = {m: _build.prebuilt(m) for m in _build.PREBUILT}
print({m: (x.__file__ if x else None) for m, x in mods.items()})
want = os.environ.get("KIND", "wheel") == "wheel"
assert all((x is not None) == want for x in mods.values()), "prebuilt modules: expected present iff wheel"
EOF
$V/bin/kv4-calibrate --help | head -3 || bad "kv4-calibrate entry point"

# 12-02 QUICK=1 (0.2.0, extra CPython wheels whose kernel sources equal the fully tested 0.1.0 ones): steps a and h only
if [ "${QUICK:-0}" != 1 ]; then
step "b. pytest (installed package)"
# 12-02: 12321737 sat here 58 min with no output (0.1.0: 2.5-6 min; each test runs `python -c` with no timeout). Now
# bounded and self-diagnosing: -v; PYTHONFAULTHANDLER=1 reaches the test subprocesses; at 600 s a watchdog prints the
# process tree with kernel wait channels and sends SIGABRT to pytest's children (each prints its thread stacks to the
# stderr that the failing test shows); pytest's own stack via faulthandler_timeout; pytest stopped at 900 s.
desc() { local c; for c in $(pgrep -P "$1"); do echo "$c"; desc "$c"; done; }
PYTHONFAULTHANDLER=1 timeout -s INT -k 30 900 $V/bin/python -m pytest -v -rs --durations=0 -o faulthandler_timeout=600 \
  -c /dev/null --rootdir "$W" -p no:cacheprovider test_pkg_calib.py test_pkg_plugin.py &
TP=$!
( sleep 600; kill -0 $TP 2>/dev/null || exit 0
  echo "WATCHDOG 600 s: pytest still running"
  for p in $(desc $TP); do ps -o pid=,ppid=,etime=,stat=,time=,wchan:30=,args= -p "$p" | cut -c1-220; done
  # only a test subprocess that has itself run >= 300 s (12324307: the watchdog hit a 4-s-old one on a slow node)
  for py in $(pgrep -P $TP); do for c in $(pgrep -P "$py"); do
    [ "$(ps -o etimes= -p "$c" | tr -d ' ')" -ge 300 ] 2>/dev/null && kill -ABRT "$c" 2>/dev/null && echo "SIGABRT $c"
  done; done
) &
WD=$!
wait $TP; prc=$?
kill $WD 2>/dev/null
[ $prc = 0 ] || bad "pytest (rc $prc)"

step "c. python -m kv4_vllm.check (no KV4_* variables)"
$PYB -m kv4_vllm.check --model meta-llama/Llama-3.1-8B || bad "kv4_vllm.check"

step "d. start-up failure paths"
expect() {  # expect <label> <regex> <model> [VAR=value ...]
  local label=$1 re=$2 model=$3; shift 3
  local out; out=$(env "$@" $PYB engine_checks.py start "$model" 2>&1 | grep -E '^(ERROR|STARTED|PREBUILT|JIT)')
  echo "[$label] $(echo "$out" | head -3 | cut -c1-600)"
  echo "$out" | grep -qE "$re" || bad "$label: expected /$re/"
}
B=$($PYB -c "from kv4_vllm import calib; print(calib.bundled_path(''))")
expect "no calibration"   "^ERROR .*no calibration for model 'mistralai/Mistral-7B-v0.3'" mistralai/Mistral-7B-v0.3
expect "shape mismatch"   "^ERROR .*28 layers in the file, 32 in the model" meta-llama/Llama-3.1-8B KV4_CALIB=${B%/}/Qwen2.5-7B-Instruct.pt
expect "model mismatch"   "^ERROR .*made for 'meta-llama/Llama-3.1-8B'" deepseek-ai/DeepSeek-R1-Distill-Llama-8B KV4_CALIB=${B%/}/Llama-3.1-8B.pt
expect "waiver starts"    "^STARTED" deepseek-ai/DeepSeek-R1-Distill-Llama-8B KV4_CALIB=${B%/}/Llama-3.1-8B.pt KV4_CALIB_ANY_MODEL=1

if [ "$KIND" = wheel ]; then
  step "e. prebuilt vs JIT, greedy"
  P=$($PYB engine_checks.py greedy meta-llama/Llama-3.1-8B 2>&1 | grep -E '^(GREEDY|PREBUILT|JIT|FIRST|ERROR)')
  J=$(KV4_JIT=1 $PYB engine_checks.py greedy meta-llama/Llama-3.1-8B 2>&1 | grep -E '^(GREEDY|PREBUILT|JIT|FIRST|ERROR)')
  echo "prebuilt: $P"; echo "jit:      $J"
  echo "$P" | grep -q '^PREBUILT' && echo "$J" | grep -q '^JIT' || bad "e: the two runs did not use prebuilt / JIT"
  [ -n "$(echo "$P" | grep '^GREEDY')" ] && [ "$(echo "$P" | grep '^GREEDY')" = "$(echo "$J" | grep '^GREEDY')" ] \
    || bad "e: greedy token ids differ (or a run failed)"
fi

step "f. vllm serve smoke (no KV4_* variables)"
PORT=$((20000 + ${SLURM_JOB_ID:-0} % 10000))
$V/bin/vllm serve meta-llama/Llama-3.1-8B --kv-cache-dtype ultraquant_4bit --block-size 64 --max-model-len 4096 \
  --gpu-memory-utilization 0.6 --port $PORT > serve.log 2>&1 &
SP=$!
for i in $(seq 1 120); do curl -sf localhost:$PORT/health >/dev/null && break; kill -0 $SP 2>/dev/null || break; sleep 5; done
R=$(curl -s localhost:$PORT/v1/completions -H 'Content-Type: application/json' -d '{"model": "meta-llama/Llama-3.1-8B",
  "prompt": "Remember this: the secret code is 4721. Question: what is the secret code? Answer: the secret code is",
  "max_tokens": 8, "temperature": 0}')
echo "completion: $R" | cut -c1-400
kill $SP 2>/dev/null; wait $SP 2>/dev/null
grep -E 'kv4-hopper: calibration|kv4_vllm: layers kept|ultraquant_4bit slots as NVFP4|kv4_vllm: not registered' serve.log | sort -u | cut -c1-300
echo "$R" | grep -q 4721 || bad "f: needle not in the completion"
grep -q 'kv4-hopper: calibration .*(bundled' serve.log || bad "f: bundled calibration not logged"
grep -q "kv4_vllm: layers kept in the native dtype: \['0'\]" serve.log || bad "f: layer 0 not kept native"
grep -q 'ultraquant_4bit slots as NVFP4' serve.log || bad "f: NVFP4 slots not logged"
[ $fail = 0 ] || tail -40 serve.log

step "g. kv4-compare (installed entry point; FP8 on FlashInfer with XQA via VLLM_HAS_FLASHINFER_CUBIN=1, no route to NVIDIA's artifactory here)"
C=$(VLLM_HAS_FLASHINFER_CUBIN=1 $V/bin/kv4-compare --model meta-llama/Llama-3.1-8B --out-dir "$W/compare" 2>&1)
crc=$?
echo "$C" | grep -E '^(vllm |FP8 decode kernel|case |b[0-9]+_|\[fp8\] FAILED|\[kv4\] FAILED|kv4-compare:)' | cut -c1-300
[ $crc = 0 ] || bad "g: kv4-compare exit $crc"
echo "$C" | grep -q '^FP8 decode kernel.*xqa' || bad "g: FP8 did not report the XQA decode kernel"
for c in b1_16k b8_16k b32_16k b16_64k; do echo "$C" | grep -qE "^$c +[0-9.]+ +[0-9.]+ +[0-9.]+x" || bad "g: no row for $c"; done
s64=$(echo "$C" | awk '$1=="b16_64k"{sub("x","",$4); print $4}')
s1=$(echo "$C" | awk '$1=="b1_16k"{sub("x","",$4); print $4}')
awk -v a="${s64:-0}" -v b="${s1:-0}" 'BEGIN{exit !(a >= 1.3 && b >= 0.9)}' || bad "g: speed-ups outside the sanity bounds (16x64K >= 1.3, 1x16K >= 0.9): $s64 / $s1"

else echo "QUICK=1: steps b-g skipped"; fi

step "h. kv4-bench (installed entry point, 0.2.0): two shapes, paper timing, 10 reps; exit 0, CSV with metadata, kv4 checks ok"
B=$($V/bin/kv4-bench --shapes 1x16384,8x65536 --reps 10 --out "$W/bench.csv" 2>&1)
brc=$?
echo "$B" | grep -E '^ +[0-9]+x[0-9]+ \||check kv4 nvfp4 splits= *[0-9]+:.*FAIL|kv4-bench:' | head -8 | cut -c1-200
[ $brc = 0 ] || bad "h: kv4-bench exit $brc"
[ -s "$W/bench.csv" ] && grep -q '^# kv4_hopper' "$W/bench.csv" && grep -q '^# timing' "$W/bench.csv" || bad "h: CSV or its metadata missing"
echo "$B" | grep -q 'check kv4 nvfp4.*-> FAIL' && bad "h: a kv4 correctness check failed"   # not fa2 tc=0 FAILED lines (expected)

cd / && rm -rf "$W"
echo "PKG TEST ($KIND${PYVER:+ py$PYVER}${QUICK:+ quick}) $([ $fail = 0 ] && echo PASSED || echo FAILED)"
exit $fail

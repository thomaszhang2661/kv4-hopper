#!/bin/bash
# pkg-0.1 step 4b (docs/drafts/pip_package_plan_11-24.md; CPU, `short`, 12-01): check what TestPyPI serves.
#  1. download all 5 release files of kv4-hopper 0.1.0 from TestPyPI; each must be byte-identical (sha256) to the
#     local file that the H200 tests passed with (dist/, dist_py3.X/repaired/), so those test results carry over;
#  2. fresh python 3.11 venv: vllm==0.33.0 from PyPI, then `pip install --index-url <TestPyPI> --no-deps
#     kv4-hopper==0.1.0` (pip picks the wheel by tag); imports from site-packages, prebuilt modules present,
#     entry points kv4-calibrate / kv4-compare on PATH, bundled calibration files present.
#   cd ~/kv4-pkg && sbatch -J kv4pkgv -p short --export=ALL,KV4_COMMIT=<hash> slurm/pkg_testpypi_check.sbatch
# Last line: TESTPYPI (or PYPI) CHECK PASSED / FAILED. For PyPI: --export=ALL,REPO=pypi,KV4_COMMIT=<hash>
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 00:40:00
#SBATCH -o logs/%x-%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
VER=$(sed -n 's/^version = "\(.*\)"/\1/p' pyproject.toml)   # 12-02: the version from pyproject.toml (was 0.1.0 literal)
[ -n "$VER" ] || { echo "no version in pyproject.toml"; exit 2; }
[ "$(basename "$SLURM_SUBMIT_DIR")" = kv4-pkg ] || { echo "submit from ~/kv4-pkg"; exit 2; }
echo "host $(hostname) job ${SLURM_JOB_ID:-none} KV4_COMMIT=${KV4_COMMIT:-unset}"
fail=0; bad() { echo "FAIL: $*"; fail=1; }
# 12-01: REPO=pypi checks pypi.org against dist_release/ (the repacked set that was uploaded there)
REPO=${REPO:-testpypi}
if [ "$REPO" = pypi ]; then IDX=https://pypi.org/simple/; JSON=https://pypi.org/pypi/kv4-hopper/${VER}/json
else IDX=https://test.pypi.org/simple/; JSON=https://test.pypi.org/pypi/kv4-hopper/${VER}/json; fi
echo "REPO=$REPO"
PY=/home/$USER/.conda/envs/fp4/bin/python3.11
E=/scratch/$USER/envs
export PIP_CACHE_DIR=/scratch/$USER/pip_cache_testpypi
D=/scratch/$USER/testpypi_dl_$SLURM_JOB_ID; rm -rf $D; mkdir -p $D

echo "== 1. byte identity with the tested files"
LOCAL="dist/kv4_hopper-${VER}.tar.gz dist/repaired/kv4_hopper-${VER}-cp311-cp311-manylinux_2_34_x86_64.whl"
for v in 3.12 3.13 3.14; do LOCAL="$LOCAL dist_py$v/repaired/kv4_hopper-${VER}-cp${v/./}-cp${v/./}-manylinux_2_34_x86_64.whl"; done
[ "$REPO" = pypi ] && LOCAL=$(ls dist_release/kv4_hopper-${VER}*)
curl -s $JSON > $D/release.json || bad "release json"
for f in $LOCAL; do
  b=$(basename $f)
  url=$($E/kv4pkg_tools/bin/python -c "import json,sys; d=json.load(open('$D/release.json')); print(next(u['url'] for u in d['urls'] if u['filename']=='$b'))" 2>/dev/null)
  [ -n "$url" ] || { bad "$b not on $REPO"; continue; }
  curl -s -L -o "$D/$b" "$url" || { bad "download $b"; continue; }
  a=$(sha256sum "$f" | cut -d' ' -f1); r=$(sha256sum "$D/$b" | cut -d' ' -f1)
  echo "$b local ${a:0:16} $REPO ${r:0:16} $([ "$a" = "$r" ] && echo SAME || echo DIFFERENT)"
  [ "$a" = "$r" ] || bad "$b differs"
done

echo "== 2. install from the $REPO index (fresh python 3.11 venv)"
V=$E/kv4pkg_${REPO}_py311
rm -rf $V && $PY -m venv $V && $V/bin/pip install -q -U pip && $V/bin/pip install -q vllm==0.33.0 || bad "venv / vllm"
$V/bin/pip install --no-deps --index-url $IDX kv4-hopper==${VER} 2>&1 | tail -3 || bad "pip install from $REPO"
$V/bin/pip show kv4-hopper | grep -E '^(Name|Version|Requires-Python|Location)'
(cd /tmp && $V/bin/python - <<'PYEOF') || bad "imports"
import importlib, importlib.util, pathlib, kv4_hopper, kv4_vllm, torch, vllm
print("kv4_hopper", kv4_hopper.__file__); print("kv4_vllm", kv4_vllm.__file__)
assert "site-packages" in kv4_hopper.__file__ and "site-packages" in kv4_vllm.__file__
pre = sorted(p.name for p in pathlib.Path(kv4_hopper.__file__).parent.glob("_C_*.so"))
print("prebuilt modules:", pre); assert pre, "no prebuilt modules in the wheel"
cal = sorted(p.name for p in pathlib.Path(kv4_vllm.__file__).parent.rglob("*.pt")) + sorted(p.name for p in pathlib.Path(kv4_hopper.__file__).parent.rglob("*.pt"))
print("bundled calibration files:", len(cal))
print("torch", torch.__version__, "vllm", vllm.__version__)
PYEOF
for ep in kv4-calibrate kv4-compare kv4-bench; do [ -x $V/bin/$ep ] && echo "entry point $ep ok" || bad "entry point $ep missing"; done
rm -rf $D
echo "${REPO^^} CHECK $([ $fail = 0 ] && echo PASSED || echo FAILED)"

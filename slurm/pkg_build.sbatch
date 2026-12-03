#!/bin/bash
# pkg-0.1 step 1 (docs/drafts/pip_package_plan_11-24.md §5; CPU, `short`): build the kv4-hopper sdist and wheel, check
# them, and create the two test venvs used by slurm/pkg_test.sbatch. Submit from ~/kv4-pkg ONLY (the package branch;
# ~/kv4-hopper is the v2 research checkout and must not be touched):
#   cd ~/kv4-pkg && sbatch -J kv4pkgb -p short --export=ALL,KV4_COMMIT=<hash> slurm/pkg_build.sbatch
#  1. wheel: KV4_BUILD_EXT=1 pip wheel --no-build-isolation with the paper's vLLM env (its torch 2.14.0+cu130 and
#     setuptools; nothing is installed into that env), nvcc 13.2, sm_90a; build paths rewritten (KV4_PREFIX_MAP)
#  2. sdist: python setup.py sdist (sources only, JIT at first use)
#  3. tools venv (twine, auditwheel): twine check; auditwheel show / repair with torch and CUDA libs excluded
#  4. content checks of both archives: no results/docs/paper/bench/tests, no decode_int4/kside, no private paths
#  5. test venvs /scratch/$USER/envs/kv4pkg_{wheel,sdist}: fresh python 3.11, pip install vllm==0.33.0, pytest, then
#     the repaired wheel or the sdist (no repo on any path)
# Last line: PKG BUILD PASSED / FAILED.
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 03:00:00
#SBATCH -o logs/%x-%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
VER=$(sed -n 's/^version = "\(.*\)"/\1/p' pyproject.toml)   # 12-02: the version from pyproject.toml (was 0.1.0 literal)
[ -n "$VER" ] || { echo "no version in pyproject.toml"; exit 2; }
[ "$(basename "$SLURM_SUBMIT_DIR")" = kv4-pkg ] || { echo "submit from ~/kv4-pkg, not $SLURM_SUBMIT_DIR"; exit 2; }
echo "host $(hostname) job ${SLURM_JOB_ID:-none} KV4_COMMIT=${KV4_COMMIT:-unset}"
module load cuda/13.2.0 2>/dev/null || true
E=/scratch/$USER/envs
PY=/home/$USER/.conda/envs/fp4/bin/python3.11   # the base interpreter of the paper's vLLM env (3.11.18)
export PIP_CACHE_DIR=/scratch/$USER/pip_cache MAX_JOBS=16 TORCH_CUDA_ARCH_LIST=9.0a
fail=0
step() { echo; echo "==== $*"; }
bad() { echo "CHECK FAILED: $*"; fail=1; }

# K2 rerun (12111179 found private build paths in the .so files: nvcc device line info keeps the source path):
# build from a copy of only the package files at a neutral path, so every recorded source path is /tmp/kv4-hopper-0.1.0
rm -rf build dist ./*.egg-info kv4_hopper/_C_*.so
BD=/tmp/kv4-hopper-${VER}
rm -rf $BD && mkdir -p $BD/integrations/vllm_plugin && cp -r kv4_hopper setup.py pyproject.toml MANIFEST.in README_pypi.md LICENSE NOTICE $BD/ \
  && cp -r integrations/vllm_plugin/kv4_vllm $BD/integrations/vllm_plugin/ && rm -rf $BD/kv4_hopper/kernels \
  && find $BD -name __pycache__ -prune -exec rm -rf {} + || bad "copy to $BD"
step "1. wheel (paper env torch, prebuilt sm_90a modules; built in $BD)"
(
  cd $BD
  source $E/vllm/bin/activate
  python -c "import torch, setuptools; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'setuptools', setuptools.__version__)"
  nvcc --version | tail -1; gcc --version | head -1
  export KV4_BUILD_EXT=1 KV4_PREFIX_MAP="/home/$USER/.conda/envs/fp4=/python;$E/vllm=/venv"
  pip wheel --no-deps --no-build-isolation -v -w "$SLURM_SUBMIT_DIR/dist" . 2>&1 | grep -vE '^\s*(copying|adding|creating) ' | tail -60
) || bad "wheel build"
step "2. sdist"
( cd $BD && source $E/vllm/bin/activate && python setup.py -q sdist -d "$SLURM_SUBMIT_DIR/dist" 2>&1 | tail -5 ) || bad "sdist build"
ls -l dist

step "3. twine / auditwheel"
[ -x $E/kv4pkg_tools/bin/twine ] || { $PY -m venv $E/kv4pkg_tools && $E/kv4pkg_tools/bin/pip install -q -U pip twine auditwheel patchelf; }
T=$E/kv4pkg_tools/bin
# 12117559: the tools venv already existed (made by 12111179 without patchelf), so the line above skipped the install
[ -x $T/patchelf ] || $T/pip install -q patchelf || bad "patchelf install"
export PATH=$T:$PATH   # K2 rerun: auditwheel repair needs the venv's patchelf on PATH (12111179 failed here)
$T/twine check dist/* || bad "twine check"
WHL=$(ls dist/kv4_hopper-${VER}-*.whl | head -1)
$T/auditwheel show "$WHL" | tee dist/auditwheel_show.txt
PLAT=$(grep -oE 'manylinux_2_[0-9]+_x86_64' dist/auditwheel_show.txt | head -1)
echo "auditwheel platform: ${PLAT:-none}"
EXCL=(--exclude 'libtorch*.so*' --exclude 'libc10*.so*' --exclude 'libcudart.so*' --exclude 'libcuda.so*' --exclude 'libshm.so*')
$T/auditwheel repair "${EXCL[@]}" ${PLAT:+--plat $PLAT} -w dist/repaired "$WHL" || bad "auditwheel repair"
RWHL=$(ls dist/repaired/*.whl 2>/dev/null | head -1)
echo "repaired wheel: ${RWHL:-none}"

step "4. contents"
SD=$(ls dist/kv4_hopper-${VER}.tar.gz)
unzip -l "${RWHL:-$WHL}" | tee dist/wheel_files.txt
tar tzf "$SD" | tee dist/sdist_files.txt
for f in dist/wheel_files.txt dist/sdist_files.txt; do
  grep -E '(^|/)(results|docs|paper|bench|tests|baselines|repro|slurm|tools)/|decode_int4|kside|\.ipynb' $f && bad "unwanted files in $f"
done
for m in decode_fp4 store_fp4 merge decode_fp4_k8; do grep -q "kv4_hopper/_C_$m" dist/wheel_files.txt || bad "no prebuilt $m"; done
[ "$(grep -c 'kv4_hopper/calib/.*\.pt' dist/wheel_files.txt)" = 7 ] || bad "not 7 calibration files in the wheel"
rm -rf dist/x && mkdir -p dist/x/w dist/x/s && unzip -q "${RWHL:-$WHL}" -d dist/x/w && tar xzf "$SD" -C dist/x/s
for d in w s; do
  hits=$(grep -rlaE "/scratch/|$USER|/home/|/Users/" dist/x/$d | grep -v '\.pt$' || true)
  [ -z "$hits" ] || { echo "private paths in ($d):"; for h in $hits; do echo "  $h: $(tr -d "\\000" < $h | grep -aoE "/scratch/[^ \"']{0,80}|/home/[^ \"']{0,80}|/Users/[^ \"']{0,60}|$USER[^ \"']{0,40}" | sort -u | head -5 | tr '\n' ' ')"; done; bad "private paths ($d)"; }
done
du -sh "${RWHL:-$WHL}" "$SD"

step "5. test venvs (fresh python 3.11; vllm==0.33.0 from PyPI; then the package)"
for kind in wheel sdist; do
  V=$E/kv4pkg_$kind
  rm -rf $V && $PY -m venv $V && $V/bin/pip install -q -U pip && $V/bin/pip install -q vllm==0.33.0 pytest || { bad "venv $kind"; continue; }
  if [ $kind = wheel ]; then $V/bin/pip install --no-deps "${RWHL:-$WHL}" || bad "install wheel"
  else $V/bin/pip install --no-deps --no-binary kv4-hopper "$SD" || bad "install sdist"; fi
  (cd /tmp && $V/bin/python -c "import kv4_hopper, kv4_vllm, torch, vllm; print('$kind:', kv4_hopper.__file__, kv4_vllm.__file__, 'torch', torch.__version__, 'vllm', vllm.__version__)") || bad "import $kind"
  $V/bin/pip show -f kv4-hopper | grep -E '_C_|entry_points|kv4-calibrate' | head
done
echo "PKG BUILD $([ $fail = 0 ] && echo PASSED || echo FAILED)"
exit $fail

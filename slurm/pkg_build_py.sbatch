#!/bin/bash
# pkg-0.1 extra wheels (11-30, docs/drafts/pip_package_plan_11-24.md): ONE CPython version per job (PYVER=3.10, 3.12
# or 3.13), wheel only. cp311 and the sdist come from slurm/pkg_build.sbatch, which this copies step for step (same
# package copy at a neutral path, same flags, same auditwheel exclusions, same content checks). The build venv is a
# fresh python $PYVER with vllm==0.33.0 from PyPI, so the modules are built against the torch that vLLM 0.33 users
# get with that Python. Outputs: dist_py$PYVER/ (raw and repaired wheel) and the test venv
# /scratch/$USER/envs/kv4pkg_wheel_py$PYVER for slurm/pkg_test.sbatch (KIND=wheel PYVER=$PYVER).
# Submit from ~/kv4-pkg ONLY:
#   cd ~/kv4-pkg && sbatch -J kv4pkgb -p short --export=ALL,KV4_COMMIT=<hash>,PYVER=3.12 slurm/pkg_build_py.sbatch
# Last line: PKG BUILD (cpXYZ) PASSED / FAILED.
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 03:00:00
#SBATCH -o logs/%x-%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
VER=$(sed -n 's/^version = "\(.*\)"/\1/p' pyproject.toml)   # 12-02: the version from pyproject.toml (was 0.1.0 literal)
[ -n "$VER" ] || { echo "no version in pyproject.toml"; exit 2; }
[ "$(basename "$SLURM_SUBMIT_DIR")" = kv4-pkg ] || { echo "submit from ~/kv4-pkg, not $SLURM_SUBMIT_DIR"; exit 2; }
PYVER=${PYVER:?set PYVER=3.10, 3.12 or 3.13}
PT=cp${PYVER/./}
echo "host $(hostname) job ${SLURM_JOB_ID:-none} KV4_COMMIT=${KV4_COMMIT:-unset} PYVER=$PYVER ($PT)"
module load cuda/13.2.0 2>/dev/null || true
module load miniconda3/25.9.1 2>/dev/null || true
E=/scratch/$USER/envs
export PIP_CACHE_DIR=/scratch/$USER/pip_cache MAX_JOBS=16 TORCH_CUDA_ARCH_LIST=9.0a
fail=0
step() { echo; echo "==== $*"; }
bad() { echo "CHECK FAILED: $*"; fail=1; }
D=dist_py$PYVER
BASE=$E/kv4py${PYVER}_base    # conda python $PYVER, the interpreter only
BV=$E/kv4build_py$PYVER       # build venv: vllm==0.33.0 and its torch from PyPI
# 12-02: pip waits are bounded (12320751: step 4's pip install of vllm sat for ~2 h with no CPU use, no output)
export PIP_TIMEOUT=60 PIP_RETRIES=5

# 12-02: SKIP_BUILD=1 reruns step 4 only, on the wheel an earlier job of this script built and checked (steps 0-3)
if [ "${SKIP_BUILD:-0}" = 1 ]; then
RWHL=$(ls $D/repaired/kv4_hopper-${VER}-$PT-*.whl 2>/dev/null | head -1); WHL=$RWHL
[ -n "$RWHL" ] || { echo "SKIP_BUILD=1 but no wheel in $D/repaired"; exit 2; }
echo "SKIP_BUILD=1: steps 0-3 skipped; wheel $RWHL sha256 $(sha256sum "$RWHL" | cut -c1-16)"
else
step "0. interpreter and build venv (python $PYVER)"
# 11-30: 12274396 failed on a corrupted package in the shared ~/.conda/pkgs (ncurses); use a fresh cache per version
export CONDA_PKGS_DIRS=/scratch/$USER/conda_pkgs_py$PYVER
[ -x $BASE/bin/python$PYVER ] || { rm -rf $BASE; conda create -y -q -p $BASE -c conda-forge --override-channels python=$PYVER; } || bad "conda python $PYVER"
[ -x $BV/bin/python ] || { $BASE/bin/python$PYVER -m venv $BV && $BV/bin/pip install -q -U pip \
  && $BV/bin/pip install -q vllm==0.33.0 setuptools wheel ninja; } || bad "build venv"
$BV/bin/python -c "import sys, torch, setuptools; print('python', sys.version.split()[0], 'torch', torch.__version__, 'cuda', torch.version.cuda, 'setuptools', setuptools.__version__)" || bad "build venv import"
[ $fail = 0 ] || { echo "PKG BUILD ($PT) FAILED"; exit 1; }

# same neutral copy as pkg_build.sbatch (nvcc device line info records the source path), one per version
rm -rf $D && mkdir -p $D
BD=/tmp/kv4-hopper-${VER}-$PT
rm -rf $BD && mkdir -p $BD/integrations/vllm_plugin && cp -r kv4_hopper setup.py pyproject.toml MANIFEST.in README_pypi.md LICENSE NOTICE $BD/ \
  && cp -r integrations/vllm_plugin/kv4_vllm $BD/integrations/vllm_plugin/ && rm -rf $BD/kv4_hopper/kernels $BD/kv4_hopper/_C_*.so \
  && find $BD -name __pycache__ -prune -exec rm -rf {} + || bad "copy to $BD"
step "1. wheel ($PT, prebuilt sm_90a modules; built in $BD)"
(
  cd $BD
  source $BV/bin/activate
  nvcc --version | tail -1; gcc --version | head -1
  export KV4_BUILD_EXT=1 KV4_PREFIX_MAP="$BASE=/python;$BV=/venv"
  # 11-30: conda-forge python's LDSHARED carries -Wl,-rpath,$BASE/lib, so 12274952 / 12274954 / 12276365 linked every
  # module with RPATH=/scratch/<user>/envs/kv4py3.X_base/lib (caught by the private-path check). Drop the rpath flags.
  # 12-01: C++ extensions link with LDCXXSHARED, not LDSHARED (12277563: RPATH entry gone after patchelf, but its string
  # stayed in .dynstr); strip both, and conda's "-B .../compiler_compat" so the system linker is used, as for cp311.
  for v in LDSHARED LDCXXSHARED; do
    raw=$(python -c "import sysconfig; print(sysconfig.get_config_var('$v') or '')")
    [ -n "$raw" ] && export $v="$(echo "$raw" | sed -E 's/-Wl,-rpath,[^ ]+//g; s/-Wl,-rpath-link,[^ ]+//g; s/-Wl,--enable-new-dtags//g; s/-B [^ ]*compiler_compat//g')"
    echo "$v: ${!v:-unset}"
  done
  pip wheel --no-deps --no-build-isolation -v -w "$SLURM_SUBMIT_DIR/$D" . 2>&1 | grep -vE '^\s*(copying|adding|creating) ' | tail -40
) || bad "wheel build"
rm -rf $BD
ls -l $D

step "2. twine / auditwheel"
T=$E/kv4pkg_tools/bin   # made by pkg_build.sbatch
export PATH=$T:$PATH
WHL=$(ls $D/kv4_hopper-${VER}-$PT-*.whl 2>/dev/null | head -1)
[ -n "$WHL" ] || { bad "no $PT wheel in $D"; echo "PKG BUILD ($PT) FAILED"; exit 1; }
# 12-01: the RPATH comes from conda-forge's compiler_compat linker (gcc -B .../compiler_compat), not from LDSHARED's
# flags (12276774 still had it), so remove it from the linked modules: unpack, patchelf --remove-rpath, repack
# (wheel pack rewrites RECORD). The readelf check in step 3 stays as the guard.
rm -rf $D/u && $BV/bin/python -m wheel unpack "$WHL" -d $D/u \
  && for so in $D/u/kv4_hopper-${VER}/kv4_hopper/_C_*.so; do $T/patchelf --remove-rpath "$so" || bad "patchelf $(basename $so)"; done \
  && rm -f "$WHL" && $BV/bin/python -m wheel pack $D/u/kv4_hopper-${VER} -d $D && rm -rf $D/u || bad "strip rpath"
WHL=$(ls $D/kv4_hopper-${VER}-$PT-*.whl 2>/dev/null | head -1)
[ -n "$WHL" ] || { bad "no $PT wheel after repack"; echo "PKG BUILD ($PT) FAILED"; exit 1; }
$T/twine check "$WHL" || bad "twine check"
$T/auditwheel show "$WHL" | tee $D/auditwheel_show.txt
PLAT=$(grep -oE 'manylinux_2_[0-9]+_x86_64' $D/auditwheel_show.txt | head -1)
echo "auditwheel platform: ${PLAT:-none}"
EXCL=(--exclude 'libtorch*.so*' --exclude 'libc10*.so*' --exclude 'libcudart.so*' --exclude 'libcuda.so*' --exclude 'libshm.so*')
$T/auditwheel repair "${EXCL[@]}" ${PLAT:+--plat $PLAT} -w $D/repaired "$WHL" || bad "auditwheel repair"
RWHL=$(ls $D/repaired/*.whl 2>/dev/null | head -1)
echo "repaired wheel: ${RWHL:-none}"
$T/twine check "${RWHL:-$WHL}" || bad "twine check (repaired)"

step "3. contents"
unzip -l "${RWHL:-$WHL}" | tee $D/wheel_files.txt
grep -E '(^|/)(results|docs|paper|bench|tests|baselines|repro|slurm|tools)/|decode_int4|kside|\.ipynb' $D/wheel_files.txt && bad "unwanted files"
for m in decode_fp4 store_fp4 merge decode_fp4_k8; do
  grep -q "kv4_hopper/_C_$m.cpython-${PYVER/./}-" $D/wheel_files.txt || bad "no prebuilt $m for $PT"
done
[ "$(grep -c 'kv4_hopper/calib/.*\.pt' $D/wheel_files.txt)" = 7 ] || bad "not 7 calibration files in the wheel"
grep -q 'kv4_vllm/compare.py' $D/wheel_files.txt || bad "no kv4_vllm/compare.py"
rm -rf $D/x && mkdir -p $D/x && unzip -q "${RWHL:-$WHL}" -d $D/x
hits=$(grep -rlaE "/scratch/|$USER|/home/|/Users/" $D/x | grep -v '\.pt$' || true)
[ -z "$hits" ] || { echo "private paths:"; for h in $hits; do echo "  $h: $(tr -d "\\000" < $h | grep -aoE "/scratch/[^ \"']{0,80}|/home/[^ \"']{0,80}|/Users/[^ \"']{0,60}|$USER[^ \"']{0,40}" | sort -u | head -5 | tr '\n' ' ')"; done; bad "private paths"; }
for so in $D/x/kv4_hopper/_C_*.so; do
  rp=$(readelf -d "$so" | grep -E 'RPATH|RUNPATH' || true)
  [ -z "$rp" ] || { echo "  $(basename $so): $rp"; bad "RPATH / RUNPATH in $(basename $so)"; }
done
rm -rf $D/x
du -sh "${RWHL:-$WHL}"
fi  # SKIP_BUILD

step "4. test venv (fresh python $PYVER; vllm==0.33.0 from PyPI; then the wheel)"
V=$E/kv4pkg_wheel_py$PYVER
rm -rf $V && $BASE/bin/python$PYVER -m venv $V && timeout 600 $V/bin/pip install -q -U pip \
  && timeout ${PIP_LIMIT:-2400} $V/bin/pip install vllm==0.33.0 pytest 2>&1 | grep -E '^(Collecting|Downloading|Successfully|ERROR)' | cut -c1-160 \
  || bad "test venv"
$V/bin/pip install --no-deps "${RWHL:-$WHL}" || bad "install wheel"
(cd /tmp && $V/bin/python -c "import sys, kv4_hopper, kv4_vllm, torch, vllm; print('python', sys.version.split()[0], kv4_hopper.__file__, 'torch', torch.__version__, 'vllm', vllm.__version__)") || bad "import"
$V/bin/pip show -f kv4-hopper | grep -E '_C_|entry_points' | head
echo "PKG BUILD ($PT) $([ $fail = 0 ] && echo PASSED || echo FAILED)"
exit $fail

#!/bin/bash
# 11-22: environment for FA4 native FP8 on SM90 (docs/fa4_baseline_log.md). CPU node with network, no GPU needed:
#   1. venv /scratch/$USER/envs/vllm_fa4 with vLLM's CI wheel at vLLM #63139's merge base (0d8b46bf, FA pin 1b32c5ca =
#      flash-attention #206's base);
#   2. flash-attention #206 (head 8ef2c611, 7 CuTe DSL Python files) applied as a patch to vllm/vllm_flash_attn/cute;
#   3. vLLM #63139 (head 0d99666a, 4 Python files) applied as a patch;
#   4. prebuild our JIT extensions for this source dir (kv4base: decode_fp4, decode_fp4_k8, merge; the vLLM 0.33 env:
#      store_fp4, decode_fp4, merge), so the GPU jobs start without compiling.
#   sbatch -J kv4fa4env -p short --export=ALL,KV4_COMMIT=<hash> slurm/setup_fa4_env.sbatch
#SBATCH -p short
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 02:00:00
#SBATCH -o logs/%x-%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
echo "host $(hostname) job ${SLURM_JOB_ID:-none} KV4_COMMIT=${KV4_COMMIT:-unset}"
E=/scratch/$USER/envs/vllm_fa4
PY=/scratch/$USER/envs/kv4base/bin/python
export PIP_CACHE_DIR=/scratch/$USER/pip_cache
VBASE=0d8b46bf33b26c37c08d59ad3caa7db97f3d0bd3   # vLLM #63139 merge base (wheel exists on wheels.vllm.ai)
VHEAD=0d99666a4f9be18acd8bdac59f4812953785fd50   # vLLM #63139 head
FBASE=1b32c5caf71f5183248bdeda0855d4669b1d8744   # flash-attention #206 base (= vLLM's FA pin at VBASE)
FHEAD=8ef2c611192870bb18f1a9fa908da41b9ed23f6d   # flash-attention #206 head
WHEEL="https://wheels.vllm.ai/$VBASE/vllm-0.34.0rc1.dev955%2Bg0d8b46bf3-cp38-abi3-manylinux_2_28_x86_64.whl"

if [ ! -x $E/bin/python ]; then
  $PY -m venv $E || exit 1
  $E/bin/pip install -q -U pip
fi
if ! $E/bin/pip show vllm 2>/dev/null | grep -q "0.34.0rc1.dev955"; then
  $E/bin/pip install "$WHEEL" || { echo "SETUP FAIL: vllm wheel install"; exit 1; }
fi
$E/bin/pip list 2>/dev/null | grep -iE "^torch |^vllm |flashinfer|cutlass|quack|tvm|triton |cuda-python"
$E/bin/python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda)"
SP=$(ls -d $E/lib/python3.*/site-packages | head -1)

W=/scratch/$USER/fa4_patches
rm -rf $W && mkdir -p $W/fa_base $W/fa_head $W/v_base $W/v_head
FA_FILES="config flash_fwd flash_fwd_sm90 interface softmax tile_scheduler utils"
V_FILES="vllm/v1/attention/backends/fa_utils.py vllm/v1/attention/backends/flash_attn.py vllm/vllm_flash_attn/flash_attn_interface.py vllm/model_executor/models/config.py"
ok=1
for f in $FA_FILES; do
  curl -fsSL -o $W/fa_base/$f.py https://raw.githubusercontent.com/vllm-project/flash-attention/$FBASE/flash_attn/cute/$f.py || ok=0
  curl -fsSL -o $W/fa_head/$f.py https://raw.githubusercontent.com/jhaotingc/flash-attention/$FHEAD/flash_attn/cute/$f.py || ok=0
done
for f in $V_FILES; do
  n=$(echo $f | tr / _)
  curl -fsSL -o $W/v_base/$n https://raw.githubusercontent.com/vllm-project/vllm/$VBASE/$f || ok=0
  curl -fsSL -o $W/v_head/$n https://raw.githubusercontent.com/jhaotingc/vllm/$VHEAD/$f || ok=0
done
[ $ok = 1 ] || { echo "SETUP FAIL: download of PR files"; exit 1; }
# vLLM vendors FA4 as vllm.vllm_flash_attn.cute: apply the same import rewrite to both sides
sed -i 's/\bflash_attn\.cute\b/vllm.vllm_flash_attn.cute/g' $W/fa_base/*.py $W/fa_head/*.py

mkdir -p $E/orig_files
apply() {  # apply(installed, base, head): check installed == base, then patch installed with diff(base, head)
  local inst=$1 base=$2 head=$3
  local key=$(echo ${inst#$SP/} | tr / _)   # cute/config.py and models/config.py share a basename
  [ -f $E/orig_files/$key.orig ] && cp $E/orig_files/$key.orig $inst  # rerun: start from the wheel's file
  cp -n $inst $E/orig_files/$key.orig
  if cmp -s $inst $base; then echo "BASE MATCH $inst"; else echo "BASE DIFFERS $inst:"; diff $base $inst | head -20; fi
  diff -u $base $head > $W/$key.patch
  if patch --dry-run -s $inst < $W/$key.patch >/dev/null; then
    patch -s $inst < $W/$key.patch && echo "PATCHED $inst ($(grep -c '^[+-][^+-]' $W/$key.patch) changed lines)"
  else
    echo "SETUP FAIL: patch does not apply to $inst"; ok=0
  fi
}
for f in $FA_FILES; do apply $SP/vllm/vllm_flash_attn/cute/$f.py $W/fa_base/$f.py $W/fa_head/$f.py; done
for f in $V_FILES; do n=$(echo $f | tr / _); apply $SP/$f $W/v_base/$n $W/v_head/$n; done
find $SP/vllm -name "__pycache__" -path "*vllm_flash_attn*" -prune -exec rm -rf {} + 2>/dev/null
grep -c "native_fp8" $SP/vllm/vllm_flash_attn/cute/interface.py | sed 's/^/native_fp8 mentions in cute\/interface.py: /'
grep -n "FA4 runs FP8 KV cache natively on SM90" $SP/vllm/v1/attention/backends/fa_utils.py
[ $ok = 1 ] || exit 1
$E/bin/python -c "import vllm, importlib.metadata as md; print('import ok: vllm', md.version('vllm'))" 2>&1 | tail -1

# prebuild our extensions for this source dir (as slurm/prebuild.sbatch)
prebuild() {  # prebuild <env> <ext dir> <cuda module> <modules...>
  local env=$1 dir=$2 mod=$3; shift 3
  ( module load $mod 2>/dev/null || true
    export PYTHONPATH=$SLURM_SUBMIT_DIR TORCH_EXTENSIONS_DIR=$dir TORCH_CUDA_ARCH_LIST=9.0a MAX_JOBS=8
    for m in "$@"; do
      /scratch/$USER/envs/$env/bin/python - "$m" <<'PY'
import importlib, sys
m = sys.argv[1]
try:
    importlib.import_module(m).ext()
    print(f"BUILD {m}: built and imported")
except Exception as ex:  # noqa: BLE001
    print(f"BUILD {m}: {'compile error' if 'Error building' in str(ex) else 'built, import failed (no GPU?)'}: {str(ex).splitlines()[-1][:200]}")
PY
    done )
}
prebuild kv4base /scratch/$USER/torch_ext_kv4-fa4 cuda/12.8.0 kv4_hopper.cuda.decode_fp4 kv4_hopper.cuda.decode_fp4_k8 kv4_hopper.cuda.merge
prebuild vllm /scratch/$USER/torch_ext_vllm_$(basename $SLURM_SUBMIT_DIR) cuda/13.2.0 kv4_hopper.cuda.store_fp4 kv4_hopper.cuda.decode_fp4 kv4_hopper.cuda.merge
echo "SETUP DONE"

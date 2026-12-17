#!/bin/bash
# 0.2.1 (12-04, CPU, `short`): make the 0.2.1 release files from the 5 files uploaded as 0.2.0 WITHOUT rebuilding the
# kernels. 0.2.1 changes only pure-Python files (kv4_vllm/calibrate.py: works without accelerate; kv4_vllm/bench.py:
# lint fix), the calib extra (+accelerate), the version and README_pypi.md. Kernel sources and prebuilt modules keep
# 0.2.0's bytes (the release branch rel-0.2.1 starts at the 0.2.0 release commit).
#  0. the 0.2.0 files in dist_release/ are the bytes pypi.org serves (sha256 from the PyPI JSON API)
#  1. sdist: built fresh from this checkout (same env and command as pkg_build step 2); every member must equal the
#     0.2.0 sdist's except an expected list (version, extra, changed .py files, README, egg-info metadata)
#  2. wheels: 0.2.0 wheel, with calibrate.py / bench.py from this checkout, dist-info renamed, METADATA = old header
#     with Version and Requires-Dist from the new sdist's PKG-INFO, description = README_pypi.md; `wheel pack`.
#     Every other member (all .so, .cu, calibration files) must be byte-identical to 0.2.0
#  3. twine check, unwanted-file check
#  4. fresh python 3.12 venv: vllm==0.33.0, then the cp312 wheel with [calib]; version, entry points; kv4-calibrate
#     --device cpu on Qwen3-0.6B (head dim 128; 12399564 used Qwen2.5-0.5B, head dim 64, which kv4-calibrate refuses) with accelerate, then again after `pip uninstall accelerate` (the 0.2.0
#     failure); both files must load and agree. Then the sdist (--no-binary, no build of kernels) installs and imports.
# Output: dist_release/ gets the 5 files of $VER. Last line: PKG PATCH PASSED / FAILED.
#   cd ~/kv4-pkg && sbatch -J kv4pkgx -p short --export=ALL,KV4_COMMIT=<hash> slurm/pkg_patch.sbatch
#SBATCH -c 8
#SBATCH --mem=24G
#SBATCH -t 01:30:00
#SBATCH -o logs/%x-%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
[ "$(basename "$SLURM_SUBMIT_DIR")" = kv4-pkg ] || { echo "submit from ~/kv4-pkg"; exit 2; }
VER=$(sed -n 's/^version = "\(.*\)"/\1/p' pyproject.toml); OLD=${OLD:-0.2.0}
[ -n "$VER" ] && [ "$VER" != "$OLD" ] || { echo "version $VER"; exit 2; }
echo "host $(hostname) job ${SLURM_JOB_ID:-none} KV4_COMMIT=${KV4_COMMIT:-unset} $OLD -> $VER"
E=/scratch/$USER/envs; T=$E/kv4pkg_tools/bin; OUT=dist_$VER
export PIP_CACHE_DIR=/scratch/$USER/pip_cache OMP_NUM_THREADS=8
PIPT="--timeout 30 --retries 2"
fail=0; t0=$(date +%s)
step() { echo; echo "==== $* (t=$(( $(date +%s) - t0 )) s)"; }
bad() { echo "CHECK FAILED: $*"; fail=1; }
die() { echo "CHECK FAILED: $*"; echo "PKG PATCH FAILED"; exit 1; }
$T/python -c "import wheel, twine" 2>/dev/null || $T/pip install -q $PIPT wheel twine || die "tools venv"

step "0. dist_release $OLD == pypi.org"
$T/python - "$OLD" <<'PYEOF' || die "dist_release $OLD differs from PyPI"
import hashlib, json, os, sys, urllib.request
old = sys.argv[1]
j = json.load(urllib.request.urlopen(f"https://pypi.org/pypi/kv4-hopper/{old}/json", timeout=60))
pypi = {u["filename"]: u["digests"]["sha256"] for u in j["urls"]}
local = {f: hashlib.sha256(open(os.path.join("dist_release", f), "rb").read()).hexdigest()
         for f in os.listdir("dist_release") if f.startswith(f"kv4_hopper-{old}")}
for f in sorted(set(pypi) | set(local)):
    print(f, "same" if pypi.get(f) == local.get(f) else f"DIFFERENT pypi={pypi.get(f)} local={local.get(f)}")
sys.exit(0 if pypi == local and len(local) == 5 else 1)
PYEOF

step "1. sdist $VER (fresh build in /tmp/kv4-hopper-$VER)"
rm -rf $OUT && mkdir -p $OUT
BD=/tmp/kv4-hopper-${VER}
rm -rf $BD && mkdir -p $BD/integrations/vllm_plugin && cp -r kv4_hopper setup.py pyproject.toml MANIFEST.in README_pypi.md LICENSE NOTICE $BD/ \
  && cp -r integrations/vllm_plugin/kv4_vllm $BD/integrations/vllm_plugin/ && rm -rf $BD/kv4_hopper/kernels \
  && find $BD -name __pycache__ -prune -exec rm -rf {} + || die "copy to $BD"
( cd $BD && source $E/vllm/bin/activate && python setup.py -q sdist -d "$SLURM_SUBMIT_DIR/$OUT" 2>&1 | tail -5 ) || die "sdist build"
[ -f $OUT/kv4_hopper-$VER.tar.gz ] || die "no sdist"

step "2. compare sdist, patch wheels"
$T/python - "$OLD" "$VER" "$OUT" <<'PYEOF'
import hashlib, os, subprocess, sys, tarfile, tempfile, zipfile, shutil, glob
old, ver, out = sys.argv[1:4]
T = os.path.dirname(sys.executable)
h = lambda b: hashlib.sha256(b).hexdigest()
readme = open("README_pypi.md", encoding="utf-8").read()
fail = 0
def members_tar(p, top):
    with tarfile.open(p) as t:
        return {m.name.split("/", 1)[1] if "/" in m.name else "": (h(t.extractfile(m).read()) if m.isfile() else m.type)
                for m in t.getmembers()}
# sdist
a = members_tar(f"dist_release/kv4_hopper-{old}.tar.gz", old); b = members_tar(f"{out}/kv4_hopper-{ver}.tar.gz", ver)
EXPECT = {"PKG-INFO", "pyproject.toml", "README_pypi.md", "kv4_hopper.egg-info/PKG-INFO",
          "kv4_hopper.egg-info/requires.txt", "integrations/vllm_plugin/kv4_vllm/calibrate.py",
          "integrations/vllm_plugin/kv4_vllm/bench.py"}
diff = {k for k in set(a) | set(b) if a.get(k) != b.get(k)}
print(f"sdist: {len(a)} / {len(b)} members; differing: {sorted(diff)}")
if diff != EXPECT:
    print("  unexpected:", sorted(diff - EXPECT), "missing:", sorted(EXPECT - diff)); fail = 1
# every source member of the new sdist == this checkout (the release commit)
with tarfile.open(f"{out}/kv4_hopper-{ver}.tar.gz") as t:
    pkginfo = t.extractfile(f"kv4_hopper-{ver}/PKG-INFO").read().decode()
    for m in t.getmembers():
        rel = m.name.split("/", 1)[1] if "/" in m.name else ""
        if m.isfile() and os.path.isfile(rel) and not rel.endswith(("PKG-INFO", "setup.cfg")):
            if h(t.extractfile(m).read()) != h(open(rel, "rb").read()):
                print("  sdist member differs from checkout:", rel); fail = 1
new_head = pkginfo.partition("\n\n")[0].splitlines()
new_req = [l for l in new_head if l.startswith(("Requires-Dist:", "Provides-Extra:"))]
print("new Requires-Dist / Provides-Extra:", new_req)
if 'Requires-Dist: accelerate; extra == "calib"' not in new_req: print("  accelerate not in calib extra"); fail = 1
# wheels
CHANGED = {"kv4_vllm/calibrate.py": "integrations/vllm_plugin/kv4_vllm/calibrate.py",
           "kv4_vllm/bench.py": "integrations/vllm_plugin/kv4_vllm/bench.py"}
odi, ndi = f"kv4_hopper-{old}.dist-info", f"kv4_hopper-{ver}.dist-info"
for f in sorted(glob.glob(f"dist_release/kv4_hopper-{old}-cp31*-manylinux_2_34_x86_64.whl")):
    with tempfile.TemporaryDirectory() as td:
        subprocess.run([f"{T}/wheel", "unpack", "-d", td, f], check=True, capture_output=True)
        root = os.path.join(td, f"kv4_hopper-{old}")
        for dst, src in CHANGED.items(): shutil.copyfile(src, os.path.join(root, dst))
        os.rename(os.path.join(root, odi), os.path.join(root, ndi))
        os.remove(os.path.join(root, ndi, "RECORD"))
        mp = os.path.join(root, ndi, "METADATA"); head = open(mp, encoding="utf-8").read().partition("\n\n")[0].splitlines()
        nh, put = [], False
        for l in head:
            if l.startswith("Version:"): nh.append(f"Version: {ver}")
            elif l.startswith(("Requires-Dist:", "Provides-Extra:")):
                if not put: nh += new_req; put = True
            else: nh.append(l)
        open(mp, "w", encoding="utf-8").write("\n".join(nh) + "\n\n" + readme)
        nroot = os.path.join(td, f"kv4_hopper-{ver}"); os.rename(root, nroot)
        subprocess.run([f"{T}/wheel", "pack", "-d", out, nroot], check=True, capture_output=True)
    name = os.path.basename(f).replace(f"-{old}-", f"-{ver}-"); nf = os.path.join(out, name)
    za, zb = zipfile.ZipFile(f), zipfile.ZipFile(nf)
    ma = {i.filename.replace(odi, ndi): h(za.read(i)) for i in za.infolist() if not i.filename.endswith("/")}
    mb = {i.filename: h(zb.read(i)) for i in zb.infolist() if not i.filename.endswith("/")}
    d = {k for k in set(ma) | set(mb) if ma.get(k) != mb.get(k)}
    exp = set(CHANGED) | {f"{ndi}/METADATA", f"{ndi}/RECORD"}
    so = sorted(k for k in mb if k.endswith(".so"))
    ho, hn = za.read(f"{odi}/METADATA").decode().partition("\n\n")[0], zb.read(f"{ndi}/METADATA").decode().partition("\n\n")[0]
    strip = lambda s: [l for l in s.splitlines() if not l.startswith(("Version:", "Requires-Dist:", "Provides-Extra:"))]
    ok = d == exp and strip(ho) == strip(hn) and f"Version: {ver}" in hn and zb.read(f"{ndi}/METADATA").decode().partition("\n\n")[2] == readme
    for dst, src in CHANGED.items(): ok &= zb.read(dst) == open(src, "rb").read()
    print(f"{name}: {len(mb)} files, {len(so)} .so identical to {old}, differing {sorted(d)} -> {'OK' if ok else 'BAD'}")
    fail |= not ok
sys.exit(fail)
PYEOF
[ $? = 0 ] || bad "patch / compare"
ls $OUT/*.whl | wc -l | grep -qx 4 || bad "expected 4 wheels in $OUT"

step "3. twine check, unwanted files"
$T/twine check $OUT/* || bad "twine check"
for f in $OUT/*.whl; do unzip -Z1 $f; done | grep -E '(^|/)(results|docs|paper|bench|tests|baselines|repro|slurm|tools)/|decode_int4|kside|\.ipynb' && bad "unwanted files in wheels"
tar tzf $OUT/kv4_hopper-$VER.tar.gz | grep -E '(^|/)(results|docs|paper|bench|tests|baselines|repro|slurm|tools)/|decode_int4|kside|\.ipynb' && bad "unwanted files in sdist"
sha256sum $OUT/*

step "4. fresh python 3.12 venv: vllm==0.33.0, then kv4-hopper[calib] from the cp312 wheel"
W=$(mktemp -d /tmp/kv4patch.XXXXXX); V=$W/venv; cd $W
export HF_HOME=/scratch/$USER/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
$E/kv4py3.12_base_v2/bin/python3.12 -m venv $V && $V/bin/pip install -q $PIPT -U pip \
  && timeout 1500 $V/bin/pip install -q $PIPT vllm==0.33.0 \
  && timeout 900 $V/bin/pip install -q $PIPT "$(ls $SLURM_SUBMIT_DIR/$OUT/kv4_hopper-$VER-cp312-*.whl)[calib]" || die "install"
$V/bin/python -c "import importlib.metadata as m, kv4_vllm, kv4_vllm.calibrate, kv4_vllm.bench, kv4_vllm.compare; v = m.version('kv4-hopper'); print('kv4-hopper', v, 'accelerate', m.version('accelerate')); assert v == '$VER'" || bad "version / imports"
for c in kv4-calibrate kv4-compare kv4-bench; do $V/bin/$c --help > /dev/null 2>&1 && echo "$c --help ok" || bad "$c --help"; done
CAL="--model ${CAL_MODEL:-Qwen/Qwen3-0.6B} --device cpu --prompts 2 --tokens 512"
s=$(date +%s); $V/bin/kv4-calibrate $CAL --out with_acc.pt > c1.log 2>&1 && [ -s with_acc.pt ] && echo "kv4-calibrate (accelerate installed): ok, $(( $(date +%s) - s )) s" || { tail -5 c1.log; bad "kv4-calibrate with accelerate"; }
$V/bin/pip uninstall -q -y accelerate
s=$(date +%s); $V/bin/kv4-calibrate $CAL --out no_acc.pt > c2.log 2>&1 && [ -s no_acc.pt ] && echo "kv4-calibrate (no accelerate, the 0.2.0 failure): ok, $(( $(date +%s) - s )) s" || { tail -5 c2.log; bad "kv4-calibrate without accelerate"; }
$V/bin/python - <<'PYEOF' || bad "calibration files"
import torch
a, b = torch.load("with_acc.pt", weights_only=False), torch.load("no_acc.pt", weights_only=False)
def flat(x, p=""):
    if isinstance(x, dict):
        for k, v in x.items(): yield from flat(v, f"{p}/{k}")
    elif isinstance(x, (list, tuple)):
        for i, v in enumerate(x): yield from flat(v, f"{p}/{i}")
    else: yield p, x
fa, fb = dict(flat(a)), dict(flat(b))
assert fa.keys() == fb.keys(), "different keys"
md = max((float((fa[k].float() - fb[k].float()).abs().max()) for k in fa if torch.is_tensor(fa[k])), default=0.0)
print(f"calibration files: {len(fa)} entries, same keys, max |diff| {md:.3g}")
assert md < 1e-3, "files disagree"
PYEOF
step "4b. sdist installs (no kernel build) and imports"
$V/bin/pip install -q $PIPT --no-deps --force-reinstall --no-binary kv4-hopper $SLURM_SUBMIT_DIR/$OUT/kv4_hopper-$VER.tar.gz \
  && $V/bin/python -c "import importlib.metadata as m, kv4_vllm.calibrate; assert m.version('kv4-hopper') == '$VER'; print('sdist ok')" || bad "sdist install"
cd "$SLURM_SUBMIT_DIR"; rm -rf $W

if [ $fail = 0 ]; then
  cp -p $OUT/kv4_hopper-$VER* dist_release/ && for f in $OUT/kv4_hopper-$VER*; do cmp $f dist_release/$(basename $f) || fail=1; done
  ls dist_release | grep -c "kv4_hopper-$VER" | grep -qx 5 || bad "dist_release does not hold 5 $VER files"
fi
echo "total $(( $(date +%s) - t0 )) s"
echo "PKG PATCH $([ $fail = 0 ] && echo PASSED || echo FAILED)"
exit $fail

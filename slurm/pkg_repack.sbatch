#!/bin/bash
# pkg-0.1 step 4c (CPU, `short`, 12-01): put the corrected README_pypi.md (8db8488: arXiv v2 title, Python 3.11-3.14,
# prefill wording, HF calibration link) into the 5 TESTED release files WITHOUT rebuilding anything:
#  - wheels: replace the long description in <dist-info>/METADATA (everything after the header block), then
#    `wheel pack` (regenerates RECORD); every other member stays byte-identical;
#  - sdist: rewrite README_pypi.md and the description of PKG-INFO / *.egg-info/PKG-INFO; every other member copied
#    byte for byte.
# Checks: per file, all members except METADATA / RECORD / PKG-INFO / README_pypi.md identical to the tested file
# (sha256 per member), METADATA header lines unchanged, description == the new README; twine check (README renders).
# Output: dist_release/ (5 files). Last line: PKG REPACK PASSED / FAILED.
#   cd ~/kv4-pkg && sbatch -J kv4pkgr -p short --export=ALL,KV4_COMMIT=<hash> slurm/pkg_repack.sbatch
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 00:20:00
#SBATCH -o logs/%x-%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
[ "$(basename "$SLURM_SUBMIT_DIR")" = kv4-pkg ] || { echo "submit from ~/kv4-pkg"; exit 2; }
echo "host $(hostname) job ${SLURM_JOB_ID:-none} KV4_COMMIT=${KV4_COMMIT:-unset}"
T=/scratch/$USER/envs/kv4pkg_tools/bin
$T/python -c "import wheel" 2>/dev/null || $T/pip install -q wheel || { echo "PKG REPACK FAILED (wheel tool)"; exit 1; }
grep -q 'Without {FP4} Hardware' README_pypi.md || { echo "README_pypi.md is not the corrected one"; exit 1; }
SRC="dist/kv4_hopper-0.1.0.tar.gz dist/repaired/kv4_hopper-0.1.0-cp311-cp311-manylinux_2_34_x86_64.whl"
for v in 3.12 3.13 3.14; do SRC="$SRC dist_py$v/repaired/kv4_hopper-0.1.0-cp${v/./}-cp${v/./}-manylinux_2_34_x86_64.whl"; done
rm -rf dist_release && mkdir -p dist_release
$T/python - $SRC <<'PYEOF'
import hashlib, io, os, subprocess, sys, tarfile, tempfile, zipfile, shutil
readme = open("README_pypi.md", encoding="utf-8").read()
T = os.path.dirname(sys.executable)
SKIP = ("METADATA", "RECORD", "PKG-INFO", "README_pypi.md")
fail = 0
def h(b): return hashlib.sha256(b).hexdigest()
def split_meta(text):
    head, sep, body = text.partition("\n\n")
    return head, body
def new_meta(text):
    head, _ = split_meta(text)
    return head + "\n\n" + readme
for f in sys.argv[1:]:
    name = os.path.basename(f); out = os.path.join("dist_release", name)
    if name.endswith(".whl"):
        with tempfile.TemporaryDirectory() as td:
            subprocess.run([os.path.join(T, "wheel"), "unpack", "-d", td, f], check=True, capture_output=True)
            root = os.path.join(td, os.listdir(td)[0])
            di = next(d for d in os.listdir(root) if d.endswith(".dist-info"))
            mp = os.path.join(root, di, "METADATA")
            old = open(mp, encoding="utf-8").read()
            open(mp, "w", encoding="utf-8").write(new_meta(old))
            subprocess.run([os.path.join(T, "wheel"), "pack", "-d", "dist_release", root], check=True, capture_output=True)
        a, b = zipfile.ZipFile(f), zipfile.ZipFile(out)
        # 12303822: the auditwheel-repaired originals carry 6 directory entries ("kv4_hopper/", ...) that `wheel pack`
        # does not write; they hold no data and pip ignores them, so compare files only
        ma = {i.filename: h(a.read(i)) for i in a.infolist() if not i.filename.endswith("/")}
        mb = {i.filename: h(b.read(i)) for i in b.infolist() if not i.filename.endswith("/")}
        meta_old = a.read(f"{di}/METADATA").decode(); meta_new = b.read(f"{di}/METADATA").decode()
        # RECORD: every line except METADATA's (new hash) and RECORD's own must be identical
        rec = lambda z: {l for l in z.read(f"{di}/RECORD").decode().splitlines()
                         if l and not l.startswith((f"{di}/METADATA,", f"{di}/RECORD,"))}
        if rec(a) != rec(b):
            print(f"{name}: RECORD differs beyond METADATA:", sorted(rec(a) ^ rec(b))[:6]); fail = 1
    else:
        with tarfile.open(f) as ti, tarfile.open(out, "w:gz") as to:
            for m in ti.getmembers():
                data = ti.extractfile(m).read() if m.isfile() else None
                base = os.path.basename(m.name)
                if base == "README_pypi.md": data = readme.encode()
                elif base == "PKG-INFO": data = new_meta(data.decode()).encode()
                if data is not None:
                    m.size = len(data); to.addfile(m, io.BytesIO(data))
                else:
                    to.addfile(m)
        def members(p):
            with tarfile.open(p) as t:
                return {m.name: (h(t.extractfile(m).read()) if m.isfile() else m.type) for m in t.getmembers()}
        ma, mb = members(f), members(out)
        with tarfile.open(f) as t: meta_old = t.extractfile(next(m for m in t.getmembers() if m.name.count("/") == 1 and m.name.endswith("/PKG-INFO"))).read().decode()
        with tarfile.open(out) as t: meta_new = t.extractfile(next(m for m in t.getmembers() if m.name.count("/") == 1 and m.name.endswith("/PKG-INFO"))).read().decode()
    same_set = set(ma) == set(mb)
    diff = [k for k in ma if not k.endswith(SKIP) and ma.get(k) != mb.get(k)]
    changed = sorted(k for k in ma if k.endswith(SKIP) and ma.get(k) != mb.get(k))
    head_ok = split_meta(meta_old)[0] == split_meta(meta_new)[0]
    desc_ok = split_meta(meta_new)[1] == readme
    ok = same_set and not diff and head_ok and desc_ok
    fail |= not ok
    print(f"{name}: members {len(ma)} same-set {same_set} other-members-identical {not diff} header-unchanged {head_ok} "
          f"description=README {desc_ok} changed {changed} -> {'OK' if ok else 'BAD'}")
    if diff: print("   differing:", diff[:10])
sys.exit(fail)
PYEOF
rc=$?
$T/twine check dist_release/* || rc=1
ls -la dist_release; sha256sum dist_release/*
echo "PKG REPACK $([ $rc = 0 ] && echo PASSED || echo FAILED)"

#!/bin/bash
# pkg-0.1 step 5 (12-01): upload the repacked release set (dist_release/, slurm/pkg_repack.sbatch) to PyPI (CPU, `short`).
# The author's token lives in ~/.pypirc (section [pypi], mode 600), written by the author; this script never
# prints or copies it. Files uploaded: the 5 files in dist_release/ (cp311-cp314 wheels + sdist, README fixed, every other
# member byte-identical to the tested files). Also refuses unless each description carries the v2 title. Refuses to run unless every file's metadata says Requires-Python >=3.11,<3.15.
#   cd ~/kv4-pkg && sbatch -J kv4pkgp -p short --export=ALL,KV4_COMMIT=<hash> slurm/pkg_pypi.sbatch
#SBATCH -c 2
#SBATCH --mem=4G
#SBATCH -t 00:20:00
#SBATCH -o logs/%x-%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
VER=$(sed -n 's/^version = "\(.*\)"/\1/p' pyproject.toml)   # 12-02: the version from pyproject.toml (was 0.1.0 literal)
[ -n "$VER" ] || { echo "no version in pyproject.toml"; exit 2; }
[ "$(basename "$SLURM_SUBMIT_DIR")" = kv4-pkg ] || { echo "submit from ~/kv4-pkg"; exit 2; }
echo "host $(hostname) job ${SLURM_JOB_ID:-none} KV4_COMMIT=${KV4_COMMIT:-unset}"
T=/scratch/$USER/envs/kv4pkg_tools/bin
[ -f ~/.pypirc ] && grep -q '^\[pypi\]' ~/.pypirc || { echo "no [pypi] section in ~/.pypirc"; exit 2; }
[ "$(stat -c %a ~/.pypirc)" = 600 ] || { echo "~/.pypirc must be mode 600"; exit 2; }
FILES=$(ls dist_release/kv4_hopper-${VER}-cp31[1-4]-*.whl dist_release/kv4_hopper-${VER}.tar.gz 2>/dev/null)
echo "$FILES"
[ "$(echo "$FILES" | wc -l)" = 5 ] || { echo "expected 5 files"; exit 1; }
for f in $FILES; do
  case $f in
    *.whl) m=$(unzip -p "$f" "kv4_hopper-$VER.dist-info/METADATA" | grep '^Requires-Python') ;;
    *.tar.gz) m=$(tar xzf "$f" -O kv4_hopper-${VER}/PKG-INFO | grep '^Requires-Python') ;;
  esac
  echo "$(basename $f): $m"
  # 12-01: setuptools may reorder the specifiers ("<3.15,>=3.11"; job 12298906 stopped here), so check each bound
  { echo "$m" | grep -q '>=3.11' && echo "$m" | grep -q '<3.15'; } || { echo "stale metadata in $f"; exit 1; }
  case $f in
    *.whl) d=$(unzip -p "$f" "kv4_hopper-${VER}.dist-info/METADATA") ;;
    *.tar.gz) d=$(tar xzf "$f" -O kv4_hopper-${VER}/PKG-INFO) ;;
  esac
  echo "$d" | grep -q "Without {FP4} Hardware" || { echo "old README in $f"; exit 1; }
done
$T/twine check $FILES || exit 1
$T/twine upload --non-interactive --repository pypi --config-file ~/.pypirc $FILES
rc=$?
echo "PYPI UPLOAD $([ $rc = 0 ] && echo DONE || echo FAILED)"
exit $rc

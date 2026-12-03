#!/bin/bash
# 12-03: (1) check the ncu_target.py --time fix (cuda_nvfp4 crashed: global `a` clobbered by the timing events);
# (2) sample the SM clock while our dense NVFP4 kernel (and FlashInfer NVFP4 as a reference) runs back to back,
# to test whether the issue budget (7 instr/B at the 1.98 GHz boost clock) holds at the sustained clock.
# Prereg in docs/plan_EN.md (12-03 clock probe).
#   sbatch -J kv4clk -p gpu-short --gres=gpu:h200:1 --exclude=d4053,d4077 slurm/clock_probe.sbatch
#SBATCH -p gpu-short
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 00:15:00
#SBATCH -o logs/%x-%j.out

set -uo pipefail
module load cuda/12.8.0 2>/dev/null || true
source /scratch/$USER/envs/kv4base/bin/activate
export FLASHINFER_WORKSPACE_BASE=/scratch/$USER/flashinfer_cache TORCH_EXTENSIONS_DIR=/scratch/$USER/torch_ext
export PYTHONPATH=$SLURM_SUBMIT_DIR
cd "$SLURM_SUBMIT_DIR"
OUT=results/clock; mkdir -p $OUT
J=${SLURM_JOB_ID:-none}
echo "host $(hostname) job $J KV4_COMMIT=${KV4_COMMIT:-unset}"
nvidia-smi --query-gpu=name,driver_version,clocks.max.sm,clocks.max.mem,power.limit --format=csv,noheader

if [ "${CLK_TIME:-1}" = 1 ]; then   # 12-03: CLK_TIME=0 skips the --time check; CLK_IMPLS sets the loop order
echo "== (1) --time fix"
for shp in "8 65536" "32 16384"; do
    set -- $shp
    python bench/ncu_target.py --impl cuda_nvfp4 --batch $1 --ctx $2 --time --time-csv $OUT/time_fix_$J.csv 2>&1 \
        | grep -E "^TIME|Error|error" | tail -3
done
fi

echo "== (2) clock under load"
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,clocks_event_reasons.active \
    --format=csv,noheader,nounits -lms 100 > $OUT/smi_$J.csv &
SMI=$!
sleep 2
k=0
for impl in ${CLK_IMPLS:-cuda_nvfp4 fi_nvfp4}; do
    k=$((k + 1))   # label repeats (ours, xqa, ours) apart
    python bench/ncu_target.py --impl $impl --batch 32 --ctx 16384 --loop 30 2>&1 | grep -E "^LOOP|Error|error" \
        | sed "s/^/${impl}#$k /" | tee -a $OUT/loops_$J.txt
    sleep 2
done
kill $SMI
python - $OUT/smi_$J.csv $OUT/loops_$J.txt <<'EOF'
import sys, datetime, statistics
rows = []
for line in open(sys.argv[1]):
    f = [x.strip() for x in line.split(",")]
    try:
        t = datetime.datetime.strptime(f[0], "%Y/%m/%d %H:%M:%S.%f").timestamp()
        rows.append((t, float(f[1]), float(f[2]), float(f[3]), float(f[4]), f[5]))
    except (ValueError, IndexError):
        pass
win = {}
for line in open(sys.argv[2]):
    p = line.split()
    if len(p) >= 3 and p[1] in ("LOOP_BEGIN", "LOOP_END"):
        win.setdefault(p[0], {})[p[1]] = float(p[2])
for impl, w in win.items():
    if "LOOP_BEGIN" not in w or "LOOP_END" not in w:
        print(impl, "incomplete loop"); continue
    s = [r for r in rows if w["LOOP_BEGIN"] + 1 <= r[0] <= w["LOOP_END"]]  # skip the first second (ramp)
    if not s:
        print(impl, "no samples"); continue
    sm = sorted(r[1] for r in s)
    reasons = sorted(set(r[5] for r in s))
    budget = lambda mhz: 132 * 4 * 32 * mhz * 1e6 / 4.8e12
    print(f"{impl}: n={len(s)} SM MHz median {statistics.median(sm):.0f} min {sm[0]:.0f} p5 {sm[len(sm)//20]:.0f} "
          f"max {sm[-1]:.0f}; mem MHz median {statistics.median(r[2] for r in s):.0f}; "
          f"power W median {statistics.median(r[3] for r in s):.0f}; temp C max {max(r[4] for r in s):.0f}; "
          f"reasons {reasons}; budget at median clock {budget(statistics.median(sm)):.2f} instr/B")
EOF
echo "== done $(date +%T)"

#!/bin/bash
# 12-03: time per call with the SMs restricted by torch.cuda green contexts (all, 128, 96, 64, 32 SMs), 32 x 16K, H200:
# a read-only reference (BF16 sum over the NVFP4 cache's bytes), our dense NVFP4 kernel, FlashInfer NVFP4, XQA FP8.
# Separates per-SM-limited time (scales with 1/SMs) from device-bandwidth-limited time; it does not separate issue
# rate from per-SM memory parallelism. Prereg in docs/plan_EN.md (12-03 SM scaling).
#   sbatch -J kv4sms -p gpu-short --gres=gpu:h200:1 --exclude=d4053,d4077 slurm/sm_scale.sbatch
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
OUT=results/sm_scale; mkdir -p $OUT
J=${SLURM_JOB_ID:-none}
echo "host $(hostname) job $J KV4_COMMIT=${KV4_COMMIT:-unset} $(date +%T)"
nvidia-smi --query-gpu=name,driver_version,clocks.max.sm,power.limit --format=csv,noheader
nvidia-smi --query-gpu=timestamp,clocks.sm,power.draw,clocks_event_reasons.active \
    --format=csv,noheader,nounits -lms 200 > $OUT/smi_$J.csv &
SMI=$!
for impl in ${SMS_IMPLS:-ref_read cuda_nvfp4 fi_nvfp4 xqa_p16}; do
    echo "== $impl $(date +%T)"
    python bench/ncu_target.py --impl $impl --batch 32 --ctx 16384 --time --sms ${SMS_LIST:-0,128,96,64,32} \
        --time-csv $OUT/sm_scale_$J.csv 2>&1 | grep -E "^TIME|Error|error" | tail -8
done
kill $SMI
echo "== S(n) = T(n) / T(all); a per-SM-limited time gives 132/n (128: 1.03, 96: 1.38, 64: 2.06, 32: 4.13)"
awk -F, 'NR > 1 { sub(/\r$/, ""); t[$1 "," $11] = $4; if ($11 == 0) base[$1] = $4; impls[$1] = 1; sms[$11] = 1 }
    END { for (i in impls) { line = i ":"; for (n = 0; n <= 132; n++) if (n in sms && (i "," n) in t)
          line = line sprintf("  %s %.4f ms (S %.2f)", n ? n : "all", t[i "," n], t[i "," n] / base[i]); print line } }' \
    $OUT/sm_scale_$J.csv
awk -F, '{ c[NR] = $2 + 0; p[NR] = $3 + 0 } END { n = asort(c); asort(p); print "SM MHz median " c[int(n / 2)] \
    ", min " c[1] "; power W median " p[int(n / 2)] " (whole job, " n " samples)" }' $OUT/smi_$J.csv
echo "== done $(date +%T)"

#!/bin/bash
# pkg-0.1 (CPU, `short`): `kv4-calibrate` (kv4_vllm/calibrate.py) against the research script that made the paper's
# files (bench/calib_kv.py), same model, text and device: every entry must be identical. Qwen3-0.6B (head dim 128,
# 28 layers, 8 KV heads; cached on kk), CPU, BF16, 2 x 512 tokens to stay small. fp4 conda env (transformers,
# datasets), the package branch on PYTHONPATH. Submit from ~/kv4-pkg:
#   cd ~/kv4-pkg && sbatch -J kv4pkgc -p short --export=ALL,KV4_COMMIT=<hash> slurm/pkg_calib_check.sbatch
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 00:45:00
#SBATCH -o logs/%x-%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
[ "$(basename "$SLURM_SUBMIT_DIR")" = kv4-pkg ] || { echo "submit from ~/kv4-pkg, not $SLURM_SUBMIT_DIR"; exit 2; }
echo "host $(hostname) job ${SLURM_JOB_ID:-none} KV4_COMMIT=${KV4_COMMIT:-unset}"
export HF_HOME=/scratch/$USER/hf_cache HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONPATH=$SLURM_SUBMIT_DIR:$SLURM_SUBMIT_DIR/integrations/vllm_plugin
P=~/.conda/envs/fp4/bin/python
O=/scratch/$USER/kv4pkg_calib_${SLURM_JOB_ID:-x}; mkdir -p $O
A=(--model Qwen/Qwen3-0.6B --prompts 2 --tokens 512 --device cpu)
$P bench/calib_kv.py "${A[@]}" --out $O/research.pt | tail -2
$P -m kv4_vllm.calibrate "${A[@]}" --out $O/package.pt | tail -2
$P - $O/research.pt $O/package.pt <<'EOF'
import sys, torch
a, b = (torch.load(p, map_location="cpu", weights_only=True) for p in sys.argv[1:3])
same = len(a["layers"]) == len(b["layers"]) and all(a[k] == b[k] for k in ("model", "text", "prompts", "tokens", "headroom"))
worst = 0.0
for la, lb in zip(a["layers"], b["layers"]):
    same &= la.keys() == lb.keys()
    for k in la:
        x, y = la[k], lb[k]
        d = (x.float() - y.float()).abs().max().item() if torch.is_tensor(x) else abs(x - y)
        worst = max(worst, d)
print(f"RESULT kv4-calibrate vs bench/calib_kv.py: {len(a['layers'])} layers, keys and metadata equal {same}, "
      f"max abs difference {worst:.3g} -> {'ok' if same and worst == 0 else 'FAIL'}", flush=True)
sys.exit(0 if same and worst == 0 else 1)
EOF

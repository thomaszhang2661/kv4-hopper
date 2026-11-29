"""11-22: `vllm bench forward` per decode step, as bench/vllm_forward_matrix.py (same cases, configs and flags), plus
  fp8_fa  fp8 KV, --attention-backend FLASH_ATTN (with vLLM #63139: FA4 native FP8 on SM90; vLLM 0.33: FA3)
and a wider log filter: which attention backend, FlashAttention version and decode kernel each config resolved to
(docs/fa4_baseline_log.md). Run once per environment (slurm/fa4_vllm_forward.sbatch).

    python bench/vllm_forward_fa4.py --configs fp8,fp8_fa,fp8_fi_xqa --out-dir results/vllm_forward_fa4/pr63139
"""
import argparse
import importlib.metadata as md
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vllm_forward_matrix as vfm  # noqa: E402

CONFIGS = dict(vfm.CONFIGS)
CONFIGS["fp8_fa"] = (["--kv-cache-dtype", "fp8", "--attention-backend", "FLASH_ATTN"], {})
BACKEND_TAGS = ("FlashAttention", "flash_attn", "FLASH_ATTN", "attention backend", "Attention backend", "AttentionBackend",
                "Using AttentionBackendEnum", "backend=", "resolved query dtypes", "artifactory", "TRTLLM", "xqa", "XQA",
                "native FP8", "FA4", "FA3", "block_size", "ULTRAQUANT", "kv4")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--configs", default="fp8,fp8_fa,fp8_fi_xqa")
    p.add_argument("--cases", nargs="*", default=vfm.CASES)
    p.add_argument("--model", default=vfm.M)
    p.add_argument("--max-model-len", default="66048")
    p.add_argument("--out-dir", default="results/vllm_forward_fa4")
    a = p.parse_args()
    vers = {}
    for pkg in ("vllm", "torch", "flashinfer-python", "nvidia-cutlass-dsl", "quack-kernels"):
        try:
            vers[pkg] = md.version(pkg)
        except Exception:  # noqa: BLE001
            pass
    print("versions:", vers, flush=True)
    os.makedirs(a.out_dir, exist_ok=True)
    summary = {}
    for c in a.configs.split(","):
        args, env_extra = CONFIGS[c]
        env = {k: v for k, v in os.environ.items()
               if k not in ("KV4_NO_BOUNDARY", "KV4_BOUNDARY", "KV4_KMEAN", "KV4_SINKS", "KV4_SINK_TIMING")}
        env.setdefault("KV4_VLLM", "0")
        env.update(env_extra)
        out_json = f"{a.out_dir}/{os.path.basename(a.model)}_{c}.json"
        cmd = ["vllm", "bench", "forward", "--model", a.model, "--max-model-len", a.max_model_len,
               "--gpu-memory-utilization", "0.90", "--kv-len-jitter", "0", "--output-json", out_json, *args]
        for case in a.cases:
            cmd += ["--case", case]
        print(f"=== {c}: {' '.join(cmd)}", flush=True)
        r = subprocess.run(cmd, env=env, capture_output=True, text=True)
        lines = (r.stdout + r.stderr).splitlines()
        with open(f"{a.out_dir}/{os.path.basename(a.model)}_{c}.log", "w") as f:
            f.write("\n".join(lines) + "\n")
        keep = [l for l in lines if any(t in l for t in ("[forward]", "Error", "error", "Traceback"))
                and "WARNING" not in l and "rocm" not in l]
        print("\n".join(keep[-60:]), flush=True)
        seen = set()
        for l in lines:
            if any(t in l for t in BACKEND_TAGS) and "non-default args" not in l:
                key = l.split("]", 1)[-1][:220]
                if key not in seen and len(seen) < 25:
                    seen.add(key)
                    print("BACKEND", l[:320], flush=True)
        print(f"=== {c} exit {r.returncode}", flush=True)
        if r.returncode == 0 and os.path.exists(out_json):
            summary[c] = {d["case"]: d["median_us"] for d in json.load(open(out_json))}
    if summary:
        cfgs = list(summary)
        print("\nRESULT median us per decode step\ncase      " + " ".join(f"{c:>14s}" for c in cfgs), flush=True)
        for case in a.cases:
            name = case.split("=")[0]
            print(f"{name:9s} " + " ".join(f"{summary[c].get(name, float('nan')):14.1f}" for c in cfgs), flush=True)
        # 11-23: speed-ups over the first config (time of cfgs[0] / time of each)
        print(f"\nRATIO {cfgs[0]} / config\ncase      " + " ".join(f"{c:>14s}" for c in cfgs[1:]), flush=True)
        for case in a.cases:
            name = case.split("=")[0]
            base = summary[cfgs[0]].get(name, float("nan"))
            print(f"{name:9s} " + " ".join(f"{base / summary[c].get(name, float('nan')):14.3f}" for c in cfgs[1:]),
                  flush=True)


if __name__ == "__main__":
    main()

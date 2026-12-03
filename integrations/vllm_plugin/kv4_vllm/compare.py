"""`kv4-compare --model <id>`: decode step time of the plugin against vLLM's FP8 KV cache, on this GPU.

Runs `vllm bench forward` (vLLM 0.33: exact batches built without the scheduler, one model forward timed as a CUDA
graph, dummy weights, no prefill mixed in) twice, as the paper's Table 6 does:

  fp8   `--kv-cache-dtype fp8 --attention-backend FLASHINFER` (the faster of vLLM's FP8 KV paths on Hopper in our
        runs), plugin off
  kv4   `--kv-cache-dtype ultraquant_4bit --block-size 64` with the plugin and its default recipe; every sequence takes
        the sink path (bench forward never prefills, so no sink would be captured otherwise)

and prints the median step time per case and the speed-up (FP8 time / kv4 time). It also prints which decode kernel
FlashInfer used for FP8: vLLM uses TensorRT-LLM's XQA only if its network check to NVIDIA's artifact server succeeds,
and otherwise falls back to FlashInfer's own decode, a slower baseline (set VLLM_HAS_FLASHINFER_CUBIN=1 if you are
behind a proxy and want the XQA path). Exit status 0 if both runs finished.

This measures speed only (dummy weights). For correctness on your setup run `python -m kv4_vllm.check`.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile

DEFAULT_CASES = ["b1_16k=1*1@16384", "b8_16k=8*1@16384", "b32_16k=32*1@16384", "b16_64k=16*1@65536"]
RUNS = {
    "fp8": (["--kv-cache-dtype", "fp8", "--attention-backend", "FLASHINFER"], {"KV4_VLLM": "0"}),
    "kv4": (["--kv-cache-dtype", "ultraquant_4bit", "--block-size", "64"], {"KV4_VLLM": "1", "KV4_SINK_TIMING": "1"}),
}
BACKEND_HINTS = ("decode_backend=", "JIT module xqa", "artifactory")


def _run(name: str, a: argparse.Namespace, out_dir: str) -> tuple[dict[str, float] | None, list[str], str]:
    args, env_extra = RUNS[name]
    out_json = os.path.join(out_dir, f"{name}.json")
    log_path = os.path.join(out_dir, f"{name}.log")
    cmd = ["vllm", "bench", "forward", "--model", a.model, "--max-model-len", str(a.max_model_len),
           "--gpu-memory-utilization", str(a.gpu_memory_utilization), "--kv-len-jitter", "0",
           "--output-json", out_json, *args]
    for c in a.cases:
        cmd += ["--case", c]
    env = dict(os.environ)
    env.update(env_extra)
    print(f"[{name}] {' '.join(cmd)}", flush=True)
    with open(log_path, "w") as log:
        rc = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    lines = open(log_path, errors="replace").read().splitlines()
    hints = sorted({l.split("]", 1)[-1].strip()[:160] for l in lines if any(h in l for h in BACKEND_HINTS)})
    if rc != 0 or not os.path.exists(out_json):
        tail = "\n".join(lines[-15:])
        print(f"[{name}] FAILED (exit {rc}); last lines of {log_path}:\n{tail}", file=sys.stderr)
        return None, hints, log_path
    times = {r["case"]: float(r["median_us"]) for r in json.load(open(out_json))}
    return times, hints, log_path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="kv4-compare", description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", default="meta-llama/Llama-3.1-8B")
    ap.add_argument("--cases", nargs="*", default=DEFAULT_CASES,
                    help="vllm bench forward cases, NAME=BATCH*QUERY_LEN@KV_LEN (default: %(default)s)")
    ap.add_argument("--max-model-len", type=int, default=66048)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    ap.add_argument("--out-dir", default=None, help="keep JSON and logs here (default: a temporary directory)")
    a = ap.parse_args(argv)
    # The plugin registers only on Hopper; elsewhere the kv4 run would silently time vLLM's own ultraquant_4bit path.
    try:
        import torch
        if not torch.cuda.is_available():
            print("kv4-compare: no CUDA GPU visible; it needs one Hopper GPU (H100 / H200).", file=sys.stderr)
            return 2
        cap, gpu = torch.cuda.get_device_capability(0), torch.cuda.get_device_name(0)
    except Exception as e:  # noqa: BLE001
        print(f"kv4-compare: cannot query the GPU ({e}).", file=sys.stderr)
        return 2
    if cap != (9, 0):
        print(f"kv4-compare: {gpu} is compute capability {cap[0]}.{cap[1]}; kv4-hopper runs only on Hopper (9.0: H100 / "
              "H200), so there is nothing to compare on this GPU.", file=sys.stderr)
        return 2
    print(f"GPU: {gpu}", flush=True)
    out_dir = a.out_dir or tempfile.mkdtemp(prefix="kv4-compare-")
    os.makedirs(out_dir, exist_ok=True)
    try:
        import importlib.metadata as md
        print(f"vllm {md.version('vllm')}, kv4-hopper {md.version('kv4-hopper')}, flashinfer-python "
              f"{md.version('flashinfer-python')}", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"versions: unknown ({e})", flush=True)
    res = {}
    for name in ("fp8", "kv4"):
        res[name] = _run(name, a, out_dir)
    fp8, kv4 = res["fp8"][0], res["kv4"][0]
    print(f"\nFP8 decode kernel (from vLLM's log): {'; '.join(res['fp8'][1]) or 'not reported'}")
    if not (fp8 and kv4):
        print(f"\nkv4-compare: a run failed; logs in {out_dir}", file=sys.stderr)
        return 1
    print(f"\n{'case':<12} {'FP8 ms':>9} {'kv4 ms':>9} {'speed-up':>9}")
    for c in a.cases:
        name = c.split("=", 1)[0]
        if name in fp8 and name in kv4:
            print(f"{name:<12} {fp8[name] / 1e3:>9.3f} {kv4[name] / 1e3:>9.3f} {fp8[name] / kv4[name]:>8.2f}x")
    print(f"\nPer-step decode time, median of CUDA-graph replays, dummy weights. Results and logs: {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

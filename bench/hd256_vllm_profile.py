"""12-03 step 0 of the head-dim-256 extension (docs/prereg_hd256_step0_12-03.md), part V: what share of a vLLM decode
step is full attention on a hybrid D = 256 model?

Qwen3.5-27B (FP8 checkpoint config, dummy weights: `load_format="dummy"`, so only config + tokenizer are needed), FP8
KV cache, in-process engine driven step by step (as bench/decode_smallbatch_profile.py): prefill B requests of S
random tokens until each has 2 output tokens, 4 warm-up decode steps, 24 timed steps (wall time per step()), then 8
steps under torch.profiler. From the trace (bench/profile_trace.py), per step: GPU span, and kernel time per
category; full attention = decode-attention kernels (XQA / FlashInfer decode / FA3 flash_fwd), linear attention =
gated delta rule + causal conv1d kernels, KV write, GEMM, other.

Configs (the FP8 baselines a Hopper user gets):
  fp8_default   kv_cache_dtype fp8, vLLM's default backend
  fp8_fi_xqa    kv_cache_dtype fp8, FLASHINFER, VLLM_HAS_FLASHINFER_CUBIN=1 (XQA on a connected machine; 11-18)
The resolved backend and the attention block size are logged (hybrid models change the attention page size).

    python bench/hd256_vllm_profile.py fp8_default,fp8_fi_xqa --model Qwen/Qwen3.5-27B-FP8 \
        --shapes 8x32768,32x16384,32x32768
"""
import argparse
import csv
import os
import statistics
import subprocess
import sys
import time

CONFIGS = {"fp8_default": ("fp8", {}, {}),
           "fp8_fi_xqa": ("fp8", {"VLLM_HAS_FLASHINFER_CUBIN": "1"}, {"attention_backend": "FLASHINFER"})}
WARM, TIMED, PROF = 4, 24, 8


def category(name):
    n = name.lower()
    if any(t in n for t in ("gated_delta", "delta_rule", "chunk_gla", "fused_recurrent", "causal_conv1d", "gdn",
                            "fused_gdn", "l2norm")):
        return "linear_attn"
    if any(t in n for t in ("xqa", "kernel_mha", "batchdecode", "batch_decode", "flash_fwd", "flashattn",
                            "flash_attn", "fmha", "batchprefill", "single_decode", "mergestate", "merge_state",
                            "combine")):
        return "full_attn"
    if "reshape_and_cache" in n or "append_paged" in n:
        return "kv_write"
    if any(t in n for t in ("gemm", "nvjet", "cutlass", "xmma", "sm90_", "w8a8", "fp8_block", "deep_gemm", "matmul",
                            "splitkreduce")):
        return "gemm"
    return "other"


def child(name, model, shapes, out_dir, max_len):
    import torch
    from torch.profiler import ProfilerActivity, profile, record_function
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import profile_trace as pt
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import RequestOutputKind

    dt, _, kw = CONFIGS[name]
    llm = LLM(model, kv_cache_dtype=dt, max_model_len=max_len, gpu_memory_utilization=0.90,
              enable_prefix_caching=False, async_scheduling=False, load_format="dummy",
              limit_mm_per_prompt={"image": 0, "video": 0}, **kw)
    eng = llm.llm_engine
    vc = eng.vllm_config
    print(f"CFG {name}: model {model} block_size {vc.cache_config.block_size} cudagraph "
          f"{vc.compilation_config.cudagraph_mode} quant {vc.model_config.quantization}", flush=True)
    rows, summary = [], []
    rid = [0]
    for shape in shapes:
        B, S = map(int, shape.split("x"))
        g = torch.Generator().manual_seed(B * 100000 + S)
        sp = SamplingParams(max_tokens=64, min_tokens=64, temperature=0, ignore_eos=True,
                            output_kind=RequestOutputKind.CUMULATIVE)
        ids = []
        for _ in range(B):
            rid[0] += 1
            ids.append(f"r{rid[0]}")
            eng.add_request(ids[-1], {"prompt_token_ids": torch.randint(1000, 30000, (S,), generator=g).tolist()}, sp)
        ntok = {i: 0 for i in ids}

        def step():
            for o in eng.step():
                if o.request_id in ntok:
                    ntok[o.request_id] = len(o.outputs[0].token_ids)

        t0 = time.perf_counter()
        while min(ntok.values()) < 2:
            step()
        tpre = time.perf_counter() - t0
        for _ in range(WARM):
            step()
        times = []
        for _ in range(TIMED):
            torch.cuda.synchronize()
            t = time.perf_counter()
            step()
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t)
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for _ in range(PROF):
                with record_function("P:step"):
                    step()
                    torch.cuda.synchronize()
        while eng.has_unfinished_requests():
            step()
        trace = os.path.join(out_dir, f"hd256_{name}_{shape}_{os.environ.get('SLURM_JOB_ID', 'local')}_trace.json")
        prof.export_chrome_trace(trace)
        ev = pt.load(trace)
        os.system(f"gzip -f {trace}")
        ks = pt.attribute(ev)
        steps = pt.step_ranges(ev, "P:step")
        per = [[] for _ in steps]
        for k in ks:
            t = k["launch_ts"] if k["launch_ts"] is not None else k["ts"]
            for i, (a, b) in enumerate(steps):
                if a <= t <= b:
                    per[i].append(k)
                    break
        spans, busys, agg = [], [], {}
        for sk in per:
            sk.sort(key=lambda k: k["ts"])
            busy, span, _ = pt.gaps(sk)
            spans.append(span)
            busys.append(busy)
            for k in sk:
                x = agg.setdefault(pt.short(k["name"], 160), [0, 0.0])
                x[0] += 1
                x[1] += k["dur"]
        ns = len(per)
        cat = {}
        for kn, (n, us) in agg.items():
            c = category(kn)
            cat[c] = cat.get(c, 0.0) + us / ns
            rows.append(dict(config=name, shape=shape, category=c, kernel=kn, calls_per_step=f"{n / ns:.2f}",
                             us_per_step=f"{us / ns:.1f}"))
        span_us = statistics.median(spans)
        wall = statistics.median(times)
        share = {c: v / span_us for c, v in cat.items()}
        summary.append(dict(config=name, shape=shape, step_ms_median=f"{wall * 1e3:.3f}",
                            gpu_span_ms=f"{span_us / 1e3:.3f}", gpu_busy_ms=f"{statistics.median(busys) / 1e3:.3f}",
                            full_attn_ms=f"{cat.get('full_attn', 0) / 1e3:.3f}",
                            full_attn_share=f"{share.get('full_attn', 0):.3f}",
                            linear_attn_share=f"{share.get('linear_attn', 0):.3f}",
                            gemm_share=f"{share.get('gemm', 0):.3f}", kv_write_share=f"{share.get('kv_write', 0):.3f}",
                            other_share=f"{share.get('other', 0):.3f}", prefill_s=f"{tpre:.1f}"))
        print(f"TIME {name} {shape}: step {wall * 1e3:.3f} ms, GPU span {span_us / 1e3:.3f} ms, "
              f"full attention {cat.get('full_attn', 0) / 1e3:.3f} ms = {share.get('full_attn', 0):.1%} of span "
              f"(prefill {tpre:.0f} s)", flush=True)
        for c, v in sorted(cat.items(), key=lambda x: -x[1]):
            print(f"CATEGORY {name} {shape}: {v:9.1f} us/step  {share[c]:6.1%}  {c}", flush=True)
        for kn, (n, us) in sorted(agg.items(), key=lambda x: -x[1][1])[:20]:
            print(f"KERNEL {name} {shape}: {us / ns:9.1f} us/step  n {n / ns:5.1f}  {category(kn):11s} "
                  f"{pt.short(kn, 110)}", flush=True)
    tag = os.environ.get("SLURM_JOB_ID", "local")
    mtag = os.path.basename(model)
    for fn, data in ((f"vllm_kernels_{mtag}_{name}_{tag}.csv", rows), (f"vllm_summary_{mtag}_{name}_{tag}.csv", summary)):
        with open(os.path.join(out_dir, fn), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    print(f"WROTE {name}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("configs", nargs="?", default="fp8_default,fp8_fi_xqa")
    p.add_argument("--model", default="Qwen/Qwen3.5-27B-FP8")
    p.add_argument("--shapes", default="8x32768,32x16384,32x32768")
    p.add_argument("--max-model-len", type=int, default=33024)
    p.add_argument("--out", default="results/hd256")
    p.add_argument("--child", default=None)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.child:
        child(a.child, a.model, a.shapes.split(","), a.out, a.max_model_len)
        return
    try:
        import importlib.metadata as md
        print(f"versions: vllm {md.version('vllm')}, flashinfer-python {md.version('flashinfer-python')}", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"versions: unknown ({e})", flush=True)
    for name in a.configs.split(","):
        env = {k: v for k, v in os.environ.items() if not k.startswith("KV4_") or k == "KV4_COMMIT"}
        env.update(CONFIGS[name][1])
        env["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        r = subprocess.run([sys.executable, __file__, "--child", name, "--model", a.model, "--shapes", a.shapes,
                            "--max-model-len", str(a.max_model_len), "--out", a.out], env=env,
                           capture_output=True, text=True)
        keep = [l for l in r.stdout.splitlines() if l.split(" ")[0] in ("CFG", "TIME", "CATEGORY", "KERNEL", "WROTE")]
        print("\n".join(keep), flush=True)
        seen = set()
        for l in (r.stdout + r.stderr).splitlines():
            if any(t in l for t in ("decode_backend=", "Using AttentionBackend", "attention backend", "artifactory",
                                    "TRTLLM", "XQA", "block_size", "page size", "Traceback", "Error")):
                key = l.split("]", 1)[-1][:220]
                if key not in seen:
                    seen.add(key)
                    print("LOG", name, l[:300], flush=True)
        if r.returncode != 0:
            print(f"--- {name} FAILED (exit {r.returncode})\n" + "\n".join(r.stderr.splitlines()[-40:]), flush=True)


if __name__ == "__main__":
    main()

"""11-22: per-kernel breakdown of one prefill step, recipe (our plugin) vs vLLM FP8 KV on FlashInfer, in one job
(docs/prefill_smallbatch_profile.md, question 1). Llama-3.1-8B, real weights, in-process engine
(VLLM_ENABLE_V1_MULTIPROCESSING=0) so torch.profiler sees the GPU kernels. Cases, each a single engine step
(max_num_batched_tokens 32768, max_tokens 1):
  a  one 16,384-token prompt
  b  8 prompts of 4,096 tokens
  c  a 16,384-token prompt whose first 8,192 tokens are in the prefix cache (prefix caching on): a first generate of
     the 8K prefix alone fills the cache, the profiled second generate computes the other 8K against 8K cached
Fresh random prompts for every run, so (a) and (b) never hit the cache. Per case: 2 warm-up runs, 5 timed runs
(median wall time of llm.generate), 1 profiled run. Attention-path methods are wrapped in record_function ranges
("P:<Class>.<method>"); bench/profile_trace.py assigns each kernel to the innermost range around its launch.

    python bench/prefill_profile.py [configs] [--cases a,b,c] [--out results/profile_11-22]
configs: recipe (KV4 recipe env, ultraquant_4bit, block 64), fp8_fi_xqa (fp8 KV, FLASHINFER, VLLM_HAS_FLASHINFER_CUBIN=1)
"""
import argparse
import csv
import os
import statistics
import subprocess
import sys
import time

MODEL = "meta-llama/Llama-3.1-8B"
RECIPE = {"KV4_VLLM": "1", "KV4_FORMAT": "nvfp4", "KV4_KMEAN": "1", "KV4_SINKS": "1", "KV4_BOUNDARY": "0",
          "KV4_CALIB": "results/calib/Llama-3.1-8B.pt"}
CONFIGS = {"recipe": ("ultraquant_4bit", RECIPE),
           "recipe_k8": ("ultraquant_4bit", {**RECIPE, "KV4_K8": "1"}),
           "fp8_fi_xqa": ("fp8", {"KV4_VLLM": "0", "VLLM_HAS_FLASHINFER_CUBIN": "1"}),
           # 11-22 second job: the plugin's optional FP8 prefill (backend.py _flash_attn_varlen, KV4_PREFILL=fp8), and
           # a repeat of the FP8 baseline at the end of the job to see clock / power drift across the children
           "recipe_pfp8": ("ultraquant_4bit", {**RECIPE, "KV4_PREFILL": "fp8"}),
           "fp8_fi_xqa_rep": ("fp8", {"KV4_VLLM": "0", "VLLM_HAS_FLASHINFER_CUBIN": "1"})}
WRAP = {  # module, class, methods
    "recipe": [("vllm.v1.attention.backends.turboquant_attn", "TurboQuantAttentionImpl", ["forward", "do_kv_cache_update"]),
               ("kv4_vllm.backend", "KV4UltraQuantImpl", ["_prefill_attention", "_kv4_capture_sinks",
                                                          "_flash_attn_varlen", "_store_kv"]),
               ("vllm.v1.attention.backends.flash_attn", "FlashAttentionImpl", ["forward", "do_kv_cache_update"])],
    "fp8_fi_xqa": [("vllm.v1.attention.backends.flashinfer", "FlashInferImpl", ["forward", "do_kv_cache_update"])],
}
WRAP["recipe_k8"] = WRAP["recipe_pfp8"] = WRAP["recipe"]
WRAP["fp8_fi_xqa_rep"] = WRAP["fp8_fi_xqa"]


def gpu_state(tag):
    """SM clock, temperature and power, to separate clock drift from code differences (11-22: the same GEMM kernels
    ran 2-6% slower in one child than in the other, and drift by up to 14% within one prefill step)."""
    q = "clocks.sm,clocks.mem,temperature.gpu,power.draw,clocks_throttle_reasons.active"
    r = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"], capture_output=True, text=True)
    print(f"GPU {tag}: {r.stdout.strip()}", flush=True)


def wrap_methods(name):
    import importlib
    from torch.profiler import record_function
    for mod, cls, meths in WRAP[name]:
        c = getattr(importlib.import_module(mod), cls)
        for m in meths:
            f = getattr(c, m)
            label = f"P:{cls}.{m}"

            def w(*a, _f=f, _l=label, **k):
                with record_function(_l):
                    return _f(*a, **k)
            setattr(c, m, w)


def child(name, cases, out_dir):
    import torch
    from torch.profiler import ProfilerActivity, profile
    from vllm import LLM, SamplingParams
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import profile_trace as pt

    dt, _ = CONFIGS[name]
    kw = {"block_size": 64} if dt == "ultraquant_4bit" else {"attention_backend": "FLASHINFER"}
    wrap_methods(name)
    llm = LLM(MODEL, kv_cache_dtype=dt, max_model_len=20480, gpu_memory_utilization=0.85, enable_prefix_caching=True,
              max_num_batched_tokens=32768, **kw)
    cfg = llm.llm_engine.vllm_config
    sc = cfg.scheduler_config
    print(f"CFG {name}: max_num_batched_tokens {getattr(sc, 'max_num_batched_tokens', '?')} chunked "
          f"{getattr(sc, 'enable_chunked_prefill', '?')} async {getattr(sc, 'async_scheduling', '?')} cudagraph "
          f"{getattr(cfg.compilation_config, 'cudagraph_mode', '?')}", flush=True)
    sp = SamplingParams(max_tokens=1, temperature=0, ignore_eos=True)
    seed = [0]  # the same prompt sequence for every config

    def rand(n):
        seed[0] += 1
        g = torch.Generator().manual_seed(seed[0])
        return torch.randint(1000, 30000, (n,), generator=g).tolist()

    def make(case):
        """-> (warm prompts or None, measured prompts)"""
        if case == "a":
            return None, [rand(16384)]
        if case == "b":
            return None, [rand(4096) for _ in range(8)]
        if case == "c":
            p = rand(8192)
            return [p], [p + rand(8192)]
        raise ValueError(case)

    def gen(prompts):
        return llm.generate([{"prompt_token_ids": p} for p in prompts], sp, use_tqdm=False)

    rows, summary = [], []
    for case in cases:
        times, cached = [], []
        gpu_state(f"{name} {case} before")
        for it in range(7):
            warm, meas = make(case)
            if warm:
                gen(warm)
            torch.cuda.synchronize()
            t = time.perf_counter()
            outs = gen(meas)
            torch.cuda.synchronize()
            if it >= 2:
                times.append(time.perf_counter() - t)
                cached.append(sum(getattr(o, "num_cached_tokens", 0) or 0 for o in outs))
        warm, meas = make(case)
        if warm:
            gen(warm)
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            outs = gen(meas)
            torch.cuda.synchronize()
        gpu_state(f"{name} {case} after")
        nc =sum(getattr(o, "num_cached_tokens", 0) or 0 for o in outs)
        trace = os.path.join(out_dir, f"prefill_{name}_{case}_{os.environ.get('SLURM_JOB_ID', 'local')}_trace.json")
        prof.export_chrome_trace(trace)
        ks = pt.attribute(pt.load(trace))
        os.system(f"gzip -f {trace}")
        busy, span, _ = pt.gaps(ks)
        agg = {}
        for k in ks:
            key = (k["region"], pt.kernel_category(k["name"]), pt.short(k["name"], 160))
            a = agg.setdefault(key, [0.0, 0])
            a[0] += k["dur"]
            a[1] += 1
        for (reg, cat, kn), (us, n) in sorted(agg.items(), key=lambda x: -x[1][0]):
            rows.append(dict(config=name, case=case, region=reg, category=cat, kernel=kn, count=n,
                             total_us=f"{us:.1f}"))
        wall = statistics.median(times)
        summary.append(dict(config=name, case=case, wall_ms_median=f"{wall * 1e3:.2f}",
                            wall_ms_min=f"{min(times) * 1e3:.2f}", gpu_busy_ms=f"{busy / 1e3:.2f}",
                            gpu_span_ms=f"{span / 1e3:.2f}", cached_tokens_timed=cached[-1], cached_tokens_prof=nc,
                            n_kernels=len(ks)))
        print(f"TIME {name} {case}: wall median {wall * 1e3:.2f} ms (min {min(times) * 1e3:.2f}, runs "
              f"{' '.join(f'{x * 1e3:.1f}' for x in times)}), profiled GPU busy {busy / 1e3:.2f} ms span "
              f"{span / 1e3:.2f} ms, cached tokens {cached[-1]} / {nc}", flush=True)
        by_reg = {}
        for k in ks:
            by_reg[k["region"]] = by_reg.get(k["region"], 0.0) + k["dur"]
        for reg, us in sorted(by_reg.items(), key=lambda x: -x[1]):
            print(f"REGION {name} {case}: {us / 1e3:9.3f} ms  {reg}", flush=True)
        by_cat = {}
        for k in ks:
            c = pt.kernel_category(k["name"])
            by_cat[c] = by_cat.get(c, 0.0) + k["dur"]
        for c, us in sorted(by_cat.items(), key=lambda x: -x[1]):
            print(f"CATEGORY {name} {case}: {us / 1e3:9.3f} ms  {c}", flush=True)
    tag = os.environ.get("SLURM_JOB_ID", "local")
    for fn, data in ((f"prefill_kernels_{name}_{tag}.csv", rows), (f"prefill_summary_{name}_{tag}.csv", summary)):
        with open(os.path.join(out_dir, fn), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    print(f"WROTE {name}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("configs", nargs="?", default="recipe,fp8_fi_xqa")
    p.add_argument("--cases", default="a,b,c")
    p.add_argument("--out", default="results/profile_11-22")
    p.add_argument("--child", default=None)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.child:
        child(a.child, a.cases.split(","), a.out)
        return
    for name in a.configs.split(","):
        env = {k: v for k, v in os.environ.items() if not k.startswith("KV4_") or k == "KV4_COMMIT"}
        env.update(CONFIGS[name][1])
        env["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        r = subprocess.run([sys.executable, __file__, "--child", name, "--cases", a.cases, "--out", a.out], env=env,
                           capture_output=True, text=True)
        keep = [l for l in r.stdout.splitlines()
                if l.split(" ")[0] in ("CFG", "GPU", "TIME", "REGION", "CATEGORY", "WROTE")]
        print("\n".join(keep), flush=True)
        seen = set()
        for l in (r.stdout + r.stderr).splitlines():  # resolved kernels (FlashInfer XQA vs native; kv4 recipe)
            if any(t in l for t in ("decode_backend=", "artifactory", "TRTLLM", "kv4-hopper:", "Using AttentionBackend",
                                    "attention backend", "Traceback", "Error")):
                key = l.split("]", 1)[-1][:220]
                if key not in seen:
                    seen.add(key)
                    print("LOG", name, l[:300], flush=True)
        if r.returncode != 0:
            print(f"--- {name} FAILED (exit {r.returncode})\n" + "\n".join(r.stderr.splitlines()[-40:]), flush=True)


if __name__ == "__main__":
    main()

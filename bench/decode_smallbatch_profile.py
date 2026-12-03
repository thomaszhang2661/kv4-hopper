"""11-22: small-batch decode steps inside vLLM, per kernel and with timeline gaps (docs/prefill_smallbatch_profile.md,
question 2). Llama-3.1-8B, in-process engine, driven step by step through llm.llm_engine (add_request / step,
async scheduling off so each step() returns after its own forward): prefill until every request has 2 output tokens
(so no prefill chunk mixes into what follows), 4 warm-up decode steps, 24 timed steps (wall time per step()), then 8
steps under torch.profiler, each inside record_function("P:step"). From the trace (bench/profile_trace.py): per step
the GPU span (first kernel start to last kernel end), busy time (sum of kernel durations) and idle gaps, and per
kernel name the calls per step, mean duration and mean idle time before it.

The split count the plugin chooses is recorded by wrapping decode_fp4_paged (called in Python only while vLLM captures
or runs eagerly; replays of the captured CUDA graph do not call Python).

    python bench/decode_smallbatch_profile.py [configs] [--shapes 1x16384,1x65536,4x32768]
configs: recipe, recipe_s32 (KV4_MAX_SPLITS=32), recipe_s64, fp8_fi_xqa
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
           "recipe_s32": ("ultraquant_4bit", {**RECIPE, "KV4_MAX_SPLITS": "32"}),
           "recipe_s64": ("ultraquant_4bit", {**RECIPE, "KV4_MAX_SPLITS": "64"}),
           "fp8_fi_xqa": ("fp8", {"KV4_VLLM": "0", "VLLM_HAS_FLASHINFER_CUBIN": "1"}),
           # 11-23 (docs/c2_log.md): C1 (K on FP8 tensor cores) and C2 (also P V), the recipe otherwise
           "k8": ("ultraquant_4bit", {**RECIPE, "KV4_K8": "1"}),
           "c2": ("ultraquant_4bit", {**RECIPE, "KV4_K8": "2"})}
# 11-23: KV4_PROF_MODE=nsys (run the child under `nsys profile --capture-range=cudaProfilerApi`): the PROF steps are
# bracketed by cudaProfilerStart / Stop and NVTX ranges "P:step" instead of torch.profiler (both use CUPTI); no trace
# analysis in that mode (nsys stats does it). Use one shape per run.
NSYS = os.environ.get("KV4_PROF_MODE") == "nsys"
WARM, TIMED, PROF = 4, 24, 8


def child(name, shapes, out_dir):
    import torch
    from torch.profiler import ProfilerActivity, profile, record_function
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import profile_trace as pt

    dt, _ = CONFIGS[name]
    seen = set()
    if dt == "ultraquant_4bit":
        from kv4_hopper.cuda import decode_fp4 as df
        real = df.ext()

        class Proxy:
            def __getattr__(self, n):
                return getattr(real, n)

            def decode_fp4_paged(self, pages, bt, sl, qh, *rest):
                seen.add((int(qh.shape[0]), int(rest[4])))  # rest = 4 decode args, splits, mx, diag, gqa
                return real.decode_fp4_paged(pages, bt, sl, qh, *rest)
        df._EXT = Proxy()

    from vllm import LLM, SamplingParams
    from vllm.sampling_params import RequestOutputKind
    kw ={"block_size": 64} if dt == "ultraquant_4bit" else {"attention_backend": "FLASHINFER"}
    llm = LLM(MODEL, kv_cache_dtype=dt, max_model_len=66560, gpu_memory_utilization=0.90, enable_prefix_caching=False,
              async_scheduling=False, **kw)
    eng = llm.llm_engine
    cfg = eng.vllm_config.compilation_config
    print(f"CFG {name}: cudagraph {cfg.cudagraph_mode} sizes {(cfg.cudagraph_capture_sizes or [])[:8]}", flush=True)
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

        nprefill = 0
        while min(ntok.values()) < 2:
            step()
            nprefill += 1
        for _ in range(WARM):
            step()
        times = []
        for _ in range(TIMED):
            torch.cuda.synchronize()
            t = time.perf_counter()
            step()
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t)
        if NSYS:
            torch.cuda.synchronize()
            torch.cuda.profiler.start()
            for _ in range(PROF):
                torch.cuda.nvtx.range_push("P:step")
                step()
                torch.cuda.synchronize()
                torch.cuda.nvtx.range_pop()
            torch.cuda.profiler.stop()
            while eng.has_unfinished_requests():
                step()
            print(f"TIME {name} {shape}: step {statistics.median(times) * 1e3:.3f} ms (min {min(times) * 1e3:.3f}); "
                  f"{PROF} steps captured for nsys", flush=True)
            continue
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for _ in range(PROF):
                with record_function("P:step"):
                    step()
                    torch.cuda.synchronize()
        while eng.has_unfinished_requests():
            step()
        trace = os.path.join(out_dir, f"decode_{name}_{shape}_{os.environ.get('SLURM_JOB_ID', 'local')}_trace.json")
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
        spans, busys = [], []
        agg = {}
        for sk in per:
            sk.sort(key=lambda k: k["ts"])
            busy, span, pre = pt.gaps(sk)
            spans.append(span)
            busys.append(busy)
            for k, gp in zip(sk, pre):
                a = agg.setdefault(pt.short(k["name"], 160), [0, 0.0, 0.0])
                a[0] += 1
                a[1] += k["dur"]
                a[2] += gp
        ns = len(per)
        for kn, (n, us, gp) in sorted(agg.items(), key=lambda x: -x[1][1]):
            rows.append(dict(config=name, shape=shape, category=pt.kernel_category(kn), kernel=kn,
                             calls_per_step=f"{n / ns:.2f}", mean_us=f"{us / n:.2f}", us_per_step=f"{us / ns:.1f}",
                             mean_gap_before_us=f"{gp / n:.2f}"))
        cat = {}
        for kn, (n, us, gp) in agg.items():
            c = pt.kernel_category(kn)
            x = cat.setdefault(c, [0.0, 0.0, 0])
            x[0] += us / ns
            x[1] += gp / ns
            x[2] += n / ns
        wall = statistics.median(times)
        sm = ";".join(f"B{b}:s{s}" for b, s in sorted(seen))
        summary.append(dict(config=name, shape=shape, step_ms_median=f"{wall * 1e3:.3f}",
                            step_ms_min=f"{min(times) * 1e3:.3f}", gpu_span_ms=f"{statistics.median(spans) / 1e3:.3f}",
                            gpu_busy_ms=f"{statistics.median(busys) / 1e3:.3f}",
                            gpu_idle_ms=f"{statistics.median([s - b for s, b in zip(spans, busys)]) / 1e3:.3f}",
                            prefill_steps=nprefill, splits_seen=sm))
        print(f"TIME {name} {shape}: step {wall * 1e3:.3f} ms (min {min(times) * 1e3:.3f}), GPU span "
              f"{statistics.median(spans) / 1e3:.3f} busy {statistics.median(busys) / 1e3:.3f} ms per step; "
              f"prefill steps {nprefill}; splits seen {sm}", flush=True)
        for c, (us, gp, n) in sorted(cat.items(), key=lambda x: -x[1][0]):
            print(f"CATEGORY {name} {shape}: {us:9.1f} us/step  calls {n:6.1f}  idle-before {gp:7.1f} us  {c}",
                  flush=True)
        for kn, (n, us, gp) in sorted(agg.items(), key=lambda x: -x[1][1])[:16]:
            print(f"KERNEL {name} {shape}: {us / ns:9.1f} us/step  n {n / ns:5.1f}  mean {us / n:7.2f} us  "
                  f"gap-before {gp / n:6.2f} us  {pt.short(kn, 100)}", flush=True)
    tag = os.environ.get("SLURM_JOB_ID", "local")
    if NSYS:
        return
    for fn, data in ((f"decode_kernels_{name}_{tag}.csv", rows), (f"decode_summary_{name}_{tag}.csv", summary)):
        with open(os.path.join(out_dir, fn), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    print(f"WROTE {name}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("configs", nargs="?", default="recipe,recipe_s32,fp8_fi_xqa")
    p.add_argument("--shapes", default="1x16384,1x65536,4x32768")
    p.add_argument("--out", default="results/profile_11-22")
    p.add_argument("--child", default=None)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.child:
        child(a.child, a.shapes.split(","), a.out)
        return
    for name in a.configs.split(","):
        env = {k: v for k, v in os.environ.items() if not k.startswith("KV4_") or k == "KV4_COMMIT"}
        env.update(CONFIGS[name][1])
        env["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        r = subprocess.run([sys.executable, __file__, "--child", name, "--shapes", a.shapes, "--out", a.out], env=env,
                           capture_output=True, text=True)
        keep = [l for l in r.stdout.splitlines() if l.split(" ")[0] in ("CFG", "TIME", "CATEGORY", "KERNEL", "WROTE")]
        print("\n".join(keep), flush=True)
        seen = set()
        for l in (r.stdout + r.stderr).splitlines():
            if any(t in l for t in ("decode_backend=", "artifactory", "TRTLLM", "kv4-hopper:", "Traceback", "Error")):
                key = l.split("]", 1)[-1][:220]
                if key not in seen:
                    seen.add(key)
                    print("LOG", name, l[:300], flush=True)
        if r.returncode != 0:
            print(f"--- {name} FAILED (exit {r.returncode})\n" + "\n".join(r.stderr.splitlines()[-40:]), flush=True)


if __name__ == "__main__":
    main()

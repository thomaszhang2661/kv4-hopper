"""11-22: helpers for docs/prefill_smallbatch_profile.md: attribute GPU kernels of a torch.profiler chrome trace to
the record_function ranges ("P:..." labels) that launched them, and measure timeline gaps.

A kernel's launch (cudaLaunchKernel / cudaGraphLaunch / ..., matched by the trace's correlation id) is placed inside
the CPU-side ranges of the same thread; the innermost "P:" range that contains the launch is the kernel's region.
Kernels launched outside any "P:" range get region "-" (for vLLM: everything that is not attention).
"""
import gzip
import json
import re
from collections import defaultdict


def load(path):
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt") as f:
        return json.load(f)["traceEvents"]


def kernel_category(name):
    n = name.lower()
    for key, cat in (("store_fp4", "kv4_store"), ("dequant_fp4", "kv4_dequant"), ("decode_nvfp4", "kv4_decode"),
                     ("decode_k8", "kv4_decode"), ("merge_sink_pool", "kv4_merge_sink"), ("merge_kernel", "kv4_merge"),
                     ("prep_q_rot", "kv4_prep_q"), ("reshape_and_cache", "cache_write"),
                     ("kernel_mha", "decode_attn"), ("xqa", "decode_attn"), ("batchdecode", "decode_attn"),
                     ("flash_fwd", "prefill_attn"), ("flashattn", "prefill_attn"), ("fmha", "prefill_attn"),
                     ("batchprefill", "prefill_attn"), ("prefillwith", "prefill_attn"),
                     ("fp8_quant", "q_quant"), ("scaled_fp8", "q_quant"),
                     ("gemm", "gemm"), ("nvjet", "gemm"), ("cutlass", "gemm"), ("xmma", "gemm"), ("sm90_", "gemm"),
                     ("memcpy", "copy"), ("copy", "copy"), ("memset", "fill"), ("fill", "fill"),
                     ("elementwise", "elementwise"), ("index", "index"), ("reduce", "reduce")):
        if key in n:
            return cat
    if n.startswith("triton_"):
        return "inductor"
    return "other"


def kernels(events):
    """Device work (kernels, memcpy, memset) as dicts name, ts, dur (us), corr."""
    out = []
    for e in events:
        if e.get("ph") != "X":
            continue
        c = e.get("cat", "")
        if c in ("kernel", "gpu_memcpy", "gpu_memset"):
            out.append(dict(name=e["name"], ts=float(e["ts"]), dur=float(e.get("dur", 0)),
                            corr=e.get("args", {}).get("correlation"), cat=c))
    out.sort(key=lambda k: k["ts"])
    return out


def attribute(events, prefix="P:"):
    """Each device event gets 'region' (innermost prefix range around its launch, or '-'), 'regions' (all enclosing
    prefix ranges, outermost first) and 'launch_ts'."""
    runtime = {}
    ranges = defaultdict(list)  # tid -> [(ts, end, name)]
    for e in events:
        if e.get("ph") != "X":
            continue
        c = e.get("cat", "")
        if c in ("cuda_runtime", "cuda_driver"):
            corr = e.get("args", {}).get("correlation")
            if corr is not None:
                runtime[corr] = (float(e["ts"]), e.get("tid"))
        elif c == "user_annotation" and e["name"].startswith(prefix):
            ranges[e.get("tid")].append((float(e["ts"]), float(e["ts"]) + float(e.get("dur", 0)), e["name"]))
    for t in ranges:
        ranges[t].sort()
    ks = kernels(events)
    for k in ks:
        r = runtime.get(k["corr"])
        k["launch_ts"] = r[0] if r else None
        enc = []
        if r:
            for (a, b, nm) in ranges.get(r[1], []):
                if a > r[0]:
                    break
                if a <= r[0] <= b:
                    enc.append((a, nm))
        enc.sort()
        k["regions"] = [nm for _, nm in enc]
        k["region"] = enc[-1][1] if enc else "-"
    return ks


def step_ranges(events, label):
    """CPU ranges named `label` (one per profiled engine step), sorted."""
    return sorted((float(e["ts"]), float(e["ts"]) + float(e.get("dur", 0))) for e in events
                  if e.get("ph") == "X" and e.get("cat") == "user_annotation" and e["name"] == label)


def gaps(ks):
    """For a time-sorted list of device events: busy (sum of durations), span (first start to last end), and per
    event the idle time before it (0 for the first)."""
    if not ks:
        return 0.0, 0.0, []
    busy = sum(k["dur"] for k in ks)
    span = ks[-1]["ts"] + ks[-1]["dur"] - ks[0]["ts"]
    pre = [0.0] + [max(0.0, ks[i]["ts"] - (ks[i - 1]["ts"] + ks[i - 1]["dur"])) for i in range(1, len(ks))]
    return busy, span, pre


def short(name, n=90):
    s = re.sub(r"\s+", " ", name)
    return s if len(s) <= n else s[: n - 3] + "..."

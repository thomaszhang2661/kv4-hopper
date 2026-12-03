"""`kv4-bench`: the paper's kernel comparison (Table tab:fa4) on this GPU, from the installed package.

At the paper's 11 decode shapes (batch x context; Llama-3.1-8B heads: 32 query, 8 KV, head dimension 128) it times

  kv4 nvfp4   the plugin's paged NVFP4 decode + split merge, called as kv4_vllm.backend calls it in vLLM: pages
              written by the plugin's own store (StoreNVFP4, Hadamard K, 64-token pages of 9216 bytes in shuffled
              order), q prepared by merge.prep_q_rot, then decode_fp4_paged + merge (the plain split merge, without
              the recipe's BF16-sink merge, as the paper's table). Best split per shape over 1..64 (as the paper), and
              the split the plugin's default rule picks ("rule");
  xqa fp8     FlashInfer's xqa_batch_decode_with_kv_cache (TensorRT-LLM XQA, vLLM's SM90 FP8 decode): HND FP8 E4M3
              pages, BF16 query, bmm1_scale = 1/sqrt(128), bmm2_scale = 1, best of pages 16/32/64/128, in two
              columns: enable_pdl left at FlashInfer's default (on for SM90, how vLLM and the paper call it) and
              enable_pdl=False (one column if the installed FlashInfer has no such argument);
  fa2 fp8 / fa2 nvfp4   FlashInfer's BatchDecodeWithPagedKVCacheWrapper(backend="fa2") (CUDA-graph wrapper, HND,
              BF16 query and output; NVFP4 with kv_cache_sf block scales), best of pages 16/64 and use_tensor_cores
              False/True (configurations that fail are recorded and skipped);
  fa4 fp8     FlashAttention-4's native FP8 through vllm.vllm_flash_attn.flash_attn_varlen_func(fa_version=4), only
              if the installed vLLM carries it (flash-attention PR #206, unmerged); otherwise skipped with a note.

Before timing, every configuration is run once and its output compared with an FP32 attention reference on a slice
of the batch (the first and the last sequence): against the values the kernel reads (exact reference; for kv4 the
pages decoded back by the plugin's dequant), and against the unquantized BF16 K / V where the format comes from them.
A kv4 error above 5e-3 (max abs error / max |reference|) or a non-finite output stops the run with exit status 1.

Output: a table (ms per call, % of peak HBM bandwidth from the bytes each format stores, and best FP8 / kv4 ratios)
and a CSV whose leading '#' lines record the GPU, driver, CUDA, torch, FlashInfer, vLLM and kv4-hopper versions, the
timing mode and the command line (read it with pandas.read_csv(path, comment="#")).
"""
from __future__ import annotations

import argparse
import csv
import datetime
import inspect
import math
import os
import shlex
import subprocess
import sys

HQ, HKV, D = 32, 8, 128
G = HQ // HKV
SM = 1 / math.sqrt(D)
PAGE = 64                                  # the plugin's page (block) size in tokens
SHAPES = "1x16384,1x65536,1x131072,4x32768,8x65536,16x32768,16x131072,32x4096,32x16384,64x16384,128x16384"
SPLITS = (1, 2, 4, 8, 16, 32, 64)
XQA_PAGES = (16, 32, 64, 128)
FA2_PAGES = (16, 64)
FA4_PAGES = (16, 32, 64, 128)
FA4_SPLITS = (0, 1, 2, 4, 8, 16, 32)       # 0 = FA4's own heuristic
WARMUP = 5
B2B_CALLS = 10                             # calls per graph in back-to-back mode
FLUSH_BYTES = 256 * 2**20                  # > the L2 of any Hopper part
TOL_OURS = 5e-3                            # kv4 vs its exact reference: max abs err / max |ref|
TOL_BASELINE = 0.1                         # baselines: a warning only (a layout bug gives O(1) errors)
# bytes stored per token and KV head (K and V together) at head dimension 128
BYTES = {"kv4_nvfp4": 144, "xqa_fp8": 256, "xqa_fp8_nopdl": 256, "fa2_fp8": 256, "fa2_nvfp4": 144, "fa4_fp8": 256}
FP8_IMPLS = ("xqa_fp8", "fa2_fp8", "fa4_fp8")
FIELDS = ["gpu", "timing", "batch", "ctx", "impl", "config", "role", "ms", "gbs", "peak_frac", "max_rel_err",
          "err_vs_bf16", "ratio", "note"]
# HBM peak (GB/s, spec sheets); first match wins ("GH200" before "H200", "H200" before "H20")
PEAKS = (("GH200", float("nan")), ("H200", 4800.0), ("H100 NVL", 3900.0), ("H100 PCIe", 2000.0), ("H100", 3350.0),
         ("H800", 3350.0), ("H20", 4000.0))

TIMING_HELP = {
    "paper": "each call captured in a CUDA graph of one call; before every replay a 256 MB write flushes L2; CUDA "
             "events around the replay; median of --reps replays after 5 warm-ups (the paper's timer: "
             "bench/bench_decode.py timeit applied to a 1-call graph, as bench/fa4_fp8_bench.py time_both). A call "
             "never follows another call of the same kernel, so XQA's programmatic dependent launch (PDL) has "
             "nothing to overlap and its two columns agree (0.990-1.006 in our runs).",
    "back-to-back": f"a CUDA graph of {B2B_CALLS} copies of the same call, replayed with no L2 flush; ms = replay "
                    f"time / {B2B_CALLS}, median of --reps replays after 5 warm-ups (like FlashInfer's "
                    "bench_gpu_time(use_cuda_graph=True)). Consecutive XQA calls overlap through PDL (FlashInfer's "
                    "SM90 default), which made XQA 9-20% slower than with enable_pdl=False at 8x64K, 16x32K, 16x128K, 32x4K and "
                    "32x16K in our H200 runs (32x16K varies between runs; 3-4% at batch 1-4). A cache smaller than L2 (e.g. 1x16K) stays partly in L2 between calls, so "
                    "those times are optimistic for every kernel.",
}


# ---- timers ----------------------------------------------------------------------------------------------------------

def graphed(fn, n=1):
    """Capture n back-to-back calls of fn into a CUDA graph (3 warm-up calls on a side stream first)."""
    import torch
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(n):
            fn()
    torch.cuda.synchronize()
    return g


class Timer:
    """ms per call of fn under the chosen timing mode (see TIMING_HELP)."""

    def __init__(self, mode, reps):
        import torch
        self.mode, self.reps = mode, reps
        self.flush = torch.zeros(FLUSH_BYTES, dtype=torch.int8, device="cuda") if mode == "paper" else None

    def _events(self, replay, flush, div):
        import torch
        for _ in range(WARMUP):
            replay()
        times = []
        for _ in range(self.reps):
            if flush is not None:
                flush.zero_()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            replay()
            b.record()
            torch.cuda.synchronize()
            times.append(a.elapsed_time(b) / div)
        return sorted(times)[len(times) // 2]  # the paper's median (upper middle for an even count)

    def __call__(self, fn):
        if self.mode == "paper":
            g = graphed(fn, 1)
            try:
                return self._events(g.replay, self.flush, 1)
            finally:
                del g
        g = graphed(fn, B2B_CALLS)
        try:
            return self._events(g.replay, None, B2B_CALLS)
        finally:
            del g


# ---- references ------------------------------------------------------------------------------------------------------

def attn_ref(qg, k, v, scale):
    """FP32 decode attention for one sequence: qg (HKV, G, D), k / v (HKV, S, D) -> (HKV, G, D)."""
    import torch
    p = torch.softmax(torch.einsum("hgd,hsd->hgs", qg.float(), k.float()) * scale, dim=-1)
    return torch.einsum("hgs,hsd->hgd", p, v.float())


def rel_err(out, ref):
    """max |out - ref| / max |ref|; inf if out has a non-finite value."""
    import torch
    out = out.float()
    if not bool(torch.isfinite(out).all()):
        return float("inf")
    return ((out - ref).abs().max() / ref.abs().max().clamp(min=1e-30)).item()


def seq_out(out, b, i):
    """Row i of a (B, HQ, D) output as (HKV, G, D) (query head h = kv head * G + g, as vLLM and every kernel here)."""
    return out.reshape(b, HKV, G, D)[i]


E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def dequant_fi_nvfp4(data, sf, gscale):
    """FlashInfer NVFP4 cache: (.., D/2) uint8 (low nibble = even element) + (.., D/16) E4M3 scales -> (.., D) fp32."""
    import torch
    codes = torch.stack([data & 0xF, data >> 4], -1).flatten(-2).long()
    grid = torch.tensor(E2M1, device=data.device)
    vals = torch.where(codes >= 8, -grid[codes & 7], grid[codes & 7])
    return vals * sf.float().repeat_interleave(16, -1) * gscale


# ---- layouts ---------------------------------------------------------------------------------------------------------

def paged_hnd(x, b, s, page):
    """(B, HKV, S, D) -> (pages, HKV, page, D), the pages of one request contiguous (XQA / FA2 HND layout)."""
    return x.reshape(b, HKV, s // page, page, D).permute(0, 2, 1, 3, 4).reshape(-1, HKV, page, D).contiguous()


def paged_nhd(x, b, s, page):
    """(B, HKV, S, D) -> (pages, page, HKV, D): vLLM's FlashAttention cache layout."""
    return x.reshape(b, HKV, s // page, page, D).permute(0, 2, 3, 1, 4).reshape(-1, page, HKV, D).contiguous()


def inputs(b, s):
    """The paper's tensors (bench/fa4_fp8_bench.py inputs: seed 0, q fp32, K / V bf16 (B, HKV, S, D))."""
    import torch
    torch.manual_seed(0)
    q = torch.randn(b, HQ, D, device="cuda")
    k = torch.randn(b, HKV, s, D, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    return q, k, v


# ---- the plugin's split rule -----------------------------------------------------------------------------------------

def plugin_rule():
    """-> (fn(b) -> splits, description). The rule of kv4_vllm.backend._decode_attention for the default recipe
    (NVFP4, BF16 sinks, v2 sink merge): splits = max(1, min(cap, CTAS // (B * H_kv))), cap = the B = 1 cap with the
    v2 merge at B = 1, else KV4_MAX_SPLITS. Read from kv4_vllm.backend when it imports (environment overrides apply)."""
    try:
        from kv4_vllm import backend as bk
        cap, cap_b1, ctas, v2 = bk._MAX_SPLITS, bk._MAX_SPLITS_B1, bk._SPLIT_CTAS, bk._MERGE_V2
        src = "kv4_vllm.backend"
    except Exception as e:  # noqa: BLE001 - replicate the module's defaults
        cap = int(os.environ.get("KV4_MAX_SPLITS", "16"))
        v2 = os.environ.get("KV4_MERGE", "v2") != "v1"
        cap_b1 = int(os.environ.get("KV4_MAX_SPLITS_B1") or os.environ.get("KV4_MAX_SPLITS") or ("33" if v2 else "16"))
        ctas = int(os.environ.get("KV4_SPLIT_CTAS", str(2 * 132)))
        src = f"replicated (kv4_vllm.backend did not import: {type(e).__name__}: {str(e).splitlines()[0][:120]})"

    def rule(b):
        c = cap_b1 if (b == 1 and v2) else cap
        return max(1, min(c, ctas // max(1, b * HKV)))
    return rule, f"max(1, min(cap, {ctas} // (B * {HKV}))), cap {cap_b1} at B = 1 (sinks + v2 merge), else {cap}; {src}"


# ---- environment -----------------------------------------------------------------------------------------------------

def _version(dist):
    import importlib.metadata as md
    try:
        return md.version(dist)
    except Exception:  # noqa: BLE001
        return "not installed"


def _driver():
    """(driver version, CUDA version the driver supports)."""
    try:
        import pynvml
        pynvml.nvmlInit()
        drv = pynvml.nvmlSystemGetDriverVersion()
        cu = pynvml.nvmlSystemGetCudaDriverVersion()
        drv = drv.decode() if isinstance(drv, bytes) else str(drv)
        return drv, f"{cu // 1000}.{cu % 1000 // 10}"
    except Exception:  # noqa: BLE001
        pass
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30).stdout.split("\n")[0].strip()
        return out or "unknown", "unknown"
    except Exception:  # noqa: BLE001
        return "unknown", "unknown"


def environment(args, peak, fa4_note, xqa_pdl, rule_desc):
    import torch
    import kv4_hopper
    from kv4_hopper.cuda import _build
    props = torch.cuda.get_device_properties(0)
    drv, cu_drv = _driver()
    try:
        import flashinfer
        fi = getattr(flashinfer, "__version__", _version("flashinfer-python"))
    except Exception as e:  # noqa: BLE001
        fi = f"not importable ({type(e).__name__})"
    try:
        kern = "prebuilt (wheel)" if _build.prebuilt("decode_fp4") is not None else "JIT (built from the shipped .cu)"
    except Exception as e:  # noqa: BLE001
        kern = f"unknown ({type(e).__name__})"
    return {
        "tool": "kv4-bench (kv4_vllm/bench.py)",
        "date_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "command": " ".join(shlex.quote(x) for x in [os.path.basename(sys.argv[0]) or "kv4-bench", *sys.argv[1:]]),
        "timing": args.timing,
        "timing_detail": TIMING_HELP[args.timing],
        "reps": args.reps, "warmup": WARMUP, "b2b_calls": B2B_CALLS if args.timing == "back-to-back" else "",
        "gpu": torch.cuda.get_device_name(0),
        "gpu_capability": "%d.%d" % torch.cuda.get_device_capability(0),
        "sm_count": props.multi_processor_count,
        "gpu_memory_gb": round(props.total_memory / 2**30, 1),
        "peak_gbs": peak,
        "driver": drv, "driver_cuda": cu_drv,
        "cuda_runtime": torch.version.cuda,
        "torch": torch.__version__,
        "flashinfer": fi,
        "vllm": _version("vllm"),
        "kv4_hopper": _version("kv4-hopper"),
        "kv4_hopper_path": os.path.dirname(kv4_hopper.__file__ or ""),
        "kv4_kernels": kern,
        "kv4_commit": os.environ.get("KV4_COMMIT", ""),
        "xqa_enable_pdl_kwarg": {True: "present", False: "absent", None: "unknown"}[xqa_pdl],
        "fa4": fa4_note,
        "plugin_split_rule": rule_desc,
        "shapes": args.shapes,
        "heads": f"{HQ} query, {HKV} kv, head dim {D}",
        "bytes_per_token_and_kv_head": "kv4 nvfp4 144, fa2 nvfp4 144, fp8 256",
    }


# ---- results ---------------------------------------------------------------------------------------------------------

class Results:
    def __init__(self, path, meta, gpu, timing, peak):
        self.path, self.meta, self.gpu, self.timing, self.peak = path, meta, gpu, timing, peak
        self.rows = []

    def add(self, b, s, impl, config, role, ms=float("nan"), err=None, err16=None, ratio=None, note=""):
        nbytes = b * HKV * s * BYTES.get(impl, 0)
        ok = ms == ms and ms > 0 and nbytes
        gbs = nbytes / ms / 1e6 if ok else float("nan")
        f = lambda x, p: "" if x is None else (f"{x:.{p}e}" if isinstance(x, float) else str(x))  # noqa: E731
        self.rows.append(dict(gpu=self.gpu, timing=self.timing, batch=b, ctx=s, impl=impl, config=config, role=role,
                              ms=f"{ms:.4f}" if ms == ms else "nan", gbs=f"{gbs:.0f}" if gbs == gbs else "",
                              peak_frac=f"{gbs / self.peak:.3f}" if gbs == gbs and self.peak == self.peak else "",
                              max_rel_err=f(err, 2), err_vs_bf16=f(err16, 2),
                              ratio=f"{ratio:.3f}" if ratio is not None and ratio == ratio else "",
                              note=note.replace("#", "").replace("\n", " ")))  # '#' starts a comment line

    def write(self):
        d = os.path.dirname(os.path.abspath(self.path))
        os.makedirs(d, exist_ok=True)
        with open(self.path, "w", newline="") as fh:
            for k, v in self.meta.items():
                fh.write(f"# {k}: {str(v).replace(chr(10), ' ')}\n")
            w = csv.DictWriter(fh, fieldnames=FIELDS, lineterminator="\n")
            w.writeheader()
            w.writerows(self.rows)


class BenchError(RuntimeError):
    """kv4's own path failed (wrong output or an exception): the run stops with exit status 1."""


# ---- implementations -------------------------------------------------------------------------------------------------

def kv4_nvfp4(R, timer, b, s, q, k, v, idx, ref16, rule):
    """The plugin's path: StoreNVFP4 pages, prep_q_rot, decode_fp4_paged + merge. Returns {split: ms}."""
    import torch
    from kv4_hopper.cuda import decode_fp4 as df
    from kv4_hopper.cuda import merge as mg
    from kv4_hopper.cuda.store_fp4 import StoreNVFP4
    amax = lambda x: max(float(t.abs().amax()) for t in x)  # noqa: E731  (per sequence: no full-size temporary)
    ts_k, ts_v = amax(k) / (6 * 448), amax(v) / (6 * 448)   # the calibration's rule, on this data
    st = StoreNVFP4("cuda", ts_k, ts_v, rot_k=True)
    npg = s // PAGE
    total = b * npg
    gen = torch.Generator().manual_seed(0)
    phys = torch.randperm(total + 7, generator=gen)[:total]  # shuffled pages, a few unused (as pack_pages)
    bt = phys.view(b, npg).to(device="cuda", dtype=torch.int32).contiguous()
    pages = torch.zeros(total + 7, HKV, StoreNVFP4.PAGE_BYTES, dtype=torch.uint8, device="cuda")
    tok = torch.arange(s, device="cuda")
    for i in range(b):  # one prefill per sequence, as vLLM writes a sequence's tokens
        slots = bt[i].long()[tok // PAGE] * PAGE + tok % PAGE
        st(k[i].transpose(0, 1).contiguous(), v[i].transpose(0, 1).contiguous(), slots, pages)
    sl = torch.full((b,), s, dtype=torch.int32, device="cuda")
    qb = q.to(torch.bfloat16)
    qh = mg.prep_q_rot(qb, HKV, True)                         # the plugin's q prep (rotation, fp16, padding)
    smul, omul, nbk, nbv = st.decode_args(SM)
    if os.environ.get("KV4_BENCH_FAULT") == "scale":          # test hook: a wrong output scale must be caught
        omul *= 1.5
    ef, em = df.ext(), mg.ext()

    def call_for(sp, pages=pages, bt=bt, qh=qh):  # bound here: `del`ed after the timing
        def call():
            o, ml = ef.decode_fp4_paged(pages, bt, sl, qh, smul, omul, nbk, nbv, sp, False, 0, G)
            return em.merge(o, ml)
        return call

    # exact reference: the pages decoded back (K in the rotated basis, V; code x E4M3 scale, exact in bf16), the
    # fp16 rotated q the kernel reads, the tensor scales applied in fp32
    refx = {}
    for i in idx:
        kr, vr = st.dequant_raw(pages, bt[i], s)              # (S, HKV, D) bf16
        refx[i] = attn_ref(qh[i, :, :G], kr.transpose(0, 1), vr.transpose(0, 1), SM * ts_k) * ts_v
        del kr, vr
    splits = [sp for sp in SPLITS if s % (sp * 256) == 0 and sp * HKV * b <= 32768]
    r = rule(b)
    todo = splits + ([r] if r not in splits else [])
    res = {}
    for sp in todo:
        try:
            out = call_for(sp)()
            torch.cuda.synchronize()
        except Exception as e:  # noqa: BLE001
            raise BenchError(f"kv4 nvfp4 B={b} S={s} splits={sp}: {type(e).__name__}: {e}") from e
        err = max(rel_err(seq_out(out, b, i), refx[i]) for i in idx)
        e16 = max(rel_err(seq_out(out, b, i), ref16[i]) for i in idx)
        print(f"  check kv4 nvfp4 splits={sp:2d}: max rel err {err:.2e} vs exact (bar {TOL_OURS:.0e}), "
              f"{e16:.2e} vs BF16 K/V -> {'ok' if err <= TOL_OURS else 'FAIL'}", flush=True)
        if not err <= TOL_OURS:
            R.add(b, s, "kv4_nvfp4", f"splits={sp}", "failed", err=err, err16=e16, note="CORRECTNESS FAIL")
            raise BenchError(f"kv4 nvfp4 B={b} S={s} splits={sp}: max rel err {err:.3e} > {TOL_OURS:.0e} against the "
                             "FP32 reference on the plugin's own pages: the kernel output is wrong on this setup")
        try:
            ms = timer(call_for(sp))
        except Exception as e:  # noqa: BLE001
            raise BenchError(f"kv4 nvfp4 B={b} S={s} splits={sp} timing: {type(e).__name__}: {e}") from e
        res[sp] = ms
        R.add(b, s, "kv4_nvfp4", f"splits={sp}", "config" if sp in splits else "rule_only", ms, err, e16)
    del pages, bt, qh
    return res, r


def _record(R, timer, b, s, impl, cfg, call, out, refs, note=""):
    """Check one baseline configuration (warning only), then time it. refs: {seq: (exact ref, bf16 ref or None)}.
    Returns ms or nan; a failure is recorded as a 'failed' row."""
    import torch
    try:
        call()
        torch.cuda.synchronize()
        res = out() if callable(out) else out
        err = max(rel_err(seq_out(res, b, i), rx) for i, (rx, _) in refs.items())
        e16s = [rel_err(seq_out(res, b, i), r16) for i, (_, r16) in refs.items() if r16 is not None]
        e16 = max(e16s) if e16s else None
        warn = not err <= TOL_BASELINE
        if warn:
            print(f"  WARN {impl} {cfg}: max rel err {err:.2e} vs its exact reference (> {TOL_BASELINE}); timed anyway",
                  flush=True)
        ms = timer(call)
    except Exception as e:  # noqa: BLE001
        msg = f"{type(e).__name__}: {str(e).splitlines()[0][:200] if str(e) else ''}"
        print(f"  {impl} {cfg}: FAILED {msg}", flush=True)
        R.add(b, s, impl, cfg, "failed", note=msg)
        return float("nan")
    R.add(b, s, impl, cfg, "config", ms, err, e16, note=("CHECK WARN; " if warn else "") + note)
    return ms


def fp8_baselines(R, timer, a, b, s, q, k8c, v8c, idx, ref16, ws, fa2_ws, xqa_pdl):
    """XQA FP8 (both PDL settings) and FA2 FP8, per page size on the same HND FP8 pages."""
    import torch
    qb = q.to(torch.bfloat16)
    refs = {i: (attn_ref(qb[i].float().view(HKV, G, D), k8c[i].float(), v8c[i].float(), SM), ref16[i]) for i in idx}
    if not a.no_xqa:
        from flashinfer.decode import xqa_batch_decode_with_kv_cache as xqa
    if not a.no_fa2:
        import flashinfer
    pages = sorted(set(([] if a.no_xqa else list(XQA_PAGES)) + ([] if a.no_fa2 else list(FA2_PAGES))))
    for page in pages:
        if s % page:
            continue
        kpg, vpg = paged_hnd(k8c, b, s, page), paged_hnd(v8c, b, s, page)
        if not a.no_xqa and page in XQA_PAGES:
            bt = torch.arange(b * (s // page), dtype=torch.int32, device="cuda").reshape(b, s // page)
            sl = torch.full((b,), s, dtype=torch.uint32, device="cuda")
            ob = torch.empty(b, HQ, D, dtype=torch.bfloat16, device="cuda")
            variants = [("xqa_fp8", {})] + ([("xqa_fp8_nopdl", {"enable_pdl": False})] if xqa_pdl[0] is not False else [])
            for impl, kw in variants:
                def call(kw=kw, kpg=kpg, vpg=vpg, bt=bt, sl=sl, ob=ob):
                    xqa(qb, (kpg, vpg), ws, bt, sl, s, bmm1_scale=SM, bmm2_scale=1.0, out=ob, kv_layout="HND", **kw)
                if kw and xqa_pdl[0] is None:  # signature unknown: find out on the first call
                    try:
                        call()
                        torch.cuda.synchronize()
                        xqa_pdl[0] = True
                    except TypeError as e:
                        if "enable_pdl" in str(e):
                            xqa_pdl[0] = False
                            print("  xqa: this FlashInfer has no enable_pdl argument; one XQA column", flush=True)
                            continue
                    except Exception:  # noqa: BLE001 - any other failure is recorded by _record below
                        pass
                _record(R, timer, b, s, impl, f"page={page}", call, ob, refs)
            del bt, sl, ob
        if not a.no_fa2 and page in FA2_PAGES:
            for tc in (False, True):
                out = torch.empty(b, HQ, D, dtype=torch.bfloat16, device="cuda")
                try:
                    w = fa2_wrapper(flashinfer, fa2_ws, b, s, page, tc, torch.float8_e4m3fn)
                except Exception as e:  # noqa: BLE001
                    msg = f"{type(e).__name__}: {str(e).splitlines()[0][:200] if str(e) else ''}"
                    print(f"  fa2_fp8 page={page},tc={int(tc)}: plan FAILED {msg}", flush=True)
                    R.add(b, s, "fa2_fp8", f"page={page},tc={int(tc)}", "failed", note=msg)
                    continue

                def call(w=w, kpg=kpg, vpg=vpg, out=out):
                    w.run(qb, (kpg, vpg), k_scale=1.0, v_scale=1.0, out=out)
                _record(R, timer, b, s, "fa2_fp8", f"page={page},tc={int(tc)}", call, out, refs)
                del w, out
        del kpg, vpg
        torch.cuda.empty_cache()


def fa2_wrapper(flashinfer, ws, b, s, page, tc, kv_dtype):
    """FlashInfer's fa2 decode wrapper in its CUDA-graph form (fixed index buffers), contiguous pages per request."""
    import torch
    npg = s // page
    total = b * npg
    indptr = torch.arange(0, total + 1, npg, dtype=torch.int32, device="cuda")
    indices = torch.arange(total, dtype=torch.int32, device="cuda")
    last = torch.full((b,), page, dtype=torch.int32, device="cuda")
    w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(ws, "HND", use_cuda_graph=True, use_tensor_cores=tc,
                                                      paged_kv_indptr_buffer=indptr, paged_kv_indices_buffer=indices,
                                                      paged_kv_last_page_len_buffer=last, backend="fa2")
    w.plan(indptr, indices, last, HQ, HKV, D, page, q_data_type=torch.bfloat16, kv_data_type=kv_dtype,
           o_data_type=torch.bfloat16)
    return w


def fa2_nvfp4(R, timer, b, s, q, idx, fa2_ws):
    """FlashInfer FA2 on an NVFP4 cache (vLLM's NVFP4 KV path on Hopper): random E2M1 codes, unit E4M3 block scales
    (timing does not depend on the values), k_scale 0.5, v_scale 1. Checked against an FP32 reference on the stored
    values (no BF16 original exists for random codes)."""
    import flashinfer
    import torch
    qb = q.to(torch.bfloat16)
    one = torch.tensor(1.0).to(torch.float8_e4m3fn).view(torch.uint8).item()
    ksc, vsc = 0.5, 1.0
    for page in FA2_PAGES:
        if s % page:
            continue
        npg, total = s // page, b * (s // page)
        shape = (total, HKV, page, D // 2)
        gen = torch.Generator(device="cuda").manual_seed(1)
        kc = torch.randint(0, 256, shape, dtype=torch.uint8, device="cuda", generator=gen)
        vc = torch.randint(0, 256, shape, dtype=torch.uint8, device="cuda", generator=gen)
        sf = (total, HKV, page, D // 16)
        ksf = torch.full(sf, one, dtype=torch.uint8, device="cuda").view(torch.float8_e4m3fn)
        vsf = torch.full(sf, one, dtype=torch.uint8, device="cuda").view(torch.float8_e4m3fn)

        def dense(x, i):  # pages of sequence i -> (HKV, S, last dim); copies done on the uint8 bytes
            y = x.view(torch.uint8)[i * npg:(i + 1) * npg].permute(1, 0, 2, 3).reshape(HKV, s, -1)
            return y.view(x.dtype)
        refs = {i: (attn_ref(qb[i].float().view(HKV, G, D), dequant_fi_nvfp4(dense(kc, i), dense(ksf, i), ksc),
                             dequant_fi_nvfp4(dense(vc, i), dense(vsf, i), vsc), SM), None) for i in idx}
        for tc in (False, True):
            out = torch.empty(b, HQ, D, dtype=torch.bfloat16, device="cuda")
            try:
                w = fa2_wrapper(flashinfer, fa2_ws, b, s, page, tc, torch.uint8)
            except Exception as e:  # noqa: BLE001
                msg = f"{type(e).__name__}: {str(e).splitlines()[0][:200] if str(e) else ''}"
                print(f"  fa2_nvfp4 page={page},tc={int(tc)}: plan FAILED {msg}", flush=True)
                R.add(b, s, "fa2_nvfp4", f"page={page},tc={int(tc)}", "failed", note=msg)
                continue

            def call(w=w, out=out, kc=kc, vc=vc, ksf=ksf, vsf=vsf):  # bound here: the loop `del`s them afterwards
                w.run(qb, (kc, vc), k_scale=ksc, v_scale=vsc, out=out, kv_cache_sf=(ksf, vsf))
            _record(R, timer, b, s, "fa2_nvfp4", f"page={page},tc={int(tc)}", call, out, refs,
                    note="random codes, unit block scales")
            del w, out
        del kc, vc, ksf, vsf, refs
        torch.cuda.empty_cache()


def fa4_module():
    """(flash_attn_interface module or None, note)."""
    try:
        from vllm.vllm_flash_attn import flash_attn_interface as fai
        from vllm.vllm_flash_attn.cute import interface as cute_if
    except Exception as e:  # noqa: BLE001
        return None, f"skipped: vllm.vllm_flash_attn FA4 interface not importable ({type(e).__name__})"
    try:
        src = inspect.getsource(cute_if)
    except Exception as e:  # noqa: BLE001
        return None, f"skipped: FA4 interface source not readable ({type(e).__name__})"
    if "native_fp8" not in src:
        return None, ("skipped: this vLLM's FA4 has no native FP8 on SM90 (flash-attention PR #206, unmerged; the "
                      "paper used a vLLM build with #206 and vLLM PR #63139 applied)")
    return fai, "flash-attention #206 native FP8 found (vllm.vllm_flash_attn, fa_version=4)"


def fa4_fp8(R, timer, fai, b, s, q, k8c, v8c, idx, ref16):
    """FA4 native FP8 as vLLM's FlashAttentionImpl calls it (bench/fa4_fp8_bench.py part_fa4): E4M3 q with broadcast
    (seq, kv head) descales of 1, NHD pages, causal, max_seqlen_q 1; best of pages x num_splits."""
    import torch
    q8 = q.to(torch.float8_e4m3fn)
    refs = {i: (attn_ref(q8[i].float().view(HKV, G, D), k8c[i].float(), v8c[i].float(), SM), ref16[i]) for i in idx}
    cu = torch.arange(b + 1, dtype=torch.int32, device="cuda")
    sl = torch.full((b,), s, dtype=torch.int32, device="cuda")
    one = torch.ones(1, 1, dtype=torch.float32, device="cuda")
    qd = one.expand(b, HKV)  # vLLM: layer._q_scale.expand((num_seqs, num_kv_heads))
    for page in FA4_PAGES:
        if s % page:
            continue
        kp, vp = paged_nhd(k8c, b, s, page), paged_nhd(v8c, b, s, page)
        bt = torch.arange(b * (s // page), dtype=torch.int32, device="cuda").reshape(b, s // page)
        for ns in FA4_SPLITS:
            out = torch.empty(b, HQ, D, dtype=torch.bfloat16, device="cuda")

            def call(ns=ns, out=out, kp=kp, vp=vp, bt=bt):
                fai.flash_attn_varlen_func(q8, kp, vp, 1, cu, s, seqused_k=sl, softmax_scale=SM, causal=True,
                                           block_table=bt, out=out, q_descale=qd, k_descale=qd, v_descale=qd,
                                           num_splits=ns, fa_version=4)
            _record(R, timer, b, s, "fa4_fp8", f"page={page},splits={ns}", call, out, refs)
            del out
        del kp, vp, bt
        torch.cuda.empty_cache()


# ---- one shape -------------------------------------------------------------------------------------------------------

def best_of(R, b, s, impl):
    c = [(float(r["ms"]), r["config"]) for r in R.rows if r["impl"] == impl and r["role"] == "config"
         and r["batch"] == b and r["ctx"] == s and r["ms"] != "nan"]
    return min(c) if c else (float("nan"), "")


def run_shape(R, timer, a, b, s, rule, fai, ws, fa2_ws, xqa_pdl):
    import torch
    q, k, v = inputs(b, s)
    idx = sorted({0, b - 1})
    qb = q.to(torch.bfloat16)
    ref16 = {i: attn_ref(qb[i].float().view(HKV, G, D), k[i], v[i], SM) for i in idx}  # unquantized BF16 K / V
    res, r = kv4_nvfp4(R, timer, b, s, q, k, v, idx, ref16, rule)
    torch.cuda.empty_cache()
    k8c, v8c = k.to(torch.float8_e4m3fn), v.to(torch.float8_e4m3fn)  # E4M3, scale 1 (as the paper)
    del k, v
    torch.cuda.empty_cache()

    def guard(name, fn, *args):  # a baseline group that breaks (e.g. out of memory) must not stop the run
        try:
            fn(*args)
        except Exception as e:  # noqa: BLE001
            msg = f"{type(e).__name__}: {str(e).splitlines()[0][:200] if str(e) else ''}"
            print(f"  {name}: FAILED {msg}", flush=True)
            R.add(b, s, name, "", "failed", note=msg)
            torch.cuda.empty_cache()
    if not (a.no_xqa and a.no_fa2):
        guard("fp8_baselines", fp8_baselines, R, timer, a, b, s, q, k8c, v8c, idx, ref16, ws, fa2_ws, xqa_pdl)
    if fai is not None:
        guard("fa4_fp8", fa4_fp8, R, timer, fai, b, s, q, k8c, v8c, idx, ref16)
    del k8c, v8c
    torch.cuda.empty_cache()
    if not a.no_fa2:
        guard("fa2_nvfp4", fa2_nvfp4, R, timer, b, s, q, idx, fa2_ws)
    # summary rows: best per implementation, the rule split, ratios
    best = {impl: best_of(R, b, s, impl) for impl in BYTES}
    for impl, (ms, cfg) in best.items():
        if ms == ms:
            R.add(b, s, impl, cfg, "best", ms)
    R.add(b, s, "kv4_nvfp4", f"splits={r}", "rule", res.get(r, float("nan")))
    ours = best["kv4_nvfp4"][0]
    nan = float("nan")
    b8 = min((best[i][0] for i in FP8_IMPLS if best[i][0] == best[i][0]), default=nan)
    xoff = best["xqa_fp8_nopdl"][0]
    if not a.no_xqa and xoff != xoff:  # XQA ran without a PDL-off column: no "PDL off" ratio
        b8off = nan
    else:
        b8off = min((x for x in (xoff, best["fa2_fp8"][0], best["fa4_fp8"][0]) if x == x), default=nan)
    ratios = {"best_fp8/kv4": b8 / ours, "best_fp8_xqa_pdl_off/kv4": b8off / ours,
              "xqa_fp8/kv4": best["xqa_fp8"][0] / ours, "xqa_fp8_nopdl/kv4": best["xqa_fp8_nopdl"][0] / ours,
              "xqa_pdl_default/xqa_pdl_off": best["xqa_fp8"][0] / best["xqa_fp8_nopdl"][0],
              "fa2_nvfp4/kv4": best["fa2_nvfp4"][0] / ours, "kv4_rule/kv4_best": res.get(r, float("nan")) / ours}
    for name, x in ratios.items():
        R.add(b, s, name, "", "ratio", ratio=x)
    del q
    torch.cuda.empty_cache()
    return dict(best=best, rule=(res.get(r, float("nan")), r), ratios=ratios)


# ---- printing --------------------------------------------------------------------------------------------------------

def _cell(ms, cfg, w=8):
    if ms != ms:
        return f"{'n/a':>{w}} {'':12s}"
    c = cfg.replace("splits=", "sp").replace("page=", "p").replace(",tc=", ",tc").replace(",splits=", ",sp")
    return f"{ms:{w}.4f} {c:12s}"


def print_tables(summ, peak, a, xqa_pdl, fa4_note, rule_desc):
    print("\n== kv4-bench: ms per call, best configuration per kernel (sp = splits, p = page size, tc = tensor cores)")
    hdr = (f"{'B x S':>10} | {'kv4 nvfp4':21s} {'kv4 rule':21s} | {'xqa fp8':21s} {'xqa pdl off':21s} "
           f"{'fa2 fp8':21s} {'fa2 nvfp4':21s} {'fa4 fp8':21s} | {'best8/kv4':>9} {'(pdl off)':>9} {'xqa/kv4':>8} "
           f"{'fa2nv/kv4':>9}")
    print(hdr)
    for (b, s), x in summ.items():
        bb, rt = x["best"], x["ratios"]
        rule_ms, rule_sp = x["rule"]
        cells = [_cell(*bb["kv4_nvfp4"]), _cell(rule_ms, "splits=%d" % rule_sp)]
        base = [_cell(*bb[n]) for n in ("xqa_fp8", "xqa_fp8_nopdl", "fa2_fp8", "fa2_nvfp4", "fa4_fp8")]
        rats = (rt["best_fp8/kv4"], rt["best_fp8_xqa_pdl_off/kv4"], rt["xqa_fp8/kv4"], rt["fa2_nvfp4/kv4"])
        print("%4dx%-6d| %s | %s | %9.3f %9.3f %8.3f %9.3f" % (b, s, " ".join(cells), " ".join(base), *rats),
              flush=True)
    print(f"\n== % of peak HBM bandwidth ({peak:.0f} GB/s; bytes the format stores: kv4 / fa2 nvfp4 144, FP8 256 per "
          "token and KV head)")
    names = ("kv4_nvfp4", "xqa_fp8", "xqa_fp8_nopdl", "fa2_fp8", "fa2_nvfp4", "fa4_fp8")
    print(f"{'B x S':>10} | " + " ".join(f"{n:>13s}" for n in names))
    for (b, s), x in summ.items():
        cells = []
        for n in names:
            ms = x["best"][n][0]
            pk = b * HKV * s * BYTES[n] / ms / 1e6 / peak if ms == ms and peak == peak else float("nan")
            cells.append(f"{pk:13.0%}" if pk == pk else f"{'n/a':>13s}")
        print(f"{b:4d}x{s:<6d}| " + " ".join(cells), flush=True)
    print("\nNotes:")
    print(f"- timing ({a.timing}): {TIMING_HELP[a.timing]}")
    other = "paper" if a.timing == "back-to-back" else "back-to-back"
    print(f"- the other mode (--timing {other}): {TIMING_HELP[other]}")
    print("- kv4 nvfp4 = decode_fp4_paged + the plain split merge, as the paper's Table tab:fa4 (not the recipe's q "
          "rotation launch and BF16-sink merge, which add 0-7% at batch >= 4 and 12-31% at batch 1 in the paper). "
          f"Best split over {', '.join(map(str, SPLITS))}; 'kv4 rule' = the plugin's default split rule: {rule_desc}.")
    fa4_in = ", FA4" if "found" in fa4_note else ""
    print(f"- best8 = the fastest FP8 kernel at each shape (XQA at its default PDL, FA2 FP8{fa4_in}); '(pdl off)' "
          "uses XQA with enable_pdl=False. Ratios > 1: kv4 faster.")
    if xqa_pdl[0] is False:
        print("- this FlashInfer's xqa_batch_decode_with_kv_cache has no enable_pdl argument: one XQA column only.")
    print(f"- fa4: {fa4_note}")
    print("- fa2 nvfp4: random E2M1 codes with unit block scales (time does not depend on values); FlashInfer's FA2 "
          "NVFP4 decode may run only with use_tensor_cores=True (failed configurations are listed above and in the "
          "CSV with role 'failed').")


# ---- main ------------------------------------------------------------------------------------------------------------

def parse_shapes(parser, text):
    out = []
    for x in text.split(","):
        try:
            b, s = (int(t) for t in x.lower().strip().split("x"))
        except ValueError:
            parser.error(f"bad shape {x!r}; expected BATCHxCONTEXT, e.g. 32x16384")  # exits with status 2
        if b < 1 or s < PAGE or s % PAGE:
            parser.error(f"shape {x!r}: batch >= 1 and a context that is a positive multiple of {PAGE}")
        out.append((b, s))
    return out


def build_parser():
    doc = (__doc__ or "kv4-bench").split("\n\n")
    p = argparse.ArgumentParser(
        prog="kv4-bench", formatter_class=argparse.RawDescriptionHelpFormatter,
        description="\n\n".join(doc[:4]),
        epilog="timing modes:\n  paper         " + TIMING_HELP["paper"] + "\n  back-to-back  " +
               TIMING_HELP["back-to-back"] + "\n\nExit status: 0 done, 1 kv4's own kernel gave a wrong output or "
               "failed, 2 not runnable here (no Hopper GPU, bad arguments).")
    p.add_argument("--shapes", default=SHAPES, help="comma-separated BATCHxCONTEXT (default: the paper's 11 shapes)")
    p.add_argument("--timing", choices=("paper", "back-to-back"), default="paper",
                   help="paper (default): 1-call CUDA graph, L2 flushed before every replay; back-to-back: 10-call "
                        "graph, no flush (see below)")
    p.add_argument("--out", default=None, help="CSV path (default: ./kv4_bench_<gpu>_<timing>.csv)")
    p.add_argument("--reps", type=int, default=50, help="timed replays per configuration, median reported (default 50)")
    p.add_argument("--no-xqa", action="store_true", help="skip the XQA FP8 columns")
    p.add_argument("--no-fa2", action="store_true", help="skip the FA2 FP8 / NVFP4 columns")
    p.add_argument("--no-fa4", action="store_true", help="skip FA4 even if it is available")
    p.add_argument("--peak-gbs", type=float, default=None,
                   help="HBM peak in GB/s for the %% of peak columns (default: from the GPU name; H200 4800, "
                        "H100 SXM 3350, H100 NVL 3900, H100 PCIe 2000)")
    return p


def main(argv=None) -> int:
    parser = build_parser()
    a = parser.parse_args(argv)
    shapes = parse_shapes(parser, a.shapes)
    if a.reps < 1:
        parser.error("--reps must be >= 1")
    import torch
    if not torch.cuda.is_available():
        print("kv4-bench: no CUDA GPU visible; it needs one Hopper GPU (H100 / H200).", file=sys.stderr)
        return 2
    cap, gpu = torch.cuda.get_device_capability(0), torch.cuda.get_device_name(0)
    if cap != (9, 0):
        print(f"kv4-bench: {gpu} is compute capability {cap[0]}.{cap[1]}; the kv4-hopper kernels run only on Hopper "
              "(9.0: H100 / H200).", file=sys.stderr)
        return 2
    peak = a.peak_gbs or next((v for k, v in PEAKS if k in gpu), float("nan"))
    rule, rule_desc = plugin_rule()
    fai, fa4_note = (None, "skipped (--no-fa4)") if a.no_fa4 else fa4_module()
    xqa_pdl = [None]
    if not a.no_xqa:
        try:
            from flashinfer.decode import xqa_batch_decode_with_kv_cache as xqa
            try:
                xqa_pdl[0] = "enable_pdl" in inspect.signature(xqa).parameters
            except (TypeError, ValueError):
                xqa_pdl[0] = None  # decided at the first call
        except Exception as e:  # noqa: BLE001
            print(f"kv4-bench: flashinfer.decode.xqa_batch_decode_with_kv_cache not importable ({type(e).__name__}: "
                  f"{e}); XQA columns skipped", flush=True)
            a.no_xqa = True
    meta = environment(a, peak, fa4_note, xqa_pdl[0], rule_desc)
    gtag = next((k for k, _ in PEAKS if k in gpu), gpu).replace(" ", "_")
    tmode = "paper" if a.timing == "paper" else "b2b"
    path = a.out or f"kv4_bench_{gtag}_{tmode}.csv"
    R = Results(path, meta, gpu, a.timing, peak)
    for k in ("gpu", "driver", "driver_cuda", "cuda_runtime", "torch", "flashinfer", "vllm", "kv4_hopper",
              "kv4_kernels", "timing", "fa4", "xqa_enable_pdl_kwarg"):
        print(f"{k}: {meta[k]}", flush=True)
    timer = Timer(a.timing, a.reps)
    ws = torch.zeros(512 * 2**20, dtype=torch.uint8, device="cuda")      # XQA workspace (as the paper)
    fa2_ws = torch.zeros(256 * 2**20, dtype=torch.uint8, device="cuda")  # FA2 float workspace
    summ, rc = {}, 0
    try:
        for b, s in shapes:
            print(f"\n-- B={b} S={s}", flush=True)
            x = run_shape(R, timer, a, b, s, rule, fai, ws, fa2_ws, xqa_pdl)
            summ[(b, s)] = x
            bb = x["best"]
            print(f"B={b:3d} S={s:6d} kv4 {bb['kv4_nvfp4'][0]:.4f} ({bb['kv4_nvfp4'][1]}) | xqa {bb['xqa_fp8'][0]:.4f} "
                  f"pdl-off {bb['xqa_fp8_nopdl'][0]:.4f} | fa2 fp8 {bb['fa2_fp8'][0]:.4f} nvfp4 "
                  f"{bb['fa2_nvfp4'][0]:.4f} | fa4 {bb['fa4_fp8'][0]:.4f} ms | best8/kv4 "
                  f"{x['ratios']['best_fp8/kv4']:.3f}", flush=True)
            R.write()  # after every shape: a time-limit kill keeps the finished shapes
    except BenchError as e:
        print(f"\nkv4-bench: FAIL: {e}", file=sys.stderr, flush=True)
        R.meta["status"] = f"FAILED: {e}"
        rc = 1
    else:
        R.meta["status"] = "complete"
    R.meta["xqa_enable_pdl_kwarg"] = {True: "present", False: "absent", None: "unknown"}[xqa_pdl[0]]
    R.write()
    if summ:
        print_tables(summ, peak, a, xqa_pdl, fa4_note, rule_desc)
    print(f"\nCSV: {os.path.abspath(path)}", flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())

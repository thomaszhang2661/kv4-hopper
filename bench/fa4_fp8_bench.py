"""11-22: FA4 native FP8 decode on SM90 (flash-attention #206 through vLLM #63139's call) as an FP8-KV baseline, next to
XQA FP8 and our NVFP4 and K8 kernels, at the 11 shapes of the kernel tables (Llama-3.1-8B heads: 32 q / 8 kv, d 128).
docs/fa4_baseline_log.md has the setup and the prediction. One GPU job runs three steps (slurm/fa4_kernel.sbatch):

  --part ours   (kv4base env, the paper's)  cuda_nvfp4 and cuda_k8 (best split, as bench/k8_proto.py) and xqa_fp8
                (FlashInfer XQA, HND pages, best of pages 16/32/64/128, as bench/xqa_compare.py)
  --part fa4    (vllm_fa4 env)  FA4 native FP8 through vllm.vllm_flash_attn.flash_attn_varlen_func(fa_version=4) as
                vLLM's FlashAttentionImpl calls it: E4M3 q with broadcast (seq, kv head) descales, NHD paged K/V,
                cu_seqlens_q, seqused_k, causal, max_seqlen_q 1; best of pages 16/32/64/128 x num_splits in
                {0 = FA4's heuristic, 1, 2, 4, 8, 16, 32}; "fa4_vllm" = page 16, num_splits 32 (vLLM's default block
                size and its cap for CUDA-graph decode)
  --part fa3    (12-02, H100 driver 545) upstream FlashAttention-3 3.0.1 FP8 (cu126 wheel) with vLLM 0.33's FP8 arguments
  --merge       writes results/fa4_fp8_H200_<tag>.csv and prints the ratio table

Every implementation is timed with bench.bench_decode.timeit, eagerly (as the paper's tables) and as a CUDA-graph replay
(as vLLM decodes; this removes host overhead, e.g. FA4's Python launch path, from the event timing). Bytes = what the
format stores per token and kv head: FP8 256, nvfp4 144, k8 140.
"""
import argparse
import csv
import math
import os
from pathlib import Path

import torch

from bench.bench_decode import PEAK_GBS, timeit

HQ, HKV, D = 32, 8, 128
SM = 1 / math.sqrt(D)
SHAPES = "1x16384,1x65536,1x131072,4x32768,8x65536,16x32768,16x131072,32x4096,32x16384,64x16384,128x16384"
PAGES = (16, 32, 64, 128)


def plugin_rule_splits(b, sms=132):
    """The split count kv4_vllm.backend picks with its defaults (recipe: v2 sink merge): min(cap, 2 * SMs // (B * H_kv)),
    cap 33 at B = 1 (_MAX_SPLITS_B1, also C2's) and 16 otherwise (_MAX_SPLITS). Fixed per batch size: vLLM captures
    decode as CUDA graphs per batch size, so the plugin cannot follow the context length."""
    return max(1, min(33 if b == 1 else 16, 2 * sms // (b * HKV)))
FA4_SPLITS = (0, 1, 2, 4, 8, 16, 32)
FIELDS = ["gpu", "commit", "tag", "impl", "config", "timing", "batch", "ctx", "ms", "gbs", "peak_frac", "note"]
ROOT = Path(__file__).resolve().parent.parent


def graphed(fn):
    """Capture fn into a CUDA graph (warm-up on a side stream first); returns g.replay."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    return g


def time_both(fn):
    """(eager ms, graph ms or nan, graph object kept alive by the caller until done)."""
    eager = timeit(fn)
    try:
        g = graphed(fn)
        gms = timeit(g.replay)
        del g
    except Exception as ex:  # noqa: BLE001
        print(f"   graph capture failed: {str(ex).splitlines()[0][:160]}", flush=True)
        gms = float("nan")
    return eager, gms


def inputs(b, s):
    torch.manual_seed(0)  # same tensors as bench/k8_proto.py and bench/xqa_compare.py
    q = torch.randn(b, HQ, D, device="cuda")
    k = torch.randn(b, HKV, s, D, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    return q, k, v


class Rows:
    def __init__(self, tag, gpu, commit):
        self.rows, self.tag, self.gpu, self.commit = [], tag, gpu, commit
        self.peak = next((v for k, v in PEAK_GBS.items() if k in gpu), float("nan"))

    def add(self, impl, config, timing, b, s, ms, nbytes, note=""):
        gbs = nbytes / ms / 1e6 if ms == ms else float("nan")
        self.rows.append(dict(gpu=self.gpu, commit=self.commit, tag=self.tag, impl=impl, config=config, timing=timing,
                              batch=b, ctx=s, ms=f"{ms:.4f}", gbs=f"{gbs:.0f}", peak_frac=f"{gbs / self.peak:.3f}",
                              note=note))

    def write(self, path=None):
        """Called after every shape too (a time-limit kill keeps the finished shapes)."""
        path = path or self.path
        if not self.rows:
            return
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
            w.writeheader()
            w.writerows(self.rows)
        print("wrote", path, flush=True)


def part_ours(a, R):
    from bench.bench_decode import quantize_chunked
    from bench.xqa_compare import paged
    from flashinfer.decode import xqa_batch_decode_with_kv_cache
    import flashinfer
    from kv4_hopper.cuda import decode_fp4 as df
    from kv4_hopper.cuda import decode_fp4_k8 as k8
    from kv4_hopper.cuda import merge as mg
    print("flashinfer", flashinfer.__version__, "torch", torch.__version__, flush=True)
    ws = torch.zeros(512 * 2**20, dtype=torch.uint8, device="cuda")  # XQA workspace
    ef, ek, em = df.ext(), k8.ext(), mg.ext()
    for shape in a.shapes.split(","):
        b, s = map(int, shape.split("x"))
        q, k, v = inputs(b, s)
        splits_list = [sp for sp in (1, 2, 4, 8, 16, 32, 64) if s % (sp * 256) == 0 and sp * HKV * b <= 32768]
        vq = quantize_chunked(v, "nvfp4", chunk=1)
        kq = quantize_chunked(k, "nvfp4", chunk=1)
        c, smul, omul, nbk, nbv, mx = df.args_for(kq, vq, SM)
        qh = df.prep_q(q, HKV)
        del kq
        for sp in splits_list:
            e, g = time_both(lambda: em.merge(*ef.decode_fp4(*c, qh, smul, omul, nbk, nbv, sp, 2, mx)))
            R.add("cuda_nvfp4", f"splits={sp}", "eager", b, s, e, b * HKV * s * 144)
            R.add("cuda_nvfp4", f"splits={sp}", "graph", b, s, g, b * HKV * s * 144)
        del c
        kq8 = quantize_chunked(k, "nvfp4_g32", chunk=1)
        c8, smul8, omul8 = k8.args_for(kq8, vq, SM)
        q8, qs = k8.prep_q8(q, HKV)
        del kq8, vq
        for sp in splits_list:
            e, g = time_both(lambda: em.merge(*ek.decode_k8(*c8, q8, smul8 * qs, omul8, sp)))
            R.add("cuda_k8", f"splits={sp}", "eager", b, s, e, b * HKV * s * 140)
            R.add("cuda_k8", f"splits={sp}", "graph", b, s, g, b * HKV * s * 140)
        del c8
        k8c, v8c = k.to(torch.float8_e4m3fn), v.to(torch.float8_e4m3fn)
        qb = q.to(torch.bfloat16)
        for page in PAGES:
            kpg, vpg = paged(k8c, b, s, page), paged(v8c, b, s, page)
            bt = torch.arange(b * (s // page), dtype=torch.int32, device="cuda").reshape(b, s // page)
            sl = torch.full((b,), s, dtype=torch.uint32, device="cuda")
            ob = torch.empty(b, HQ, D, dtype=torch.bfloat16, device="cuda")
            e, g = time_both(lambda: xqa_batch_decode_with_kv_cache(qb, (kpg, vpg), ws, bt, sl, s, bmm1_scale=SM,
                                                                    bmm2_scale=1.0, out=ob, kv_layout="HND"))
            R.add("xqa_fp8", f"page={page}", "eager", b, s, e, b * HKV * s * 256)
            R.add("xqa_fp8", f"page={page}", "graph", b, s, g, b * HKV * s * 256)
            del kpg, vpg, bt, sl, ob
        best = lambda impl, t: min(float(r["ms"]) for r in R.rows if r["impl"] == impl and r["timing"] == t
                                   and r["batch"] == b and r["ctx"] == s and r["ms"] != "nan")
        print(f"B={b:3d} S={s:6d}  eager: nvfp4 {best('cuda_nvfp4', 'eager'):.4f} k8 {best('cuda_k8', 'eager'):.4f} "
              f"xqa {best('xqa_fp8', 'eager'):.4f} | graph: nvfp4 {best('cuda_nvfp4', 'graph'):.4f} "
              f"k8 {best('cuda_k8', 'graph'):.4f} xqa {best('xqa_fp8', 'graph'):.4f} ms", flush=True)
        del q, k, v, k8c, v8c
        torch.cuda.empty_cache()
        R.write()


def part_paged(a, R):
    """11-23 (v2 final kernel table): the plugin's paged kernels with current defaults, CUDA-graph and eager timed in
    the same process as XQA: paged NVFP4 (decode_fp4_paged), paged C1 (decode_k8_paged, K8V default of the .cu), paged
    C2 (decode_paged_c2), each decode + plain split merge (no sinks; C2 does not call merge_sink_pool_c2), best split,
    built by bench/c2_check.make_impls (shuffled pages of 64 tokens). Also contiguous cuda_nvfp4 (= the v1 table's
    'ours') as a same-job reference. XQA FP8 as part_ours."""
    from bench.c2_check import make_impls
    from bench.xqa_compare import paged
    from flashinfer.decode import xqa_batch_decode_with_kv_cache
    import flashinfer
    from bench.bench_decode import quantize_chunked
    from kv4_hopper.cuda import decode_fp4 as df
    from kv4_hopper.cuda import merge as mg
    print("flashinfer", flashinfer.__version__, "torch", torch.__version__, "KV4_K8V", os.environ.get("KV4_K8V", "(.cu default)"),
          flush=True)
    ws = torch.zeros(512 * 2**20, dtype=torch.uint8, device="cuda")
    ef, em = df.ext(), mg.ext()
    for shape in a.shapes.split(","):
        b, s = map(int, shape.split("x"))
        splits_list = [sp for sp in (1, 2, 4, 8, 16, 32, 64) if s % (sp * 256) == 0 and sp * HKV * b <= 32768]
        fns, _ = make_impls(b, s, 4)
        rsp = plugin_rule_splits(b)
        for impl, fn in fns.items():
            for sp in splits_list:
                e, g = time_both(lambda: fn(sp))
                R.add(impl, f"splits={sp}", "eager", b, s, e, b * HKV * s * 144)
                R.add(impl, f"splits={sp}", "graph", b, s, g, b * HKV * s * 144)
            # 12-02 (external review): the split the plugin's fixed rule picks, timed in the same process, so the table
            # can show ours without per-shape tuning (it may not divide s; the plugin's kernels handle that)
            try:
                e, g = time_both(lambda: fn(rsp))
                R.add(impl, f"rule={rsp}", "eager", b, s, e, b * HKV * s * 144)
                R.add(impl, f"rule={rsp}", "graph", b, s, g, b * HKV * s * 144)
            except Exception as ex:
                print(f"{impl} B={b} S={s} rule split {rsp}: FAILED {str(ex).splitlines()[0][:200]}", flush=True)
        del fns
        torch.cuda.empty_cache()
        q, k, v = inputs(b, s)
        vq = quantize_chunked(v, "nvfp4", chunk=1)
        kq = quantize_chunked(k, "nvfp4", chunk=1)
        c, smul, omul, nbk, nbv, mx = df.args_for(kq, vq, SM)
        qh = df.prep_q(q, HKV)
        del kq, vq
        for sp in splits_list:
            e, g = time_both(lambda: em.merge(*ef.decode_fp4(*c, qh, smul, omul, nbk, nbv, sp, 2, mx)))
            R.add("cuda_nvfp4", f"splits={sp}", "eager", b, s, e, b * HKV * s * 144)
            R.add("cuda_nvfp4", f"splits={sp}", "graph", b, s, g, b * HKV * s * 144)
        del c
        k8c, v8c = k.to(torch.float8_e4m3fn), v.to(torch.float8_e4m3fn)
        qb = q.to(torch.bfloat16)
        for page in PAGES:
            kpg, vpg = paged(k8c, b, s, page), paged(v8c, b, s, page)
            bt = torch.arange(b * (s // page), dtype=torch.int32, device="cuda").reshape(b, s // page)
            sl = torch.full((b,), s, dtype=torch.uint32, device="cuda")
            ob = torch.empty(b, HQ, D, dtype=torch.bfloat16, device="cuda")
            e, g = time_both(lambda: xqa_batch_decode_with_kv_cache(qb, (kpg, vpg), ws, bt, sl, s, bmm1_scale=SM,
                                                                    bmm2_scale=1.0, out=ob, kv_layout="HND"))
            R.add("xqa_fp8", f"page={page}", "eager", b, s, e, b * HKV * s * 256)
            R.add("xqa_fp8", f"page={page}", "graph", b, s, g, b * HKV * s * 256)
            del kpg, vpg, bt, sl, ob
        best = lambda impl: min(float(r["ms"]) for r in R.rows if r["impl"] == impl and r["timing"] == "graph"
                                and r["batch"] == b and r["ctx"] == s and r["ms"] != "nan")
        print(f"B={b:3d} S={s:6d} graph: paged nvfp4 {best('paged_nvfp4'):.4f} c1 {best('paged_k8'):.4f} "
              f"c2 {best('paged_c2'):.4f} contig nvfp4 {best('cuda_nvfp4'):.4f} xqa {best('xqa_fp8'):.4f} ms", flush=True)
        del q, k, v, k8c, v8c
        torch.cuda.empty_cache()
        R.write()


def part_bitdecoding(a, R):
    """11-28 (mock TMLR review item 4): BitDecoding's Hopper INT4 kernel (branch hopper 584d0d3, the paper's NVBit row)
    at the 11 table shapes, with this script's timer (eager and CUDA-graph replay), in the same job as part_paged.
    Format: per-token asymmetric INT4, one fp16 (scale, zero) pair per 128 values: 68 bytes per row, 136 per token and
    kv head for K + V. FP16 q / K / V (it has no BF16 path). Splits: its own heuristic (0, "auto") and 2..64. Known issue
    (plan 11-10): its K path computes wrong scores; bytes read and instruction mix are unaffected. The correctness check
    of bench/bench_bitdecoding.py is printed first so the log carries it."""
    from baselines.bitdecoding.build import BITDECODING_COMMIT, load
    from bench.bench_bitdecoding import bd_inputs, check
    ext = load()
    print("BitDecoding", BITDECODING_COMMIT, "torch", torch.__version__, flush=True)
    try:
        check(ext, HQ, HKV, D)
    except Exception as ex:  # noqa: BLE001
        print(f"check failed: {type(ex).__name__}: {str(ex)[:200]}", flush=True)
    for shape in a.shapes.split(","):
        b, s = map(int, shape.split("x"))
        torch.manual_seed(0)
        q = torch.randn(b, 1, HQ, D, device="cuda", dtype=torch.float16)
        k = torch.randn(b, s, HKV, D, device="cuda", dtype=torch.float16)
        v = torch.randn_like(k)
        kp, kpar, vp, vpar, cu = bd_inputs(k, v)
        ext.pack(k.reshape(b * s, HKV, D), kp, kpar, v.reshape(b * s, HKV, D), vp, vpar, cu, s)
        for sp in (0, 2, 4, 8, 16, 32, 64):
            try:
                e, g = time_both(lambda: ext.fwd(q, k, kp, kpar, v, vp, vpar, SM, sp))
            except Exception as ex:  # noqa: BLE001
                print(f"B={b} S={s} splits={sp}: {type(ex).__name__}: {str(ex)[:160]}", flush=True)
                continue
            cfg = "splits=auto" if sp == 0 else f"splits={sp}"
            R.add("bitdecoding", cfg, "eager", b, s, e, b * HKV * s * 136)
            R.add("bitdecoding", cfg, "graph", b, s, g, b * HKV * s * 136)
        c = [float(r["ms"]) for r in R.rows if r["impl"] == "bitdecoding" and int(r["batch"]) == b
             and int(r["ctx"]) == s and r["ms"] != "nan"]
        print(f"B={b:3d} S={s:6d} bitdecoding best {min(c) if c else float('nan'):.4f} ms", flush=True)
        del q, k, v, kp, kpar, vp, vpar, cu
        torch.cuda.empty_cache()
        R.write()


def paged_nhd(x, b, s, page):
    """(B, HKV, S, D) -> (pages, page, HKV, D): vLLM's FlashAttention cache layout, pages of one request contiguous."""
    return x.reshape(b, HKV, s // page, page, D).permute(0, 2, 3, 1, 4).reshape(-1, page, HKV, D).contiguous()


def ref_attn(q, k, v):
    """FP32 decode attention; q (B, HQ, D), k / v (B, HKV, S, D) -> (B, HQ, D)."""
    b = q.shape[0]
    qg = q.float().reshape(b, HKV, HQ // HKV, D)
    p = torch.softmax(torch.einsum("bhgd,bhsd->bhgs", qg, k.float()) * SM, dim=-1)
    return torch.einsum("bhgs,bhsd->bhgd", p, v.float()).reshape(b, HQ, D)


def part_fa4(a, R):
    import importlib.metadata as md
    import inspect
    from vllm.vllm_flash_attn import flash_attn_interface as fai
    from vllm.vllm_flash_attn.cute import interface as cute_if
    vers = {p: md.version(p) for p in ("vllm", "torch", "nvidia-cutlass-dsl", "quack-kernels", "flashinfer-python")
            if _has(md, p)}
    print("versions", vers, flush=True)
    src = inspect.getsource(cute_if)
    print("FA4 cute interface has native_fp8 (flash-attention #206 applied):", "native_fp8" in src, flush=True)
    if "native_fp8" not in src:
        raise SystemExit("FA4 #206 overlay missing")

    def make(q8, kp, vp, bt, b, s, ns, out):
        cu = torch.arange(b + 1, dtype=torch.int32, device="cuda")
        sl = torch.full((b,), s, dtype=torch.int32, device="cuda")
        one = torch.ones(1, 1, dtype=torch.float32, device="cuda")
        qd = kd = vd = one.expand(b, HKV)  # vLLM: layer._q_scale.expand((num_seqs, num_kv_heads))
        return lambda: fai.flash_attn_varlen_func(q8, kp, vp, 1, cu, s, seqused_k=sl, softmax_scale=SM, causal=True,
                                                  block_table=bt, out=out, q_descale=qd, k_descale=kd, v_descale=vd,
                                                  num_splits=ns, fa_version=4)

    def setup(k, v, b, s, page):
        kp = paged_nhd(k.to(torch.float8_e4m3fn), b, s, page)
        vp = paged_nhd(v.to(torch.float8_e4m3fn), b, s, page)
        bt = torch.arange(b * (s // page), dtype=torch.int32, device="cuda").reshape(b, s // page)
        return kp, vp, bt

    # correctness: FA4 vs an FP32 reference on the same E4M3 q / K / V (and the error q in E4M3 adds)
    for b, s in ((2, 4096), (1, 16384)):
        q, k, v = inputs(b, s)
        q8 = q.to(torch.float8_e4m3fn)
        k8, v8 = k.to(torch.float8_e4m3fn), v.to(torch.float8_e4m3fn)
        r8 = ref_attn(q8, k8, v8)
        rx = ref_attn(q, k8, v8)
        for page in (16, 64):
            kp, vp, bt = setup(k, v, b, s, page)
            for ns in (0, 4, 32):
                out = torch.empty(b, HQ, D, dtype=torch.bfloat16, device="cuda")
                try:
                    make(q8, kp, vp, bt, b, s, ns, out)()
                    torch.cuda.synchronize()
                    print(f"fa4 B={b} S={s} page={page} splits={ns}: max|fa4 - ref(q e4m3)| "
                          f"{(out.float() - r8).abs().max().item():.2e}, max|ref(q e4m3) - ref(q exact)| "
                          f"{(r8 - rx).abs().max().item():.2e}, max|ref| {r8.abs().max().item():.2e}", flush=True)
                except Exception as ex:  # noqa: BLE001
                    print(f"fa4 B={b} S={s} page={page} splits={ns}: FAILED {str(ex).splitlines()[0][:200]}", flush=True)
            del kp, vp, bt
        del q, k, v, k8, v8
    torch.cuda.empty_cache()

    for shape in a.shapes.split(","):
        b, s = map(int, shape.split("x"))
        q, k, v = inputs(b, s)
        q8 = q.to(torch.float8_e4m3fn)
        nb = b * HKV * s * 256
        first = None
        for page in PAGES:
            kp, vp, bt = setup(k, v, b, s, page)
            for ns in FA4_SPLITS:
                out = torch.empty(b, HQ, D, dtype=torch.bfloat16, device="cuda")
                fn = make(q8, kp, vp, bt, b, s, ns, out)
                try:
                    fn()
                    torch.cuda.synchronize()
                except Exception as ex:  # noqa: BLE001
                    print(f"fa4 B={b} S={s} page={page} splits={ns}: FAILED {str(ex).splitlines()[0][:200]}", flush=True)
                    continue
                if first is None:
                    first = out.clone()
                diff = (out.float() - first.float()).abs().max().item()
                e, g = time_both(fn)
                cfg = f"page={page},splits={ns}"
                note = f"maxdiff_vs_first={diff:.1e}"
                R.add("fa4_fp8", cfg, "eager", b, s, e, nb, note)
                R.add("fa4_fp8", cfg, "graph", b, s, g, nb, note)
                if page == 16 and ns == 32:
                    R.add("fa4_vllm", cfg, "eager", b, s, e, nb, note)
                    R.add("fa4_vllm", cfg, "graph", b, s, g, nb, note)
                print(f"fa4 B={b:3d} S={s:6d} {cfg:18s} eager {e:.4f} graph {g:.4f} ms  {nb / g / 1e6:.0f} GB/s (graph)"
                      f"  {note}", flush=True)
                del out, fn
            del kp, vp, bt
        del q, k, v, q8, first
        torch.cuda.empty_cache()
        R.write()


def part_fa3(a, R):
    """12-02 (outside review B: FServe footing; plan_EN 12-02 "H100 budget test"): FlashAttention-3 FP8 decode on
    H100 (d4041, driver 545), where vLLM's CUDA 13 wheels (and their vllm_flash_attn FA3) cannot run. Upstream FA3
    3.0.1 from PyTorch's cu126 wheel index (abi3, /scratch/$USER/pylibs/fa3_cu126 on PYTHONPATH; kv4base untouched),
    called with the arguments vLLM 0.33's FlashAttentionImpl passes on an FP8 KV cache: E4M3 query (q_scale 1.0), NHD
    paged K / V, cu_seqlens_q = arange(B + 1), max_seqlen_q 1, per-sequence cache lengths, causal, (seq, kv head)
    descales expanded from one scale. Configurations: pages 16/32/64/128 x num_splits {0 = FA3's heuristic, 1, ..., 32};
    "fa3_vllm" = page 16 with vLLM's CUDA-graph setting (scheduler metadata from get_scheduler_metadata, num_splits
    32, vLLM's default cap flash_attn_max_num_splits_for_cuda_graph). Not vLLM's fork of FA3 (vllm-flash-attn): same
    kernel family, not the same build. Eager and CUDA-graph timed with this script's timer."""
    import importlib.metadata as md
    import inspect
    import flash_attn_interface as fai
    print("flash_attn_3", md.version("flash_attn_3") if _has(md, "flash_attn_3") else "?", "from", fai.__file__,
          "torch", torch.__version__, flush=True)
    sig = inspect.signature(fai.flash_attn_with_kvcache)
    print("flash_attn_with_kvcache", sig, flush=True)
    gsm = getattr(fai, "get_scheduler_metadata", None)
    one = torch.ones(1, 1, dtype=torch.float32, device="cuda")

    def make(q8, kp, vp, bt, b, s, ns, meta=None, mode=("varlen", False)):
        """mode = (q layout, contiguous descales). varlen: q (B, HQ, D) + cu_seqlens_q, as vLLM; batch: q (B, 1, HQ, D)."""
        varlen, contig = mode[0] == "varlen", mode[1]
        cu = torch.arange(b + 1, dtype=torch.int32, device="cuda")
        sl = torch.full((b,), s, dtype=torch.int32, device="cuda")
        d = torch.ones(b, HKV, dtype=torch.float32, device="cuda") if contig else one.expand(b, HKV)
        kw = dict(cache_seqlens=sl, page_table=bt, q_descale=d, k_descale=d, v_descale=d, softmax_scale=SM,
                  causal=True, num_splits=ns)
        if varlen:
            kw.update(cu_seqlens_q=cu, max_seqlen_q=1)
        if meta is not None:
            kw["scheduler_metadata"] = meta
        qq = q8 if varlen else q8.reshape(b, 1, HQ, D)

        def fn():  # returns the output (no copy inside the timed call)
            o = fai.flash_attn_with_kvcache(qq, kp, vp, **kw)
            return o[0] if isinstance(o, tuple) else o
        return fn

    def vllm_meta(b, s, page, ns, mode):
        if gsm is None:
            return None
        cu = torch.arange(b + 1, dtype=torch.int32, device="cuda")
        sl = torch.full((b,), s, dtype=torch.int32, device="cuda")
        kw = dict(cu_seqlens_q=cu) if mode[0] == "varlen" else {}
        return gsm(batch_size=b, max_seqlen_q=1, max_seqlen_k=s, num_heads_q=HQ, num_heads_kv=HKV, headdim=D,
                   cache_seqlens=sl, qkv_dtype=torch.float8_e4m3fn, page_size=page, causal=True, num_splits=ns, **kw)

    def setup(k, v, b, s, page):
        kp = paged_nhd(k.to(torch.float8_e4m3fn), b, s, page)
        vp = paged_nhd(v.to(torch.float8_e4m3fn), b, s, page)
        bt = torch.arange(b * (s // page), dtype=torch.int32, device="cuda").reshape(b, s // page)
        return kp, vp, bt

    # call form: vLLM's (varlen q, stride-0 expanded descales) first; the first form this FA3 build accepts is used
    # for every timing (printed). Then correctness against an FP32 reference on the same E4M3 q / K / V.
    mode = None
    for b, s in ((2, 4096), (1, 16384)):
        q, k, v = inputs(b, s)
        q8 = q.to(torch.float8_e4m3fn)
        k8, v8 = k.to(torch.float8_e4m3fn), v.to(torch.float8_e4m3fn)
        r8 = ref_attn(q8, k8, v8)
        rx = ref_attn(q, k8, v8)
        for page in (16, 64):
            kp, vp, bt = setup(k, v, b, s, page)
            for ns in (0, 4, 32):
                try:
                    if mode is None:
                        for m in (("varlen", False), ("varlen", True), ("batch", False), ("batch", True)):
                            try:
                                out = make(q8, kp, vp, bt, b, s, ns, mode=m)()
                                torch.cuda.synchronize()
                                mode = m
                                print(f"fa3 call form: q {m[0]}, descales {'contiguous' if m[1] else 'expanded'}",
                                      flush=True)
                                break
                            except Exception as ex:  # noqa: BLE001
                                print(f"fa3 call form {m} rejected: {str(ex).splitlines()[0][:160]}", flush=True)
                        if mode is None:
                            raise SystemExit("fa3: no call form works")
                    else:
                        out = make(q8, kp, vp, bt, b, s, ns, mode=mode)()
                    torch.cuda.synchronize()
                    print(f"fa3 B={b} S={s} page={page} splits={ns}: max|fa3 - ref(q e4m3)| "
                          f"{(out.float().reshape(r8.shape) - r8).abs().max().item():.2e}, max|ref(q e4m3) - ref(q exact)| "
                          f"{(r8 - rx).abs().max().item():.2e}, max|ref| {r8.abs().max().item():.2e}", flush=True)
                except SystemExit:
                    raise
                except Exception as ex:  # noqa: BLE001
                    print(f"fa3 B={b} S={s} page={page} splits={ns}: FAILED {str(ex).splitlines()[0][:200]}", flush=True)
            del kp, vp, bt
        del q, k, v, k8, v8
    torch.cuda.empty_cache()

    for shape in a.shapes.split(","):
        b, s = map(int, shape.split("x"))
        q, k, v = inputs(b, s)
        q8 = q.to(torch.float8_e4m3fn)
        nb = b * HKV * s * 256
        first = None
        for page in PAGES:
            kp, vp, bt = setup(k, v, b, s, page)
            cfgs = [(ns, None) for ns in FA4_SPLITS]
            if page == 16:
                try:
                    cfgs.append((32, vllm_meta(b, s, page, 32, mode)))
                except Exception as ex:  # noqa: BLE001
                    print(f"fa3 B={b} S={s}: get_scheduler_metadata FAILED {str(ex).splitlines()[0][:200]}", flush=True)
            for ns, meta in cfgs:
                fn = make(q8, kp, vp, bt, b, s, ns, meta=meta, mode=mode)
                try:
                    out = fn().reshape(b, HQ, D)
                    torch.cuda.synchronize()
                except Exception as ex:  # noqa: BLE001
                    print(f"fa3 B={b} S={s} page={page} splits={ns} meta={meta is not None}: FAILED "
                          f"{str(ex).splitlines()[0][:200]}", flush=True)
                    continue
                if first is None:
                    first = out.clone()
                diff = (out.float() - first.float()).abs().max().item()
                e, g = time_both(fn)
                cfg = f"page={page},splits={ns}" + (",meta" if meta is not None else "")
                note = f"maxdiff_vs_first={diff:.1e},q_{mode[0]}" + (",contig_descale" if mode[1] else "")
                impl = "fa3_vllm" if meta is not None else "fa3_fp8"
                R.add(impl, cfg, "eager", b, s, e, nb, note)
                R.add(impl, cfg, "graph", b, s, g, nb, note)
                print(f"{impl} B={b:3d} S={s:6d} {cfg:24s} eager {e:.4f} graph {g:.4f} ms  "
                      f"{nb / g / 1e6:.0f} GB/s (graph)  {note}", flush=True)
                del out, fn
            del kp, vp, bt
        del q, k, v, q8, first
        torch.cuda.empty_cache()
        R.write()


def _has(md, p):
    try:
        md.version(p)
        return True
    except Exception:  # noqa: BLE001
        return False


def merge(a):
    gtag = a.gpu_tag  # 12-02: H100 runs (default H200, as before)
    peak = PEAK_GBS[gtag]
    rows = []
    for part in ("ours", "paged", "fa4", "bitdecoding", "fa3"):
        p = ROOT / "results" / f"fa4_fp8_{gtag}_{a.tag}_{part}.csv"
        if p.exists():
            rows += list(csv.DictReader(open(p)))
        else:
            print("missing", p, flush=True)
    out = ROOT / "results" / f"fa4_fp8_{gtag}_{a.tag}.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print("wrote", out, flush=True)

    def best(impl, t, b, s):
        c = [(float(r["ms"]), r["config"]) for r in rows if r["impl"] == impl and r["timing"] == t
             and int(r["batch"]) == b and int(r["ctx"]) == s and r["ms"] != "nan"]
        return min(c) if c else (float("nan"), "")

    if any(r["impl"] == "paged_nvfp4" for r in rows):
        for t in ("graph", "eager"):
            print(f"\n[{t}] FINAL (paged, plugin kernels): best config each; ratios = best FP8 time / our time")
            print(f"{'shape':>10} {'p_nvfp4':>8} {'c1':>8} {'c2':>8} {'c_nvfp4':>8} {'xqa':>8} {'fa4':>8} {'best8':>8} "
                  f"{'b8/nv':>6} {'b8/c1':>6} {'b8/c2':>6} {'xqa/nv':>6} {'c1/c2':>6} {'pnv/cnv':>7} %peak(nv,c1,c2,fa4)"
                  f"  configs nv/c1/c2/xqa/fa4")
            for shape in a.shapes.split(","):
                b, s = map(int, shape.split("x"))
                nv, c1, c2, cn, xq, f4 = (best(i, t, b, s) for i in ("paged_nvfp4", "paged_k8", "paged_c2", "cuda_nvfp4",
                                                                      "xqa_fp8", "fa4_fp8"))
                b8 = min(xq[0], f4[0])
                pk = lambda ms, nb: nb * b * HKV * s / ms / 1e6 / peak
                print(f"{b:4d}x{s:<6d} {nv[0]:8.4f} {c1[0]:8.4f} {c2[0]:8.4f} {cn[0]:8.4f} {xq[0]:8.4f} {f4[0]:8.4f} "
                      f"{b8:8.4f} {b8 / nv[0]:6.3f} {b8 / c1[0]:6.3f} {b8 / c2[0]:6.3f} {xq[0] / nv[0]:6.3f} "
                      f"{c1[0] / c2[0]:6.3f} {nv[0] / cn[0]:7.3f} {pk(nv[0], 144):.0%},{pk(c1[0], 144):.0%},"
                      f"{pk(c2[0], 144):.0%},{pk(f4[0], 256):.0%}  {nv[1]}/{c1[1]}/{c2[1]}/{xq[1]}/{f4[1]}", flush=True)
    if any(r["impl"].startswith("fa3") for r in rows):  # 12-02: FA3 FP8 (H100 job; plan_EN 12-02 "H100 budget test")
        for t in ("graph", "eager"):
            print(f"\n[{t}] FA3 FP8 vs XQA FP8 vs ours (paged); ratios = FP8 time / our time (> 1: ours faster)")
            print(f"{'shape':>10} {'p_nvfp4':>8} {'c2':>8} {'xqa':>8} {'fa3':>8} {'fa3_vllm':>8} {'fa3/nv':>7} "
                  f"{'fa3v/nv':>7} {'xqa/nv':>7} {'fa3/c2':>7} {'fa3/xqa':>7} %peak(nv,c2,xqa,fa3,fa3v)  fa3 config")
            for shape in a.shapes.split(","):
                b, s = map(int, shape.split("x"))
                nv, c2, xq, f3, f3v = (best(i, t, b, s) for i in ("paged_nvfp4", "paged_c2", "xqa_fp8", "fa3_fp8",
                                                                   "fa3_vllm"))
                pk = lambda ms, nb: nb * b * HKV * s / ms / 1e6 / peak
                print(f"{b:4d}x{s:<6d} {nv[0]:8.4f} {c2[0]:8.4f} {xq[0]:8.4f} {f3[0]:8.4f} {f3v[0]:8.4f} "
                      f"{f3[0] / nv[0]:7.3f} {f3v[0] / nv[0]:7.3f} {xq[0] / nv[0]:7.3f} {f3[0] / c2[0]:7.3f} "
                      f"{f3[0] / xq[0]:7.3f} {pk(nv[0], 144):.0%},{pk(c2[0], 144):.0%},{pk(xq[0], 256):.0%},"
                      f"{pk(f3[0], 256):.0%},{pk(f3v[0], 256):.0%}  {f3[1]}", flush=True)
    if any(r["impl"] == "paged_nvfp4" and r["config"].startswith("rule=") for r in rows):
        # 12-02: ours at the split the plugin's fixed rule picks (no per-shape tuning) against the best FP8 kernel
        def at(impl, t, b, s, cfg):
            c = [float(r["ms"]) for r in rows if r["impl"] == impl and r["timing"] == t and r["config"] == cfg
                 and int(r["batch"]) == b and int(r["ctx"]) == s and r["ms"] != "nan"]
            return min(c) if c else float("nan")
        for t in ("graph", "eager"):
            print(f"\n[{t}] PLUGIN RULE (paged): ours at the plugin's split, ratios = best FP8 time / our time")
            print(f"{'shape':>10} {'rule':>5} {'nv_rule':>8} {'nv_best':>8} {'c1_rule':>8} {'c2_rule':>8} {'best8':>8} "
                  f"{'b8/nv_r':>7} {'b8/c1_r':>7} {'b8/c2_r':>7} {'r/b nv':>6}")
            for shape in a.shapes.split(","):
                b, s = map(int, shape.split("x"))
                cfg = f"rule={plugin_rule_splits(b)}"
                nr, c1r, c2r = (at(i, t, b, s, cfg) for i in ("paged_nvfp4", "paged_k8", "paged_c2"))
                nb = best("paged_nvfp4", t, b, s)[0]
                b8 = min(best("xqa_fp8", t, b, s)[0], best("fa4_fp8", t, b, s)[0])
                print(f"{b:4d}x{s:<6d} {plugin_rule_splits(b):5d} {nr:8.4f} {nb:8.4f} {c1r:8.4f} {c2r:8.4f} {b8:8.4f} "
                      f"{b8 / nr:7.3f} {b8 / c1r:7.3f} {b8 / c2r:7.3f} {nr / nb:6.3f}", flush=True)
    if any(r["impl"] == "bitdecoding" for r in rows):  # 11-28: BitDecoding Hopper INT4 against the plugin's kernels
        for t in ("graph", "eager"):
            print(f"\n[{t}] BitDecoding INT4 (68 B/row) vs paged NVFP4 (72 B/row), C2 and best FP8; ratios = its time / ours")
            print(f"{'shape':>10} {'bd_best':>8} {'bd_auto':>8} {'p_nvfp4':>8} {'c2':>8} {'best8':>8} {'bd/nv':>6} "
                  f"{'bd/c2':>6} {'bd/b8':>6} %peak(bd,nv)  bd config")
            for shape in a.shapes.split(","):
                b, s = map(int, shape.split("x"))
                bd = best("bitdecoding", t, b, s)
                ba = min([(float(r["ms"]), r["config"]) for r in rows if r["impl"] == "bitdecoding" and r["timing"] == t
                          and r["config"] == "splits=auto" and int(r["batch"]) == b and int(r["ctx"]) == s
                          and r["ms"] != "nan"] or [(float("nan"), "")])
                nv, c2 = best("paged_nvfp4", t, b, s), best("paged_c2", t, b, s)
                b8 = min(best("xqa_fp8", t, b, s)[0], best("fa4_fp8", t, b, s)[0])
                pk = lambda ms, nb: nb * b * HKV * s / ms / 1e6 / peak
                print(f"{b:4d}x{s:<6d} {bd[0]:8.4f} {ba[0]:8.4f} {nv[0]:8.4f} {c2[0]:8.4f} {b8:8.4f} {bd[0] / nv[0]:6.3f} "
                      f"{bd[0] / c2[0]:6.3f} {bd[0] / b8:6.3f} {pk(bd[0], 136):.0%},{pk(nv[0], 144):.0%}  {bd[1]}", flush=True)
    for t in ("graph", "eager"):
        print(f"\n[{t}] best config per implementation; ratios = time / time of ours (> 1: ours faster)")
        print(f"{'shape':>10} {'nvfp4':>8} {'k8':>8} {'xqa':>8} {'fa4':>8} {'fa4_vllm':>8} {'fa4/xqa':>8} "
              f"{'xqa/nv':>7} {'best8/nv':>8} {'xqa/k8':>7} {'best8/k8':>8} {'chg':>6}  fa4 config / xqa config")
        for shape in a.shapes.split(","):
            b, s = map(int, shape.split("x"))
            nv, k8_, xq, f4, f4v = (best(i, t, b, s) for i in ("cuda_nvfp4", "cuda_k8", "xqa_fp8", "fa4_fp8",
                                                                  "fa4_vllm"))
            b8 = min(xq[0], f4[0])
            print(f"{b:4d}x{s:<6d} {nv[0]:8.4f} {k8_[0]:8.4f} {xq[0]:8.4f} {f4[0]:8.4f} {f4v[0]:8.4f} "
                  f"{f4[0] / xq[0]:8.3f} {xq[0] / nv[0]:7.3f} {b8 / nv[0]:8.3f} {xq[0] / k8_[0]:7.3f} "
                  f"{b8 / k8_[0]:8.3f} {b8 / xq[0] - 1:+6.1%}  {f4[1]} / {xq[1]}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--part", choices=("ours", "paged", "fa4", "bitdecoding", "fa3"))
    p.add_argument("--merge", action="store_true")
    p.add_argument("--tag", default="v1")
    p.add_argument("--shapes", default=SHAPES)
    p.add_argument("--gpu-tag", default="H200", help="merge: which GPU's part files (12-02: H100)")
    a = p.parse_args()
    if a.merge:
        return merge(a)
    gpu = torch.cuda.get_device_name()
    commit = os.environ.get("KV4_COMMIT", "unset")
    print(gpu, "commit", commit, "part", a.part, flush=True)
    R = Rows(a.tag, gpu, commit)
    gtag = next((k for k in PEAK_GBS if k in gpu), "H200")  # 12-02: H100 runs get their own name (H200 as before)
    R.path = ROOT / "results" / f"fa4_fp8_{gtag}_{a.tag}_{a.part}.csv"
    try:
        {"ours": part_ours, "paged": part_paged, "fa4": part_fa4, "bitdecoding": part_bitdecoding,
         "fa3": part_fa3}[a.part](a, R)
    finally:
        R.write()


if __name__ == "__main__":
    main()

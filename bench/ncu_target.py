"""One decode call of one implementation, inside a profiler range, for Nsight Compute (11-10).

Question: are the 4-bit kernels (all near 25% of bandwidth) limited by waiting (serial
reconstruction and MMA leave the SM idle; overlap would help) or by the instruction issue budget
(the SM issues at full rate; only fewer instructions per value would help)?

    ncu --profile-from-start off ... python bench/ncu_target.py --impl ours_int4_tok
Implementations: ours_{bf16,fp8,int4_tok,int4a_tok,nvfp4,mxfp4}, fi_{bf16,fp8,nvfp4}, bd_int4,
                 xqa_p{16,64} (11-21, TRT-LLM XQA FP8 via FlashInfer),
                 uq_stock (11-22, vLLM 0.33's stock UltraQuant Triton decode; vLLM env, NVBIT_ENV=vllm).
    --time: no markers; time the call (L2 flushed, median of 50) and append a row to --time-csv.
"""
import argparse
import math

import torch

p = argparse.ArgumentParser()
p.add_argument("--impl", required=True)
p.add_argument("--batch", type=int, default=32)
p.add_argument("--ctx", type=int, default=16384)
p.add_argument("--time", action="store_true")
p.add_argument("--time-csv", default="results/nvbit_uq/uq_time_H200.csv")
p.add_argument("--loop", type=float, default=0, help="12-03: call back to back for this many seconds (clock sampling)")
p.add_argument("--kineto", action="store_true", help="12-03: one call under torch.profiler; print each kernel's grid, "
               "block, registers, shared memory, blocks and warps per SM and estimated occupancy")
p.add_argument("--sms", default="", help="12-03: with --time, comma-separated SM counts (0 = all, no green context); "
               "each count is timed on a stream of a torch.cuda green context with that many SMs")
args = p.parse_args()
B, S, HQ, HKV, D = args.batch, args.ctx, 32, 8, 128
sm = 1 / math.sqrt(D)
torch.manual_seed(0)
kind, fmt = args.impl.split("_", 1)

if kind == "ours":
    from bench.bench_decode import quantize_chunked
    from kv4_hopper.kernels import KERNELS
    q = torch.randn(B, HQ, D, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(B, HKV, S, D, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    seq = torch.full((B,), S, device="cuda", dtype=torch.int32)
    kq, vq = (k, v) if fmt == "bf16" else (quantize_chunked(k, fmt), quantize_chunked(v, fmt))
    fn = lambda K=KERNELS[fmt], q=q, kq=kq, vq=vq, seq=seq, sm=sm: K(q, kq, vq, seq, sm)  # noqa: E731
elif kind == "fi":
    from bench.bench_flashinfer import KV_DTYPE, make_wrapper, page_table
    page = 16
    indptr, indices, last = page_table([S] * B, page)
    npages = int(indptr[-1])
    q = torch.randn(B, HQ, D, device="cuda", dtype=torch.bfloat16)
    shape = (npages, HKV, page, D)
    kw = {}
    if fmt == "bf16":
        cache = (torch.randn(shape, device="cuda", dtype=torch.bfloat16),
                 torch.randn(shape, device="cuda", dtype=torch.bfloat16))
    elif fmt == "fp8":
        cache = (torch.randn(shape, device="cuda").to(torch.float8_e4m3fn),
                 torch.randn(shape, device="cuda").to(torch.float8_e4m3fn))
        kw = dict(k_scale=0.01, v_scale=0.01)
    else:
        one = torch.tensor(1.0).to(torch.float8_e4m3fn).view(torch.uint8).item()
        sf_shape = shape[:-1] + (D // 16,)
        cache = (torch.randint(0, 256, shape[:-1] + (D // 2,), device="cuda", dtype=torch.uint8),
                 torch.randint(0, 256, shape[:-1] + (D // 2,), device="cuda", dtype=torch.uint8))
        kw = dict(k_scale=0.01, v_scale=0.01,
                  kv_cache_sf=(torch.full(sf_shape, one, device="cuda", dtype=torch.uint8).view(torch.float8_e4m3fn),
                               torch.full(sf_shape, one, device="cuda", dtype=torch.uint8).view(torch.float8_e4m3fn)))
    w, resolved = make_wrapper("fa2", True, indptr, indices, last, HQ, HKV, D, page, KV_DTYPE[fmt])
    fn = lambda w=w, q=q, cache=cache, kw=kw: w.run(q, cache, **kw)  # noqa: E731
elif kind == "bd":
    from baselines.bitdecoding.build import load
    from bench.bench_bitdecoding import bd_inputs
    ext = load()
    q = torch.randn(B, 1, HQ, D, device="cuda", dtype=torch.float16)
    k = torch.randn(B, S, HKV, D, device="cuda", dtype=torch.float16)
    v = torch.randn_like(k)
    kp, kpar, vp, vpar, cu = bd_inputs(k, v)
    ext.pack(k.reshape(B * S, HKV, D), kp, kpar, v.reshape(B * S, HKV, D), vp, vpar, cu, S)
    fn = lambda ext=ext, q=q, k=k, kp=kp, kpar=kpar, v=v, vp=vp, vpar=vpar, sm=sm: ext.fwd(q, k, kp, kpar, v, vp, vpar, sm, 0)  # noqa: E731
elif kind == "kside":  # K-side CUDA prototype, fmt = v1 / v2 (kv4_hopper/cuda/kside.cu); best H200 config splits=4, nst=3
    from bench.kside_proto import inputs
    from kv4_hopper.cuda import kside
    e = kside.ext()
    _, _, kp, ks, qp, k0 = inputs(B, S)
    var = {"v1": 0, "v2": 1, "v4": 2}[fmt]
    fn = lambda e=e, kp=kp, ks=ks, qp=qp, k0=k0, sm=sm, var=var: e.kside(kp, ks, qp, k0, sm, 4, 3, None, var)  # noqa: E731
elif kind == "cuda":  # full CUDA decode kernels (11-10 night): cuda_int4a, cuda_nvfp4, cuda_mxfp4; splits=1, nst=2
    from kv4_hopper.formats import quantize as _q
    from bench.bench_decode import quantize_chunked as _qc
    q = torch.randn(B, HQ, D, device="cuda")
    k = torch.randn(B, HKV, S, D, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    if fmt == "int4a":
        from kv4_hopper.cuda import decode_int4 as di
        kq, vq = _qc(k, "int4a_tok", chunk=1), _qc(v, "int4a_tok", chunk=1)
        cache = di.prepare(kq, vq)
        qp, qc = di.prep_q(q, HKV)
        e = di.ext()
        fn = lambda e=e, cache=cache, qp=qp, qc=qc, sm=sm: e.decode_int4(*cache, qp, qc, sm, 1, 2, True)  # noqa: E731
    else:
        from kv4_hopper.cuda import decode_fp4 as df
        kq, vq = _qc(k, fmt, chunk=1), _qc(v, fmt, chunk=1)
        a = df.args_for(kq, vq, sm)
        qh = df.prep_q(q, HKV)
        e = df.ext()
        fn = lambda e=e, a=a, qh=qh: e.decode_fp4(*a[0], qh, a[1], a[2], a[3], a[4], 1, 2, a[5])  # noqa: E731
    del k, v
elif kind == "k8":  # 11-21: C1 prototype (K on FP8 tensor cores), kv4_hopper/cuda/decode_fp4_k8.cu; splits = 1
    from bench.bench_decode import quantize_chunked as _qc
    from kv4_hopper.cuda import decode_fp4_k8 as k8m
    q = torch.randn(B, HQ, D, device="cuda")
    k = torch.randn(B, HKV, S, D, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    c8, smul8, omul8 = k8m.args_for(_qc(k, "nvfp4_g32", chunk=1), _qc(v, "nvfp4", chunk=1), sm)
    q8, qs = k8m.prep_q8(q, HKV)
    e = k8m.ext()
    fn = lambda e=e, c8=c8, q8=q8, smul8=smul8, qs=qs, omul8=omul8: e.decode_k8(*c8, q8, smul8 * qs, omul8, 1)  # noqa: E731
    del k, v
elif kind == "xqa":  # 11-21: TRT-LLM's FP8 decode (XQA) through FlashInfer, as bench/xqa_compare.py calls it; fmt = p<page>
    from flashinfer.decode import xqa_batch_decode_with_kv_cache
    page = int(fmt[1:])
    q = torch.randn(B, HQ, D, device="cuda", dtype=torch.bfloat16)
    k8 = torch.randn(B * (S // page), HKV, page, D, device="cuda").to(torch.float8_e4m3fn)  # HND pages
    v8 = torch.randn_like(k8, dtype=torch.float32).to(torch.float8_e4m3fn)
    cache = (k8, v8)
    ws = torch.zeros(512 * 2**20, dtype=torch.uint8, device="cuda")
    bt = torch.arange(B * (S // page), dtype=torch.int32, device="cuda").reshape(B, S // page)
    sl = torch.full((B,), S, dtype=torch.uint32, device="cuda")
    out = torch.empty(B, HQ, D, dtype=torch.bfloat16, device="cuda")
    fn = lambda q=q, cache=cache, ws=ws, bt=bt, sl=sl, S=S, sm=sm, out=out: xqa_batch_decode_with_kv_cache(  # noqa: E731
                                                q, cache, ws, bt, sl, S, bmm1_scale=sm, bmm2_scale=1.0, out=out, kv_layout="HND")
elif kind == "ref":  # 12-03: read-only reference for --sms: a BF16 sum over the bytes of the NVFP4 cache (ref_read)
    xr = torch.randn(B * HKV * S * 2 * 72 // 2, device="cuda", dtype=torch.bfloat16)
    fn = lambda xr=xr: xr.sum()  # noqa: E731
elif kind == "uq":  # 11-22: vLLM 0.33 stock UltraQuant decode, called as UltraQuantAttentionImpl._decode_attention
    # does on NVIDIA (FlyDSL is ROCm-only): ultraquant_unified_attention -> q @ PiT, FP8 cast, 3D split-KV Triton
    # kernel (16 segments), reduce_segments. Cache filled by vLLM's own store kernel (K Hadamard-rotated).
    from vllm.v1.attention.ops.ultraquant.format import slot_size
    from vllm.v1.attention.ops.ultraquant.triton_dequant import ultraquant_full_dequant_kv
    from vllm.v1.attention.ops.ultraquant.triton_store import ultraquant_store
    from vllm.v1.attention.ops.ultraquant.triton_unified_attention import _get_pit, ultraquant_unified_attention
    page = 64  # UltraQuantAttentionBackend.get_preferred_block_size
    npages = B * S // page
    cache = torch.zeros(npages, page, HKV, slot_size(D), device="cuda", dtype=torch.uint8)
    pit = _get_pit(D, torch.device("cuda"), torch.float32)
    for b0 in range(B):  # one sequence at a time keeps the BF16 staging small
        kb = torch.randn(S, HKV, D, device="cuda", dtype=torch.bfloat16)
        vb = torch.randn_like(kb)
        ultraquant_store(kb, vb, cache, torch.arange(b0 * S, (b0 + 1) * S, device="cuda", dtype=torch.int64), PiT=pit)
    del kb, vb
    q = torch.randn(B, HQ, D, device="cuda", dtype=torch.bfloat16)
    bt = torch.arange(npages, dtype=torch.int32, device="cuda").reshape(B, S // page)
    sl = torch.full((B,), S, dtype=torch.int32, device="cuda")
    qsl = torch.arange(B + 1, dtype=torch.int32, device="cuda")
    out = torch.empty(B, HQ, D, dtype=torch.bfloat16, device="cuda")
    fn = lambda q=q, cache=cache, bt=bt, sl=sl, qsl=qsl, sm=sm, pit=pit, out=out, S=S: ultraquant_unified_attention(query=q, kv_cache=cache, block_table=bt, seq_lens=sl,  # noqa: E731
                                              query_start_loc=qsl, scale=sm, PiT=pit, output=out, max_query_len=1,
                                              max_seq_len=S, sinks=None, sliding_window=None)
    # sanity: sequences 0 and 1 against vLLM's own dequant + FP32 attention (q rotated and cast to E4M3, as the
    # kernel sees it)
    fn()
    kd = torch.empty(2, HKV, S, D, device="cuda", dtype=torch.bfloat16)
    vd = torch.empty_like(kd)
    ultraquant_full_dequant_kv(cache, bt[:2].contiguous(), kd, vd, S)
    q8 = (q[:2].float() @ pit).to(torch.float8_e4m3fn).float().view(2, HKV, HQ // HKV, D)
    sc = torch.einsum("bhgd,bhsd->bhgs", q8, kd.float()) * sm
    ref = torch.einsum("bhgs,bhsd->bhgd", sc.softmax(-1), vd.float()).reshape(2, HQ, D)
    rel = ((out[:2].float() - ref).norm() / ref.norm()).item()
    print(f"uq sanity: relative L2 error {rel:.3e}, max |out - ref| {(out[:2].float() - ref).abs().max().item():.3e}, "
          f"ref max {ref.abs().max().item():.3e}: {'ok' if rel < 5e-2 else 'MISMATCH'}", flush=True)
    del kd, vd, sc
else:
    raise SystemExit(f"unknown impl {args.impl}")

if kind == "ours":
    from kv4_hopper.formats import FORMATS
    nbytes = B * S * HKV * 2 * FORMATS[fmt].bytes_per_row(D)
elif kind == "kside":
    nbytes = B * HKV * S * 66  # K only: codes + fp16 scale
elif kind == "cuda":
    nbytes = B * HKV * S * 2 * {"int4a": 68, "nvfp4": 72, "mxfp4": 68}[fmt]
elif kind == "k8":
    nbytes = B * HKV * S * 140  # K 64 + 4, V 64 + 8
elif kind == "xqa":
    nbytes = B * HKV * S * 2 * D  # FP8 K and V, no scales
elif kind == "ref":
    nbytes = xr.numel() * xr.element_size()
elif kind == "uq":
    nbytes = B * HKV * S * slot_size(D)  # 136 B per token and head: K, V codes 64 + 64, E8M0 scales 4 + 4
elif kind == "fi":
    nbytes = sum(t.numel() * t.element_size() for t in cache) + sum(
        t.numel() * t.element_size() for t in kw.get("kv_cache_sf", ()))
else:
    nbytes = sum(t.numel() * t.element_size() for t in (kp, kpar, vp, vpar))


def mark(text):
    """Marker in stdout between NVBit's own printf output (11-10, bench/nvbit_summary.py): flush C stdio first,
    then write straight to fd 1, so the order in the log is the order of events."""
    import ctypes
    import os
    ctypes.CDLL(None).fflush(None)
    os.write(1, (text + "\n").encode())


for _ in range(3):  # compile / JIT / autotune outside the profiled range
    fn()
torch.cuda.synchronize()
if args.kineto:  # 12-03: launch records of one call (the profiler reports the occupancy limits of each kernel)
    import json
    import tempfile
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    path = tempfile.mktemp(suffix=".json")
    prof.export_chrome_trace(path)
    keys = ("grid", "block", "registers per thread", "shared memory", "blocks per SM", "warps per SM",
            "est. achieved occupancy %")
    for ev in json.load(open(path))["traceEvents"]:
        if ev.get("cat") == "kernel":
            ka = ev.get("args", {})
            print(f"KINETO impl={args.impl} B={B} S={S} kernel={ev.get('name', '')[:90]} "
                  + " ".join(f"{k.replace(' ', '_')}={ka.get(k)}" for k in keys), flush=True)
    raise SystemExit(0)
if args.loop > 0:  # back-to-back calls, as in the timing loops, while nvidia-smi samples the SM clock
    import time
    n, t0 = 0, time.time()
    print(f"LOOP_BEGIN {t0:.3f}", flush=True)
    while time.time() - t0 < args.loop:
        for _ in range(100):
            fn()
        torch.cuda.synchronize()
        n += 100
    t1 = time.time()
    print(f"LOOP_END {t1:.3f} calls={n} ms_per_call={(t1 - t0) * 1e3 / n:.4f}", flush=True)
    raise SystemExit(0)
if args.time:  # same timing as bench/bench_flashinfer.py (L2 flushed before each call, median of 50)
    import csv
    import os
    flush = torch.empty(256 * 2**20, dtype=torch.int8, device="cuda")
    gpu = torch.cuda.get_device_name()
    sms_list = [int(x) for x in args.sms.split(",")] if args.sms else [None]
    for nsm in sms_list:
        gc = None
        if nsm:  # 12-03: restrict this count's calls to nsm SMs (green context stream)
            from torch.cuda.green_contexts import GreenContext
            gc = GreenContext(num_sms=nsm)
            st = gc.Stream()
        else:
            st = torch.cuda.current_stream()
        torch.cuda.synchronize()
        with torch.cuda.stream(st):
            for _ in range(3):
                fn()
            times = []
            for _ in range(50):
                flush.zero_()
                # not a / b: the cuda_nvfp4 lambda reads the global `a` (its argument tuple)
                ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                ev0.record()
                fn()
                ev1.record()
                torch.cuda.synchronize()
                times.append(ev0.elapsed_time(ev1))
        torch.cuda.synchronize()
        ms = sorted(times)[len(times) // 2]
        gbs = nbytes / ms / 1e6
        frac = gbs / 4800 if "H200" in gpu else float("nan")
        tag = f" sms={nsm or 'all'}" if args.sms else ""
        print(f"TIME impl={args.impl} B={B} S={S}{tag} ms={ms:.4f} GB/s={gbs:.0f} peak_frac={frac:.3f} gpu={gpu}",
              flush=True)
        os.makedirs(os.path.dirname(args.time_csv) or ".", exist_ok=True)
        new = not os.path.exists(args.time_csv)
        with open(args.time_csv, "a", newline="") as fh:
            cw = csv.writer(fh)  # not w / f: the fi_* lambda reads the global `w` (its FlashInfer wrapper)
            if new:
                cw.writerow(["impl", "batch", "ctx", "ms", "gbs", "peak_frac", "gpu", "host", "job", "commit"]
                            + (["sms"] if args.sms else []))
            cw.writerow([args.impl, B, S, round(ms, 4), round(gbs), round(frac, 3), gpu, os.uname().nodename,
                        os.environ.get("SLURM_JOB_ID", ""), os.environ.get("KV4_COMMIT", "")]
                       + ([nsm or 0] if args.sms else []))
        del gc
    raise SystemExit(0)
mark(f"==KV4 BEGIN impl={args.impl} B={B} S={S} HKV={HKV} D={D} bytes={nbytes}")
torch.cuda.profiler.start()
fn()
torch.cuda.synchronize()
torch.cuda.profiler.stop()
mark("==KV4 END")
print(f"profiled {args.impl} B={B} S={S}", flush=True)

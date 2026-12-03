"""11-22: decode speed when many requests share prefix pages (docs/shared_prefix_log.md; FlashInfer issue #9602).

Block tables where B sequences share their first P 64-token pages (the same page ids in every row) and then have
private suffix pages. Times, in one job, our paged NVFP4 (decode_fp4_paged), our paged K8 (decode_k8_paged, the
KV4_K8 path, G = 4) and XQA FP8 (flashinfer xqa_batch_decode_with_kv_cache, HND pages 32 / 64 / 128, as
bench/k8_proto.py) with the same timer (bench.bench_decode.timeit, cold L2) plus a warm-L2 time (no flush).
Llama-3.1-8B heads (32 q / 8 kv, d 128).

All pages come from one pool of 2M tokens (512 x 4096 random K/V), quantized once per format and laid out in a
shuffled physical order; a config uses the first `unique` logical pages of the pool. Page contents do not affect the
memory traffic, so the pool is shared by all configs.

    python bench/shared_prefix.py --tag v1
"""
import argparse
import csv
import math
import os
import socket
from pathlib import Path

import torch

from bench.bench_decode import PEAK_GBS, quantize_chunked, timeit
from kv4_hopper.cuda import decode_fp4 as df
from kv4_hopper.cuda import decode_fp4_k8 as k8
from kv4_hopper.cuda import merge as mg

HQ, HKV, D, G = 32, 8, 128, 4
SM = 1 / math.sqrt(D)
POOL_SEQ, POOL_NSEQ = 4096, 512          # 2M tokens = 32768 pages of 64 tokens
XQA_PAGES = (32, 64, 128)
BPT = {"nvfp4": 144, "k8": 140, "xqa": 256}  # bytes per token and kv head the kernel reads (k8: 256 pad bytes unread)


def timeit_warm(fn, warmup=5, reps=50) -> float:
    """bench_decode.timeit without the L2 flush (median ms)."""
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        torch.cuda.synchronize()
        times.append(a.elapsed_time(b))
    return sorted(times)[len(times) // 2]


def logical_table(b, ctx, shared_tok, page):
    """(b, ctx // page) logical pool page indices: shared prefix pages 0..ns-1 in every row, then private pages."""
    ns, npv = shared_tok // page, (ctx - shared_tok) // page
    rows = [torch.cat([torch.arange(ns), ns + i * npv + torch.arange(npv)]) for i in range(b)]
    return torch.stack(rows).cuda(), ns + b * npv


def build_pools():
    torch.manual_seed(0)
    k = torch.randn(POOL_NSEQ, HKV, POOL_SEQ, D, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    lens = [POOL_SEQ] * POOL_NSEQ
    vq = quantize_chunked(v, "nvfp4", chunk=16)
    kq = quantize_chunked(k, "nvfp4", chunk=16)
    c, smul, omul, nbk, nbv, mx = df.args_for(kq, vq, SM)
    pg, bt, _ = df.pack_pages(c, lens, seed=1, poison=False, shuffle=True)
    nv = dict(pages=pg, ids=bt.flatten().long(), args=(smul, omul, nbk, nbv))
    del c, kq
    kq8 = quantize_chunked(k, "nvfp4_g32", chunk=16)
    c8, smul8, omul8 = k8.args_for(kq8, vq, SM)
    pg8, bt8, _ = k8.pack_pages_k8(c8, lens, seed=2, poison=False, shuffle=True)
    kk8 = dict(pages=pg8, ids=bt8.flatten().long(), args=(smul8, omul8))
    del c8, kq8, vq
    torch.cuda.empty_cache()
    xq = {}
    g = torch.Generator().manual_seed(3)
    for page in XQA_PAGES:
        n = POOL_NSEQ * POOL_SEQ // page
        perm = torch.randperm(n, generator=g).cuda()
        pools = []
        for x in (k, v):
            lp = x.to(torch.float8_e4m3fn).reshape(POOL_NSEQ, HKV, POOL_SEQ // page, page, D).permute(0, 2, 1, 3, 4)
            pool = torch.empty(n, HKV, page, D, dtype=torch.float8_e4m3fn, device="cuda")
            pool[perm] = lp.reshape(n, HKV, page, D)
            pools.append(pool)
            del lp
        xq[page] = dict(pages=tuple(pools), ids=perm.long())
    del k, v
    torch.cuda.empty_cache()
    return nv, kk8, xq


def runners(b, ctx, shared_tok, q, nv, kk8, xq, ws, diag=False):
    """({impl: (fn(splits), unique tokens)}, XQA output buffer) for one config (XQA ignores splits)."""
    ef, ek, em = df.ext(), k8.ext(), mg.ext()
    qh = mg.prep_q_rot(q, HKV, False)
    q8, qs, _ = ek.prep_q8(qh)
    qb = q.to(torch.bfloat16).contiguous()
    sl = torch.full((b,), ctx, dtype=torch.int32, device="cuda")
    out = {}
    lt, uniq = logical_table(b, ctx, shared_tok, 64)
    btn = nv["ids"][lt].to(torch.int32).contiguous()
    smul, omul, nbk, nbv = nv["args"]
    out["nvfp4"] = (lambda sp: em.merge(*ef.decode_fp4_paged(nv["pages"], btn, sl, qh, smul, omul, nbk, nbv, sp,
                                                             False, 0, G)), uniq * 64)
    if diag:  # 11-22: paged DIAG 1 (no reconstruction) and 2 (no MMAs); timings only, outputs wrong by design
        for name, dg in (("nvfp4_noreco", 1), ("nvfp4_nomma", 2)):
            out[name] = (lambda sp, dg=dg: em.merge(*ef.decode_fp4_paged(nv["pages"], btn, sl, qh, smul, omul, nbk, nbv,
                                                                         sp, False, dg, G)), uniq * 64)
    btk = kk8["ids"][lt].to(torch.int32).contiguous()
    smul8, omul8 = kk8["args"]
    out["k8"] = (lambda sp: em.merge(*ek.decode_k8_paged(kk8["pages"], btk, sl, q8, qs, smul8, omul8, sp, G)),
                 uniq * 64)
    from flashinfer.decode import xqa_batch_decode_with_kv_cache
    slx = torch.full((b,), ctx, dtype=torch.uint32, device="cuda")
    ob = torch.empty(b, HQ, D, dtype=torch.bfloat16, device="cuda")
    for page in XQA_PAGES:
        ltp, up = logical_table(b, ctx, shared_tok, page)
        btx = xq[page]["ids"][ltp].to(torch.int32).contiguous()
        kv = xq[page]["pages"]
        out[f"xqa_p{page}"] = (lambda sp, btx=btx, kv=kv: xqa_batch_decode_with_kv_cache(
            qb, kv, ws, btx, slx, ctx, bmm1_scale=SM, bmm2_scale=1.0, out=ob, kv_layout="HND"), up * page)
    return out, ob


def sanity(nv, kk8, xq, ws):
    """All rows share every page and have the same q -> every row's output must equal row 0's; no NaN; and ours vs
    XQA on the same underlying K/V (different 4-bit / FP8 rounding) for scale."""
    b, ctx = 4, 4096
    q = torch.randn(1, HQ, D, device="cuda").expand(b, HQ, D).contiguous()
    r, ob = runners(b, ctx, ctx, q, nv, kk8, xq, ws)
    ok, outs = True, {}
    for impl, (fn, _) in r.items():
        if impl in ("nvfp4", "k8"):
            o = fn(4)
        else:
            fn(None)
            o = ob
        o = o.float().reshape(b, -1).clone()
        outs[impl] = o
        nan = bool(torch.isnan(o).any())
        same = (o - o[0:1]).abs().max().item()
        good = not nan and same == 0.0
        ok &= good
        print(f"sanity {impl}: NaN {nan}, max |row - row0| {same:.2e} -> {'ok' if good else 'FAIL'}", flush=True)
    a, x = outs["nvfp4"], outs["xqa_p64"]
    print(f"sanity nvfp4 vs xqa_p64 (same K/V, different rounding): max abs {(a - x).abs().max().item():.2e}, "
          f"out max {x.abs().max().item():.2e}; k8 vs xqa_p64 {(outs['k8'] - x).abs().max().item():.2e}", flush=True)
    return ok


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="v1")
    p.add_argument("--batch", default="8,32,64")
    p.add_argument("--ctx", default="16384,32768")
    p.add_argument("--share", default="0,0.5,0.9")
    p.add_argument("--diag", action="store_true", help="also time paged DIAG 1 / 2 variants of NVFP4")
    args = p.parse_args()
    gpu = torch.cuda.get_device_name()
    peak = next((v for kk, v in PEAK_GBS.items() if kk in gpu), float("nan"))
    commit = os.environ.get("KV4_COMMIT", "unset")
    import flashinfer
    print(gpu, "node", socket.gethostname(), "commit", commit, "flashinfer", flashinfer.__version__,
          "timer cold (bench_decode.timeit, KV4_FLUSH=%s) + warm (no flush)" % os.environ.get("KV4_FLUSH", "write"),
          flush=True)
    ws = torch.zeros(512 * 2**20, dtype=torch.uint8, device="cuda")  # XQA workspace
    nv, kk8, xq = build_pools()
    print("pools built", flush=True)
    sanity(nv, kk8, xq, ws)
    rows = []
    for b in map(int, args.batch.split(",")):
        for ctx in map(int, args.ctx.split(",")):
            base = {}
            for f in map(float, args.share.split(",")):
                npg = ctx // 64
                shared_pg = int(round(f * npg / 2)) * 2
                shared_tok = shared_pg * 64
                torch.manual_seed(b * 7 + ctx)
                q = torch.randn(b, HQ, D, device="cuda")
                splits = [sp for sp in (1, 2, 4, 8, 16, 32, 64) if ctx % (sp * 256) == 0 and sp * HKV * b <= 32768]
                res = {}
                for impl, (fn, utok) in runners(b, ctx, shared_tok, q, nv, kk8, xq, ws, args.diag)[0].items():
                    if not impl.startswith("xqa"):
                        tc, sp = min((timeit(lambda: fn(s)), s) for s in splits)
                        tw = timeit_warm(lambda: fn(sp))
                    else:
                        tc, sp, tw = timeit(lambda: fn(None)), "", timeit_warm(lambda: fn(None))
                    bpt = BPT[impl.split("_")[0]]
                    lmb, umb = b * ctx * HKV * bpt / 1e6, utok * HKV * bpt / 1e6
                    res[impl] = tc
                    rows.append(dict(gpu=gpu, commit=commit, tag=args.tag, batch=b, ctx=ctx, share=f,
                                     shared_tokens=shared_tok, unique_tokens=utok, impl=impl,
                                     page=impl[5:] if impl.startswith("xqa") else 64, splits=sp,
                                     ms_cold=f"{tc:.4f}", ms_warm=f"{tw:.4f}", logical_MB=f"{lmb:.1f}",
                                     unique_MB=f"{umb:.1f}", gbs_logical_cold=f"{lmb / tc:.0f}",
                                     gbs_unique_cold=f"{umb / tc:.0f}", peak_frac_unique_cold=f"{umb / tc / peak:.3f}",
                                     gbs_logical_warm=f"{lmb / tw:.0f}", gbs_unique_warm=f"{umb / tw:.0f}"))
                if f == 0:
                    base = dict(res)
                xb = min(res[f"xqa_p{pg}"] for pg in XQA_PAGES)
                sp_txt = "  ".join(f"{i} x{base[i] / res[i]:.2f}" for i in res if i in base)
                print(f"B={b:3d} ctx={ctx:6d} share={f:.1f} ({shared_tok} tok)  nvfp4 {res['nvfp4']:.4f}  "
                      f"k8 {res['k8']:.4f}  " + (f"noreco {res['nvfp4_noreco']:.4f}  nomma {res['nvfp4_nomma']:.4f}  " if args.diag else "") + f"xqa_p64 {res['xqa_p64']:.4f}  xqa_best {xb:.4f}  "
                      f"| xqa64/nvfp4 {res['xqa_p64'] / res['nvfp4']:.2f}  xqa64/k8 {res['xqa_p64'] / res['k8']:.2f}  "
                      f"xqabest/k8 {xb / res['k8']:.2f}  | speedup vs share 0: {sp_txt}", flush=True)
                torch.cuda.empty_cache()
    gtag = next((kk for kk in PEAK_GBS if kk in gpu), gpu.replace(" ", "_"))
    out = Path(__file__).resolve().parent.parent / "results" / f"shared_prefix_{gtag}_{args.tag}.csv"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()

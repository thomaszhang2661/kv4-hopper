"""12-03 step 0 of the head-dim-256 extension (docs/prereg_hd256_step0_12-03.md), part K: how fast are the existing
SM90 decode paths at head dim 256?

Times, in one job on one H200 SXM, FlashInfer's SM90 decode kernels on a paged cache with the heads of the current
D = 256 models (one GPU, TP 1):
  qwen35   Qwen3.5/3.6/3.8-27B: 24 query, 4 KV heads, D 256 (G = 6)
  qnext    Qwen3-Next-80B-A3B:  16 query, 2 KV heads, D 256 (G = 8)
Implementations (as in the FlashInfer PR #10152 benchmark, generalized to these heads):
  xqa_fp8   xqa_batch_decode_with_kv_cache, FP8 E4M3 cache HND, bf16 query (as vLLM calls it on SM90),
            pages 16 / 32 / 64 / 128, enable_pdl default (on for SM90) and False
  fa2_fp8   BatchDecodeWithPagedKVCacheWrapper(backend="fa2"), FP8 cache, pages 16 / 64, use_tensor_cores F / T
  fa2_nvfp4 same wrapper, NVFP4 cache (packed E2M1 + E4M3 scale per 16, kv_cache_sf): the path vLLM's nvfp4 KV
            dtype (#60620) takes on SM90
Timer: flashinfer.testing.bench_gpu_time with CUDA graphs (the PR benchmark's timer), median; each shape runs
--rounds rounds, the order of the three groups rotates each round, reported time = median over rounds.
Bandwidth = bytes of K and V read / time, against the H200 spec sheet (4.8 TB/s).
Correctness: once per shape, XQA (page 64, PDL off) vs fa2 FP8 (page 64) on the same FP8 cache, max abs diff.
Configs that fail to build or run are printed once and skipped (a missing kernel is a result).

    python bench/hd256_kernels.py --tag v1 [--heads qwen35,qnext] [--shapes 1x16384,...] [--rounds 3]
"""
import argparse
import csv
import math
import os
import statistics
from pathlib import Path

import torch

HEADS = {"qwen35": (24, 4), "qnext": (16, 2)}
D = 256
SHAPES = "1x16384,1x65536,8x16384,8x65536,32x16384,32x32768,32x65536"
XQA_PAGES = (16, 32, 64, 128)
FA2_PAGES = (16, 64)
PEAK_GBS = 4800.0  # H200 HBM3e spec sheet
SCALE = 4.0 / 2688


def fp8_bytes(b, s, hkv):
    return b * hkv * s * D * 2


def nvfp4_bytes(b, s, hkv):
    return b * hkv * s * (D // 2 + D // 16) * 2


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="v1")
    p.add_argument("--heads", default="qwen35,qnext")
    p.add_argument("--shapes", default=SHAPES)
    p.add_argument("--rounds", type=int, default=3)
    a = p.parse_args()

    import flashinfer
    from flashinfer.decode import BatchDecodeWithPagedKVCacheWrapper, xqa_batch_decode_with_kv_cache
    from flashinfer.testing import bench_gpu_time

    gpu = torch.cuda.get_device_name()
    commit = os.environ.get("KV4_COMMIT", "unset")
    print(f"{gpu} commit {commit} flashinfer {flashinfer.__version__} torch {torch.__version__}", flush=True)
    dev = "cuda"
    xqa_ws = torch.zeros(512 * 2**20, dtype=torch.uint8, device=dev)
    fa2_ws = torch.zeros(512 * 2**20, dtype=torch.uint8, device=dev)
    failed = set()

    def tm(fn):
        return statistics.median(bench_gpu_time(fn, use_cuda_graph=True))

    def note_fail(key, e):
        if key not in failed:
            failed.add(key)
            print(f"  FAIL {key}: {type(e).__name__}: {str(e).splitlines()[0][:200] if str(e) else ''}", flush=True)

    rows = []
    for hname in a.heads.split(","):
        hq, hkv = HEADS[hname]
        sm = 1.0 / math.sqrt(D)
        for shape in a.shapes.split(","):
            b, s = map(int, shape.split("x"))
            torch.manual_seed(0)
            q = torch.randn(b, hq, D, device=dev, dtype=torch.bfloat16)
            out = torch.empty_like(q)

            def fp8_cache(page):
                npg = s // page
                kp = torch.randn(b * npg, hkv, page, D, device=dev, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
                vp = torch.randn(b * npg, hkv, page, D, device=dev, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
                return kp, vp

            def xqa_fn(kp, vp, page, pdl):
                npg = s // page
                bt = torch.arange(b * npg, dtype=torch.int32, device=dev).view(b, npg)
                sl = torch.full((b,), s, dtype=torch.uint32, device=dev)
                kw = {} if pdl is None else {"enable_pdl": pdl}
                return lambda: xqa_batch_decode_with_kv_cache(q, (kp, vp), xqa_ws, bt, sl, s, bmm1_scale=sm,
                                                             bmm2_scale=1.0, out=out, kv_layout="HND", **kw)

            def fa2_fn(fmt, page, tc):
                npg = s // page
                total = b * npg
                shp = (total, hkv, page, D)
                if fmt == "fp8":
                    kc = torch.randn(shp, device=dev, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
                    vc = torch.randn(shp, device=dev, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
                    kvd, extra = torch.float8_e4m3fn, {}
                else:
                    kc = torch.randint(0, 256, shp[:-1] + (D // 2,), device=dev, dtype=torch.uint8)
                    vc = torch.randint(0, 256, shp[:-1] + (D // 2,), device=dev, dtype=torch.uint8)
                    one = torch.tensor(1.0).to(torch.float8_e4m3fn).view(torch.uint8).item()
                    sf = shp[:-1] + (D // 16,)
                    ksf = torch.full(sf, one, device=dev, dtype=torch.uint8).view(torch.float8_e4m3fn)
                    vsf = torch.full(sf, one, device=dev, dtype=torch.uint8).view(torch.float8_e4m3fn)
                    kvd, extra = torch.uint8, {"kv_cache_sf": (ksf, vsf)}
                indptr = torch.arange(0, total + 1, npg, dtype=torch.int32, device=dev)
                indices = torch.arange(total, dtype=torch.int32, device=dev)
                last = torch.full((b,), page, dtype=torch.int32, device=dev)
                w = BatchDecodeWithPagedKVCacheWrapper(fa2_ws, "HND", use_cuda_graph=True, use_tensor_cores=tc,
                                                       paged_kv_indptr_buffer=indptr, paged_kv_indices_buffer=indices,
                                                       paged_kv_last_page_len_buffer=last, backend="fa2")
                w.plan(indptr, indices, last, hq, hkv, D, page, q_data_type=torch.bfloat16, kv_data_type=kvd,
                       o_data_type=torch.bfloat16)
                return lambda: w.run(q, (kc, vc), k_scale=SCALE, v_scale=SCALE, out=out, **extra), (kc, vc)

            # correctness, once per shape: XQA vs fa2 FP8 on the same FP8 cache (page 64)
            if s % 64 == 0:
                try:
                    kp, vp = fp8_cache(64)
                    xqa_fn(kp, vp, 64, False)()
                    xo = out.float().clone()
                    npg = s // 64
                    indptr = torch.arange(0, b * npg + 1, npg, dtype=torch.int32, device=dev)
                    w = BatchDecodeWithPagedKVCacheWrapper(fa2_ws, "HND", backend="fa2", use_tensor_cores=True)
                    w.plan(indptr, torch.arange(b * npg, dtype=torch.int32, device=dev),
                           torch.full((b,), 64, dtype=torch.int32, device=dev), hq, hkv, D, 64,
                           q_data_type=torch.bfloat16, kv_data_type=torch.float8_e4m3fn, o_data_type=torch.bfloat16)
                    ro = w.run(q, (kp, vp), k_scale=1.0, v_scale=1.0).float()
                    print(f"CHECK {hname} {shape}: max|xqa - fa2 fp8| = {(xo - ro).abs().max().item():.2e} "
                          f"(max|ref| {ro.abs().max().item():.2e})", flush=True)
                    del kp, vp, w
                except Exception as e:  # noqa: BLE001
                    note_fail((hname, "check"), e)
                torch.cuda.empty_cache()

            def group_xqa():
                res = {}
                for page in XQA_PAGES:
                    if s % page:
                        continue
                    kp, vp = fp8_cache(page)
                    for pdl in (None, False):
                        key = ("xqa_fp8", f"p{page}_pdl{'def' if pdl is None else 'off'}")
                        if key in failed:
                            continue
                        try:
                            fn = xqa_fn(kp, vp, page, pdl)
                            fn()
                            res[key] = tm(fn)
                        except Exception as e:  # noqa: BLE001
                            note_fail(key, e)
                    del kp, vp
                    torch.cuda.empty_cache()
                return res

            def group_fa2(fmt):
                res = {}
                for page in FA2_PAGES:
                    for tc in (False, True):
                        key = (f"fa2_{fmt}", f"p{page}_tc{int(tc)}")
                        if key in failed or s % page:
                            continue
                        try:
                            fn, keep = fa2_fn(fmt, page, tc)
                            fn()
                            res[key] = tm(fn)
                            del keep
                        except Exception as e:  # noqa: BLE001
                            note_fail(key, e)
                        torch.cuda.empty_cache()
                return res

            groups = [group_xqa, lambda: group_fa2("fp8"), lambda: group_fa2("nvfp4")]
            rounds = []
            for r in range(a.rounds):
                order = groups[r % 3:] + groups[:r % 3]
                res = {}
                for g in order:
                    res.update(g())
                rounds.append(res)
            keys = [k for k in rounds[0] if all(k in rr for rr in rounds)]
            for k in keys:
                ts = [rr[k] for rr in rounds]
                ms = statistics.median(ts)
                nb = nvfp4_bytes(b, s, hkv) if k[0] == "fa2_nvfp4" else fp8_bytes(b, s, hkv)
                gbs = nb / ms / 1e6
                spread = (max(ts) - min(ts)) / ms
                rows.append(dict(gpu=gpu, commit=commit, tag=a.tag, heads=hname, hq=hq, hkv=hkv, d=D, batch=b, ctx=s,
                                 impl=k[0], config=k[1], ms=f"{ms:.4f}", gbs=f"{gbs:.0f}",
                                 peak_frac=f"{gbs / PEAK_GBS:.3f}", round_spread=f"{spread:.3f}"))
                print(f"RESULT {hname} {shape} {k[0]:9s} {k[1]:14s} {ms:8.4f} ms {gbs:6.0f} GB/s "
                      f"({gbs / PEAK_GBS:5.1%}) spread {spread:.1%}", flush=True)
            best = {}
            for k in keys:
                ms = statistics.median(rr[k] for rr in rounds)
                if k[0] not in best or ms < best[k[0]][1]:
                    best[k[0]] = (k[1], ms)
            fp8s = {i: v for i, v in best.items() if i in ("xqa_fp8", "fa2_fp8")}
            if fp8s:
                bi = min(fp8s, key=lambda i: fp8s[i][1])
                bms = fp8s[bi][1]
                frac = fp8_bytes(b, s, hkv) / bms / 1e6 / PEAK_GBS
                n4 = best.get("fa2_nvfp4", (None, float("nan")))[1]
                print(f"BEST {hname} {shape}: fp8 {bi}/{fp8s[bi][0]} {bms:.4f} ms ({frac:.1%} of peak); "
                      f"fa2_nvfp4 {n4:.4f} ms (vs best fp8 {n4 / bms:.2f}x time)", flush=True)
            else:
                print(f"BEST {hname} {shape}: no FP8 path ran", flush=True)
            del q, out
            torch.cuda.empty_cache()
    out_dir = Path(__file__).resolve().parent.parent / "results" / "hd256"
    out_dir.mkdir(parents=True, exist_ok=True)
    fn = out_dir / f"kernels_{a.tag}_{os.environ.get('SLURM_JOB_ID', 'local')}.csv"
    if rows:
        with open(fn, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print("wrote", fn, flush=True)


if __name__ == "__main__":
    main()

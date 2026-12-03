"""11-21 G = 8 diagnosis of the paged K8 kernel (docs/c1_plugin_log.md, "G = 8 diagnosis").

Timing (one process, one GPU): paged NVFP4 (decode_fp4_paged) vs paged K8 (decode_k8_paged), G = 4 and 8, every
split, decode + merge as bench/k8_paged_check.py times them (same inputs: random q / K / V, full-length sequences,
shuffled pages). Prints every split, the best per impl, and writes results/k8g8_<tag>.csv.

    python bench/k8g8_bench.py time --tag v1 --shapes 32x16384,128x16384
    python bench/k8g8_bench.py one --impl paged_k8g8 --batch 32 --ctx 16384 --splits 1   # one call for NVBit

`one` makes a single decode call (no merge) between the ==KV4 BEGIN / END markers that bench/nvbit_summary.py reads.
"""
import argparse
import csv
import math
import os
from pathlib import Path

import torch

from bench.bench_decode import PEAK_GBS, quantize_chunked, timeit
from kv4_hopper.cuda import decode_fp4 as df
from kv4_hopper.cuda import decode_fp4_k8 as k8
from kv4_hopper.cuda import merge as mg

HKV, D = 8, 128
SM = 1 / math.sqrt(D)
SPLITS = (1, 2, 4, 8, 16, 32)


def make(b, s, G, seed=0):
    """Paged NVFP4 and paged K8 inputs of the same random q / K / V: two closures fn(splits, merge) -> output."""
    torch.manual_seed(seed)
    q = torch.randn(b, HKV * G, D, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(b, HKV, s, D, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    lens = [s] * b
    vq = quantize_chunked(v, "nvfp4", chunk=1)
    kq = quantize_chunked(k, "nvfp4", chunk=1)
    c, smul, omul, nbk, nbv, _ = df.args_for(kq, vq, SM)
    pg, bt, sl = df.pack_pages(c, lens, poison=False, shuffle=True)
    del c, kq
    kq8 = quantize_chunked(k, "nvfp4_g32", chunk=1)
    c8, smul8, omul8 = k8.args_for(kq8, vq, SM)
    del kq8, vq, k, v
    pg8, bt8, sl8 = k8.pack_pages_k8(c8, lens, poison=False, shuffle=True)
    del c8
    qh = mg.prep_q_rot(q, HKV, False)
    ef, ek, em = df.ext(), k8.ext(), mg.ext()
    q8, qs, _ = ek.prep_q8(qh)

    def nv(sp, merge=True):
        r = ef.decode_fp4_paged(pg, bt, sl, qh, smul, omul, nbk, nbv, sp, False, 0, G)
        return em.merge(*r) if merge else r

    def kk(sp, merge=True):
        r = ek.decode_k8_paged(pg8, bt8, sl8, q8, qs, smul8, omul8, sp, G)
        return em.merge(*r) if merge else r

    make.k8_args = (pg8, bt8, sl8, q8, qs, smul8, omul8)  # for bench/k8g8_variants.py (other builds of the .cu)
    return {"paged_nvfp4": nv, "paged_k8": kk}


def time_mode(args):
    gpu = torch.cuda.get_device_name()
    peak = next((v for kk, v in PEAK_GBS.items() if kk in gpu), float("nan"))
    commit = os.environ.get("KV4_COMMIT", "unset")
    print(gpu, "commit", commit, flush=True)
    rows = []
    for shape in args.shapes.split(","):
        b, s = map(int, shape.split("x"))
        for G in (4, 8):
            fns = make(b, s, G)
            # numerics: K8 vs NVFP4 on the same data (different K formats: g32 vs g16 scales, E4M3 q), sanity only
            ref = fns["paged_nvfp4"](1).float()
            dif = ((fns["paged_k8"](1).float() - ref).abs().max() / ref.abs().max()).item()
            best = {}
            for impl, fn in fns.items():
                ts = {}
                for sp in SPLITS:
                    if s % (sp * 256) or sp * HKV * b > 32768:
                        continue
                    ts[sp] = timeit(lambda: fn(sp))
                best[impl] = min((t, sp) for sp, t in ts.items())
                print(f"G={G} B={b:3d} S={s:6d} {impl:12s} " + "  ".join(f"sp{sp} {t:.4f}" for sp, t in ts.items()),
                      flush=True)
                nb = b * HKV * s * 144
                for sp, t in ts.items():
                    rows.append(dict(gpu=gpu, commit=commit, tag=args.tag, G=G, impl=impl, splits=sp, batch=b, ctx=s,
                                     ms=f"{t:.4f}", gbs=f"{nb / t / 1e6:.0f}", peak_frac=f"{nb / t / 1e6 / peak:.3f}",
                                     best=int(sp == best[impl][1])))
            tn, tk = best["paged_nvfp4"], best["paged_k8"]
            print(f"RESULT G={G} B={b} S={s} nvfp4 {tn[0]:.4f} (sp {tn[1]}) k8 {tk[0]:.4f} (sp {tk[1]}) "
                  f"nvfp4/k8 {tn[0] / tk[0]:.3f}  |k8-nvfp4|/max {dif:.2e}", flush=True)
            del fns
            torch.cuda.empty_cache()
    out = Path(__file__).resolve().parent.parent / "results" / f"k8g8_{args.tag}.csv"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", out, flush=True)


def mark(text):
    """As bench/ncu_target.py: flush C stdio, then write to fd 1, so the marker sits between NVBit's lines."""
    import ctypes
    ctypes.CDLL(None).fflush(None)
    os.write(1, (text + "\n").encode())


def one_mode(args):
    impl, G = args.impl[:-2], int(args.impl[-1])  # paged_nvfp4g4 / paged_k8g8 ...
    fn = make(args.batch, args.ctx, G)[impl]
    for _ in range(3):
        fn(args.splits, False)
    torch.cuda.synchronize()
    nbytes = args.batch * HKV * args.ctx * 144
    mark(f"==KV4 BEGIN impl={args.impl} B={args.batch} S={args.ctx} HKV={HKV} D={D} bytes={nbytes}")
    torch.cuda.profiler.start()
    fn(args.splits, False)
    torch.cuda.synchronize()
    torch.cuda.profiler.stop()
    mark("==KV4 END")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["time", "one"])
    p.add_argument("--tag", default="v1")
    p.add_argument("--shapes", default="32x16384,128x16384")
    p.add_argument("--impl", default="paged_k8g8")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--ctx", type=int, default=16384)
    p.add_argument("--splits", type=int, default=1)
    args = p.parse_args()
    time_mode(args) if args.mode == "time" else one_mode(args)


if __name__ == "__main__":
    main()

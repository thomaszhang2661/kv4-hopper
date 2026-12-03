"""11-22 P2: cumulative ablation of the dense NVFP4 decode kernel (docs/plan_EN.md "P2"), one job.

The variants are compile-time switches (ABL) of the shipped kernel (kv4_hopper/cuda/decode_fp4.cu, see tile_off there):
  L0  abl 0  pipeline only: TMA producer warp + mbarrier double buffer + two compute warpgroups (as shipped), cache in
             the quantizer's natural layout, decoded K / V^T stored to a shared-memory tile (wgmma reads A from shared
             memory; V^T through wgmma's transpose), generic decode (16-entry PRMT table)
  L1  abl 1  + write-time layout (codes and scales in register-fragment order; fragments stored with stmatrix)
  L2  abl 3  + operand swap used as intended: the decoded A operand goes from registers into wgmma (no staging)
  L3  abl 7  + bit-level decode (slot layout, bit placement) = the shipped kernel
  extra abl 5 (layout + staging + bit decode): the decode step without the register path
All variants decode to the same FP16 values and feed the same MMAs, so outputs should equal L3's bit for bit.
SWP fallbacks 8 / 9 / 13 (descriptor LBO / SBO swapped) are only used if the check finds the default convention wrong.

    python bench/ablation_cumul.py check
    python bench/ablation_cumul.py time --tag v1 --abls 0,1,3,7,5
    python bench/ablation_cumul.py one --abl 0 --batch 32 --ctx 16384 --splits 1     # for NVBit (slurm script)
"""
import argparse
import csv
import math
import os
from pathlib import Path

import torch

from bench.bench_decode import PEAK_GBS, quantize_chunked, timeit
from kv4_hopper.cuda import decode_fp4 as df
from kv4_hopper.cuda import decode_int4 as di
from kv4_hopper.cuda import merge as mg
from kv4_hopper.formats import quantize

HQ, HKV, D = 32, 8, 128
SM = 1 / math.sqrt(D)
NAMES = {0: "L0_pipeline", 1: "L1_layout", 3: "L2_regA", 7: "L3_full", 5: "x_layout_stage_bitdec",
         8: "L0_pipeline_swp", 9: "L1_layout_swp", 13: "x_layout_stage_bitdec_swp"}


def inputs(b, s, seed=0):
    torch.manual_seed(seed)
    q = torch.randn(b, HQ, D, device="cuda")
    k = torch.randn(b, HKV, s, D, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    small = b * s <= 65536
    kq = quantize(k, "nvfp4") if small else quantize_chunked(k, "nvfp4", chunk=1)
    vq = quantize(v, "nvfp4") if small else quantize_chunked(v, "nvfp4", chunk=1)
    _, smul, omul, _, _, _ = df.args_for(kq, vq, SM)
    return q, kq, vq, smul, omul


def check(abls):
    e = df.ext()
    status = {a: True for a in abls}
    for b, s, splits in [(2, 4096, 1), (2, 4096, 4), (1, 2048, 2), (3, 1536, 3), (1, 16384, 1)]:
        q, kq, vq, smul, omul = inputs(b, s)
        qh = df.prep_q(q, HKV)
        ref = df.reference(q, kq, vq, SM)
        full = None
        for a in [7] + [x for x in abls if x != 7]:
            cache = df.prepare_abl(kq, vq, a)
            out = di.combine(*e.decode_fp4_abl(*cache, qh, smul, omul, splits, a))
            torch.cuda.synchronize()
            if a == 7:
                full = out
            err = (out - ref).abs().max().item() / ref.abs().max().item()
            dfull = (out - full).abs().max().item()
            bad = (~torch.isfinite(out)).sum().item()
            good = err < 2e-3 and bad == 0
            status[a] = status.get(a, True) and good
            print(f"check abl={a:2d} {NAMES[a]:26s} B={b} S={s:5d} splits={splits}: max err {err:.2e} "
                  f"(rel. to max |out|), max |out - L3| {dfull:.2e}, non-finite {bad} -> {'ok' if good else 'FAIL'}",
                  flush=True)
            del cache
    print("CHECK " + " ".join(f"{a}:{'ok' if v else 'FAIL'}" for a, v in status.items()), flush=True)
    return status


def time_all(abls, shapes, tag):
    e, em = df.ext(), mg.ext()
    gpu = torch.cuda.get_device_name()
    peak = next((v for k, v in PEAK_GBS.items() if k in gpu), float("nan"))
    commit = os.environ.get("KV4_COMMIT", "unset")
    print(gpu, "commit", commit, flush=True)
    rows = []
    for shape in shapes:
        b, s = map(int, shape.split("x"))
        q, kq, vq, smul, omul = inputs(b, s)
        qh = df.prep_q(q, HKV)
        nb = b * HKV * s * 2 * 72
        splits_list = [sp for sp in (1, 2, 4, 8, 16, 32, 64) if s % (sp * 256) == 0 and sp * HKV * b <= 32768]
        caches = {a: df.prepare_abl(kq, vq, a) for a in abls}
        del kq, vq
        torch.cuda.empty_cache()

        def run(a, sp):
            c = caches[a]
            return lambda: em.merge(*e.decode_fp4_abl(*c, qh, smul, omul, sp, a))
        # split fixed at the full kernel's best (as in the removal ablation); each variant's own best is also logged
        own = {a: min((timeit(run(a, sp)), sp) for sp in splits_list) for a in abls}
        sp_full = own[7][1]
        res = {a: timeit(run(a, sp_full)) for a in abls}
        c7 = caches[7]
        ship = timeit(lambda: em.merge(*e.decode_fp4(*c7, qh, smul, omul, 0, 0, sp_full, 2, False, False, 0, 4)))
        src = torch.empty(nb, dtype=torch.uint8, device="cuda")
        dst = torch.empty_like(src)
        copy = timeit(lambda: dst.copy_(src))
        del src, dst

        def rec(impl, abl, ms, sp, nbytes, prev):
            gbs = nbytes / ms / 1e6
            rows.append(dict(gpu=gpu, commit=commit, tag=tag, impl=impl, abl=abl, batch=b, ctx=s, splits=sp,
                             ms=f"{ms:.4f}", gbs=f"{gbs:.0f}", peak_frac=f"{gbs / peak:.3f}",
                             vs_full=f"{ms / res[7]:.3f}", vs_prev=prev))
            print(f"{impl:28s} B={b:3d} S={s:6d} splits={sp:2d} {ms:8.4f} ms {gbs:6.0f} GB/s ({gbs / peak:.0%}) "
                  f"{ms / res[7]:.3f}x full  prev {prev}", flush=True)
        ladder = [a for a in (0, 1, 3, 7) if a in abls]
        for i, a in enumerate(ladder):
            prev = f"{res[ladder[i - 1]] / res[a]:.3f}" if i else ""  # time(previous step) / time(this step)
            rec(NAMES[a], a, res[a], sp_full, nb, prev)
        for a in abls:
            if a not in ladder:
                rec(NAMES[a], a, res[a], sp_full, nb, "")
        for a in abls:
            rec(NAMES[a] + "@own", a, own[a][0], own[a][1], nb, "")
        rec("ship_decode_fp4", 7, ship, sp_full, nb, "")
        rec("copy_same_bytes", -1, copy, 0, 2 * nb, "")  # bytes moved: read + write
        del caches, c7, q, qh
        torch.cuda.empty_cache()
    gtag = next((k for k in PEAK_GBS if k in gpu), gpu.replace(" ", "_"))
    out = Path(__file__).resolve().parent.parent / "results" / f"ablation_cumul_{gtag}_{tag}.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", out, flush=True)


def one(abl, b, s, splits):
    """One decode call (+ merge) between markers, for NVBit opcode_hist (bench/nvbit_summary.py)."""
    import ctypes
    e, em = df.ext(), mg.ext()
    q, kq, vq, smul, omul = inputs(b, s)
    qh = df.prep_q(q, HKV)
    cache = df.prepare_abl(kq, vq, abl)
    del kq, vq
    fn = lambda: em.merge(*e.decode_fp4_abl(*cache, qh, smul, omul, splits, abl))  # noqa: E731
    for _ in range(3):
        fn()
    torch.cuda.synchronize()

    def mark(text):
        ctypes.CDLL(None).fflush(None)
        os.write(1, (text + "\n").encode())
    mark(f"==KV4 BEGIN impl=abl{abl}_{NAMES[abl]} B={b} S={s} HKV={HKV} D={D} bytes={b * HKV * s * 2 * 72}")
    torch.cuda.profiler.start()
    fn()
    torch.cuda.synchronize()
    torch.cuda.profiler.stop()
    mark("==KV4 END")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["check", "time", "one"])
    p.add_argument("--abls", default="0,1,3,7,5,8,9,13")
    p.add_argument("--shapes", default="32x16384,1x65536")
    p.add_argument("--tag", default="v1")
    p.add_argument("--abl", type=int, default=7)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--ctx", type=int, default=16384)
    p.add_argument("--splits", type=int, default=1)
    args = p.parse_args()
    abls = [int(x) for x in args.abls.split(",")]
    if args.mode == "check":
        check(abls)
    elif args.mode == "time":
        time_all(abls, args.shapes.split(","), args.tag)
    else:
        one(args.abl, args.batch, args.ctx, args.splits)


if __name__ == "__main__":
    main()

"""11-21 G = 8 diagnosis: build decode_fp4_k8.cu once per experiment switch K8V (-DK8V=n, extension
kv4_decode_fp4_k8_v<n>) and, in one process on one GPU, check and time each against paged NVFP4.

K8V bits (decode_fp4_k8.cu): 1 = PV wgmmas accumulate into O (O rescaled first, no Os), 2 = chained QK (two rounds
of two k-steps), 4 = apply them to G = 4 too. Variant 0 is the committed kernel.

    python bench/k8g8_variants.py --variants 0,1,2,3 --shapes 32x16384,128x16384
"""
import argparse
import math
import os
from pathlib import Path

import torch

from bench.bench_decode import timeit
from bench.k8_paged_check import attn_ref, rel
from bench.k8g8_bench import HKV, D, SM, SPLITS, make
from kv4_hopper.cuda import decode_fp4_k8 as k8
from kv4_hopper.cuda import merge as mg
from kv4_hopper.formats import dequantize, quantize


def load_variant(n):
    from torch.utils.cpp_extension import load
    here = Path(k8.__file__).parent
    return load(name=f"kv4_decode_fp4_k8_v{n}", sources=[str(here / "decode_fp4_k8.cu")],
                extra_include_paths=[str(here)], extra_cflags=["-O3", "-std=c++20"],
                extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math",
                                   "-lineinfo", f"-DK8V={n}", "-U__CUDA_NO_HALF_OPERATORS__",
                                   "-U__CUDA_NO_HALF_CONVERSIONS__", "-U__CUDA_NO_HALF2_OPERATORS__"],
                verbose=False)


def check(ext, n):
    """bench/k8_paged_check.py decode_checks with this build: ragged + poisoned pages, G 4 / 8, splits 1 / 4."""
    lens = [300, 1000, 64, 2304, 257]
    B, S = len(lens), (max(lens) + 255) // 256 * 256
    ok = True
    for G in (4, 8):
        torch.manual_seed(1)
        k = torch.randn(B, HKV, S, D, device="cuda")
        k[..., 5] += 8.0
        v = torch.randn(B, HKV, S, D, device="cuda") * 0.5
        q = torch.randn(B, HKV * G, D, device="cuda", dtype=torch.bfloat16)
        q[1] *= 6.0
        kq, vq = quantize(k, "nvfp4_g32"), quantize(v, "nvfp4")
        cache, smul, omul = k8.args_for(kq, vq, SM)
        pages, bt, sl = k8.pack_pages_k8(cache, lens, poison=True, shuffle=True)
        qh = mg.prep_q_rot(q, HKV, False)
        kd, vd = dequantize(kq, rotate_back=False).float(), dequantize(vq, rotate_back=False).float()
        for sp in (1, 4):
            q8, qs, qd = ext.prep_q8(qh)
            o, ml = ext.decode_k8_paged(pages, bt, sl, q8, qs, smul, omul, sp, G)
            out = mg.ext().merge(o, ml).float().reshape(B, HKV, G, D)
            e = rel(out, attn_ref(qd.float(), kd, vd, lens, G))
            nan = bool(torch.isnan(out).any())
            good = e < 5e-3 and not nan
            ok &= good
            print(f"CHECK v{n} G={G} splits={sp}: max rel err {e:.2e} NaN {nan} -> {'ok' if good else 'FAIL'}",
                  flush=True)
    return ok


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variants", default="0,1,2,3")
    p.add_argument("--shapes", default="32x16384,128x16384")
    args = p.parse_args()
    print(torch.cuda.get_device_name(), "commit", os.environ.get("KV4_COMMIT", "unset"), flush=True)
    exts = {int(n): load_variant(int(n)) for n in args.variants.split(",")}
    for n, e in exts.items():
        check(e, n)
    for shape in args.shapes.split(","):
        b, s = map(int, shape.split("x"))
        for G in (4, 8):
            fns = make(b, s, G)
            sps = [sp for sp in SPLITS if s % (sp * 256) == 0 and sp * HKV * b <= 32768]
            tn = min((timeit(lambda: fns["paged_nvfp4"](sp)), sp) for sp in sps)
            pg8, bt8, sl8, q8, qs, smul8, omul8 = make.k8_args  # the K8 inputs make() built
            em = mg.ext()
            line = f"RESULT G={G} B={b} S={s} nvfp4 {tn[0]:.4f} (sp {tn[1]})"
            ref = None
            for n, e in exts.items():
                ts = {sp: timeit(lambda: em.merge(*e.decode_k8_paged(pg8, bt8, sl8, q8, qs, smul8, omul8, sp, G)))
                      for sp in sps}
                t = min((t, sp) for sp, t in ts.items())
                out = em.merge(*e.decode_k8_paged(pg8, bt8, sl8, q8, qs, smul8, omul8, 1, G)).float()
                ref = out if ref is None else ref
                d = ((out - ref).abs().max() / ref.abs().max()).item()
                print(f"G={G} B={b} S={s} v{n} " + "  ".join(f"sp{sp} {x:.4f}" for sp, x in ts.items()), flush=True)
                line += f"  v{n} {t[0]:.4f} (sp {t[1]}, nvfp4/k8 {tn[0] / t[0]:.3f}, vs v{next(iter(exts))} {d:.1e})"
            print(line, flush=True)
            del fns
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

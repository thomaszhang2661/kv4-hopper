"""11-21: C1 in the plugin, stages 1-2 (docs/c1_plugin_log.md). One GPU job:

1. Store: StoreK8 (store_fp4.cu, K8 variant) writes K/V token by token, in random order, into pages pre-filled with
   garbage; bytes against formats.quantize("nvfp4_g32[_h]" / "nvfp4") + decode_fp4_k8.pack_pages_k8 with the same
   tensor scales (in-order pages, full pages). Unrotated K must match exactly; with the Hadamard a few codes at
   rounding boundaries may differ (as bench/store_check.py). The unused K scale bytes 256..511 are excluded.
2. Dequant (continuation prefill): StoreK8.dequant against formats.dequantize.
3. Paged decode: decode_k8_paged on shuffled, poisoned pages (pack_pages_k8) with ragged lengths, G = 4 and 8,
   splits 1 and 4, against FP32 attention with the q the kernel used (qd from prep_q8) over the dequantized cache.
   Also the error that the E4M3 q adds (reference with the fp16 q).
4. Store -> decode end to end (StoreK8 pages, unrotated q path).
5. Speed, one job, H200: paged K8 vs paged NVFP4 (decode_fp4_paged) vs dense K8, G = 4 (Llama-3.1-8B heads) and
   G = 8 (Qwen3-32B-like: 64 q heads / 8 kv heads), best split per shape.

    python bench/k8_paged_check.py --tag v1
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
from kv4_hopper.cuda.store_fp4 import StoreK8, StoreNVFP4
from kv4_hopper.formats import dequantize, quantize

HKV, D = 8, 128
SM = 1 / math.sqrt(D)


def attn_ref(qe, kd, vd, lens, g):
    """qe (B, HKV, 8, D) fp32 (rows >= g unused); kd, vd (B, HKV, S, D) -> (B, HKV, g, D)."""
    outs = []
    for b, L in enumerate(lens):
        p = torch.softmax(torch.einsum("hgd,hsd->hgs", qe[b, :, :g], kd[b, :, :L]) * SM, -1)
        outs.append(torch.einsum("hgs,hsd->hgd", p, vd[b, :, :L]))
    return torch.stack(outs)


def rel(a, b):
    return ((a - b).abs().max() / b.abs().max()).item()


def store_checks(k, v, lens):
    ok = True
    B = len(lens)
    for rot, smooth in ((False, False), (True, False), (True, True)):
        kf = "nvfp4_g32_h" if rot else "nvfp4_g32"
        mu = k[:, :, :512].float().mean((0, 2)) if smooth else None
        kin = k.float() - mu[None, :, None] if smooth else k.float()
        kq, vq = quantize(kin, kf), quantize(v.float(), "nvfp4")
        cache, _, _ = k8.args_for(kq, vq, SM)
        ref, bt, sl = k8.pack_pages_k8(cache, lens, poison=False, shuffle=False)
        st = StoreK8("cuda", kq.tensor_scale, vq.tensor_scale, rot_k=rot)
        pages = torch.full_like(ref, 0xAB)
        toks = [(b, t) for b in range(B) for t in range(lens[b])]
        order = torch.randperm(len(toks)).tolist()
        for i0 in range(0, len(order), 257):
            sel = [toks[i] for i in order[i0:i0 + 257]]
            bi = torch.tensor([b for b, _ in sel], device="cuda")
            ti = torch.tensor([t for _, t in sel], device="cuda")
            st(k[bi, :, ti], v[bi, :, ti], bt[bi, ti // 64].long() * 64 + ti % 64, pages, mu)
        used = torch.unique(bt[bt >= 0].long())
        keep = torch.ones(k8.PAGE_BYTES, dtype=torch.bool, device="cuda")
        keep[4096 + 256: 4096 + 512] = False                  # unused K scale bytes
        diff = (pages[used] != ref[used])[..., keep]
        frac = int(diff.sum()) / diff.numel()
        # where the differences are (K codes, K scales, V codes, V scales)
        parts = [int((pages[used] != ref[used])[..., a:b].sum()) for a, b in
                 ((0, 4096), (4096, 4352), (4608, 8704), (8704, 9216))]
        ids = bt[1, : lens[1] // 64]
        kc, vc = st.dequant(pages, ids, lens[1])
        kr = dequantize(kq).float()[1].transpose(0, 1)
        vr = dequantize(vq).float()[1].transpose(0, 1)
        dk, dv = rel(kc.float(), kr[: lens[1]]), rel(vc.float(), vr[: lens[1]])
        good = (frac == 0 if not rot else frac < 1e-3) and dk < 1e-2 and dv < 1e-2
        ok &= good
        print(f"K8 store rot={rot} mean={smooth}: bytes differ {frac:.2e} (K codes/K sc/V codes/V sc {parts}); "
              f"dequant K {dk:.2e} V {dv:.2e} -> {'ok' if good else 'FAIL'}", flush=True)
    return ok


def decode_checks(lens, ext_k8):
    ok = True
    B, S = len(lens), max(lens)
    S = (S + 255) // 256 * 256
    for G in (4, 8):
        torch.manual_seed(1)
        k = torch.randn(B, HKV, S, D, device="cuda")
        k[..., 5] += 8.0
        v = torch.randn(B, HKV, S, D, device="cuda") * 0.5
        q = torch.randn(B, HKV * G, D, device="cuda", dtype=torch.bfloat16)
        q[1] *= 6.0                                            # per-sequence q scale must handle different ranges
        kq, vq = quantize(k, "nvfp4_g32"), quantize(v, "nvfp4")
        cache, smul, omul = k8.args_for(kq, vq, SM)
        pages, bt, sl = k8.pack_pages_k8(cache, lens, poison=True, shuffle=True)
        qh = mg.prep_q_rot(q, HKV, False)
        kd, vd = dequantize(kq, rotate_back=False).float(), dequantize(vq, rotate_back=False).float()
        for sp in (1, 4):
            o, ml, qd = k8.decode_paged(pages, bt, sl, qh, smul, omul, sp, G)
            out = mg.ext().merge(o, ml).float().reshape(B, HKV, G, D)
            r = attn_ref(qd.float(), kd, vd, lens, G)
            rx = attn_ref(qh.float(), kd, vd, lens, G)
            e, eq = rel(out, r), rel(r, rx)
            nan = bool(torch.isnan(out).any())
            good = e < 5e-3 and not nan  # 11-21: the NVFP4 paged check (bench/store_check.py) uses 5e-3
            ok &= good
            print(f"K8 paged decode G={G} splits={sp} lens={lens}: max rel err vs ref(qd) {e:.2e}, "
                  f"q-in-E4M3 effect {eq:.2e}, NaN {nan} -> {'ok' if good else 'FAIL'}", flush=True)
    return ok


def e2e_check(k, v, lens):
    """StoreK8 pages -> decode_k8_paged (unrotated, no mean)."""
    B = len(lens)
    kq, vq = quantize(k.float(), "nvfp4_g32"), quantize(v.float(), "nvfp4")
    cache, _, _ = k8.args_for(kq, vq, SM)
    _, bt, sl = k8.pack_pages_k8(cache, lens, poison=False, shuffle=True)
    st = StoreK8("cuda", kq.tensor_scale, vq.tensor_scale, rot_k=False)
    pages = torch.full((bt.max().item() + 8, HKV, k8.PAGE_BYTES), 0xAB, dtype=torch.uint8, device="cuda")
    for b in range(B):
        t = torch.arange(lens[b], device="cuda")
        st(k[b].transpose(0, 1)[: lens[b]].contiguous(), v[b].transpose(0, 1)[: lens[b]].contiguous(),
           bt[b, t // 64].long() * 64 + t % 64, pages)
    q = torch.randn(B, HKV * 4, D, device="cuda", dtype=torch.bfloat16)
    qh = mg.prep_q_rot(q, HKV, False)
    o, ml, qd = k8.decode_paged(pages, bt, sl, qh, *st.decode_args(SM), 4, 4)
    out = mg.ext().merge(o, ml).float().reshape(B, HKV, 4, D)
    r = attn_ref(qd.float(), dequantize(kq, rotate_back=False).float(), dequantize(vq, rotate_back=False).float(),
                 lens, 4)
    e = rel(out, r)
    good = e < 5e-3
    print(f"K8 store -> paged decode: max rel err {e:.2e} -> {'ok' if good else 'FAIL'}", flush=True)
    return good


def speed(tag, peak, gpu, commit):
    rows = []
    shapes = [(1, 16384), (1, 65536), (4, 32768), (8, 65536), (16, 32768), (32, 4096), (32, 16384), (64, 16384),
              (128, 16384)]
    ef, ek, em = df.ext(), k8.ext(), mg.ext()
    for G in (4, 8):
        for b, s in shapes:
            if G == 8 and b * s > 32 * 16384:
                continue
            torch.manual_seed(0)
            q = torch.randn(b, HKV * G, D, device="cuda", dtype=torch.bfloat16)
            k = torch.randn(b, HKV, s, D, device="cuda", dtype=torch.bfloat16)
            v = torch.randn_like(k)
            lens = [s] * b
            splits = [sp for sp in (1, 2, 4, 8, 16, 32, 64) if s % (sp * 256) == 0 and sp * HKV * b <= 32768]
            vq = quantize_chunked(v, "nvfp4", chunk=1)
            kq = quantize_chunked(k, "nvfp4", chunk=1)
            c, smul, omul, nbk, nbv, mx = df.args_for(kq, vq, SM)
            pg, bt, sl = df.pack_pages(c, lens, poison=False, shuffle=True)
            del c, kq
            qh = mg.prep_q_rot(q, HKV, False)
            tn = min((timeit(lambda: em.merge(*ef.decode_fp4_paged(pg, bt, sl, qh, smul, omul, nbk, nbv, sp, False, 0,
                                                                     G))), sp) for sp in splits)
            del pg
            kq8 = quantize_chunked(k, "nvfp4_g32", chunk=1)
            c8, smul8, omul8 = k8.args_for(kq8, vq, SM)
            del kq8, vq
            td = None
            if G == 4:
                q8d, qsd = k8.prep_q8(q.float(), HKV)
                td = min((timeit(lambda: em.merge(*ek.decode_k8(*c8, q8d, smul8 * qsd, omul8, sp))), sp)
                         for sp in splits)
            pg8, bt8, sl8 = k8.pack_pages_k8(c8, lens, poison=False, shuffle=True)
            del c8
            q8, qs, _ = ek.prep_q8(qh)
            tk = min((timeit(lambda: em.merge(*ek.decode_k8_paged(pg8, bt8, sl8, q8, qs, smul8, omul8, sp, G))), sp)
                     for sp in splits)
            del pg8
            nb = b * HKV * s * 144
            for impl, t in (("paged_nvfp4", tn), ("paged_k8", tk), ("dense_k8", td)):
                if t is None:
                    continue
                gbs = nb / t[0] / 1e6
                rows.append(dict(gpu=gpu, commit=commit, tag=tag, G=G, impl=impl, splits=t[1], batch=b, ctx=s,
                                 ms=f"{t[0]:.4f}", gbs=f"{gbs:.0f}", peak_frac=f"{gbs / peak:.3f}"))
            print(f"G={G} B={b:3d} S={s:6d}  paged nvfp4 {tn[0]:.4f} (sp {tn[1]})  paged k8 {tk[0]:.4f} (sp {tk[1]})  "
                  f"nvfp4/k8 {tn[0] / tk[0]:.3f}" + (f"  dense k8 {td[0]:.4f}  paged/dense k8 {tk[0] / td[0]:.3f}"
                                                     if td else ""), flush=True)
            del q, k, v
            torch.cuda.empty_cache()
    gtag = next((kk for kk in PEAK_GBS if kk in gpu), gpu.replace(" ", "_"))
    out = Path(__file__).resolve().parent.parent / "results" / f"k8_paged_{gtag}_{tag}.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", out, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="v1")
    p.add_argument("--no-speed", action="store_true")
    args = p.parse_args()
    gpu = torch.cuda.get_device_name()
    peak = next((v for kk, v in PEAK_GBS.items() if kk in gpu), float("nan"))
    commit = os.environ.get("KV4_COMMIT", "unset")
    print(gpu, "commit", commit, flush=True)
    torch.manual_seed(0)
    lens = [320, 1024, 64]
    B, S = len(lens), 1024
    off = torch.randn(1, HKV, 1, D, device="cuda") * 2
    off[..., 7] = 30.0
    k = (torch.randn(B, HKV, S, D, device="cuda") + off).to(torch.bfloat16)
    v = torch.randn(B, HKV, S, D, device="cuda", dtype=torch.bfloat16) * 0.5
    ok = store_checks(k, v, lens)
    ok &= decode_checks([300, 1000, 64, 2304, 257], None)
    ok &= e2e_check(k, v, lens)
    print("all checks", "ok" if ok else "FAIL", flush=True)
    if not args.no_speed:
        speed(args.tag, peak, gpu, commit)


if __name__ == "__main__":
    main()

"""11-22 (later): C2's v2-style sink merge (decode_fp4_k8.cu merge_sink_pool_c2_v2_kernel, KV4_C2_MERGE=v2) against
the plugin's C2 merge since 11-22 (merge_sink_pool_c2_kernel), as bench/merge_v2_check.py does for K8 / NVFP4.
docs/c2_log.md ("C2 v2 sink merge").

--check (exit status 1 on any hard FAIL):
  A. random partials: B = 3 (sequence 0 valid sink slot, 1 no slot, 2 slot owned by another block), splits 1..64,
     G = 4 (GK 4), 8 (GK 8), 7 (GK 8, padded rows), ~15% empty splits plus an empty tail, modes owner / timing (no
     owner array: sequence 1 mapped too) / outside (a block id beyond the sink map) / masked0 (sequence 0's split 0
     fully masked, l = 0, as when the C2 kernel masked all of split 0's tokens). Both kernels with an fp32 output:
     normwise max|v2 - old| / max|old| <= 1e-5 for max_warps 2, 8, 16; old bf16 == bf16(old fp32) exactly; v2 bf16
     within 1 bf16 ulp of old bf16 (soft).
  B. real partials: decode_c2_paged with sink masking on C2 pages, ragged lengths 64K / 20K / 300 (sinks valid on 0
     and 2), splits 16 / 33 / 64, then both merges (fp32), same tolerance.
  C. end to end at the new split count: c2_check.py's sink case (benign K, V + 2, lens 300..2304, valid / stale-owner
     / unmapped sequences, owner and timing modes), decode at splits 16 / 33 + the v2 merge against the
     operand-faithful FP32 emulation (c2_check.c2_ref_hw): structural < 1.2e-2, precise <= 1 bf16 ulp.
--timing: B = 1 x 16K / 32K / 64K and 2 x 32K, G = 4, timing mode (every sequence mapped, as KV4_SINK_TIMING):
  C2 decode (sink mask) + old merge at 16 splits, + v2 merge at 16 and at 33 splits; K8 decode + merge_sink_pool_v2
  (main's default) at 33 for reference. bench_decode.timeit (L2 flushed), one process.

    python bench/c2_merge_v2_check.py --check --timing
"""
import argparse
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bench import c2_check as cc  # noqa: E402
from bench.bench_decode import timeit  # noqa: E402
from kv4_hopper.cuda import decode_fp4_k8 as k8  # noqa: E402
from kv4_hopper.cuda import merge as mg  # noqa: E402

D, NSK, HKV = 128, 4, 8
SM = 1 / math.sqrt(D) * 1.4426950408889634
TOL = 1e-5
fails = []


def rel(a, b):
    return ((a - b).abs().max() / b.abs().max().clamp_min(1e-30)).item()


def bf16_ulps(a, b):
    a, b = a.float(), b.float()
    x = torch.maximum(a.abs(), b.abs())
    ulp = torch.where(x > 0, torch.exp2(torch.floor(torch.log2(x.clamp_min(1e-38))) - 7), torch.ones_like(x))
    return ((a - b).abs() / ulp).max().item(), (a != b).float().mean().item()


def report(name, ok, msg, hard=True):
    print(f"{'PASS' if ok else ('FAIL' if hard else 'WARN')} {name}: {msg}", flush=True)
    if not ok and hard:
        fails.append(name)


def random_case(B, splits, G, GK, seed, mode, dev):
    g = torch.Generator(device=dev).manual_seed(seed)
    rn = lambda *s: torch.randn(*s, generator=g, device=dev)  # noqa: E731
    ru = lambda *s: torch.rand(*s, generator=g, device=dev)  # noqa: E731
    o = rn(B, HKV, splits, GK, D)
    m = rn(B, HKV, splits, GK) * 3 + 2
    lsum = (ru(B, HKV, splits, GK) * 60 + 0.5) * 256  # l carries 2^P_SHIFT_C2
    empty = ru(B, HKV, splits, GK) < 0.15
    if splits > 4:
        empty[:, :, -max(1, splits // 5):] = True
    empty[:, :, 0] = False  # split 0 holds tokens (else an invalid sequence would be 0 / 0)
    if mode == "masked0" and splits > 1:  # the valid sequence's split 0 fully masked (its tokens were the sinks)
        empty[0, :, 0] = True
        empty[0, :, 1] = False
    m = torch.where(empty, torch.full_like(m, -math.inf), m)
    lsum = torch.where(empty, torch.zeros_like(lsum), lsum)
    o = torch.where(empty[..., None], torch.zeros_like(o), o)
    ml = torch.stack([m, lsum], -1).contiguous()
    q = rn(B, HKV * G, D).to(torch.bfloat16).contiguous()
    P, nmap = 8, 64
    sk = (rn(P, HKV, NSK, D) * 2.0).to(torch.bfloat16).contiguous()
    sv = rn(P, HKV, NSK, D).to(torch.bfloat16).contiguous()
    bt = torch.tensor([[10 + 3 * b, 7, 9] for b in range(B)], dtype=torch.int32, device=dev)
    smap = torch.full((nmap,), -1, dtype=torch.int32, device=dev)
    owner = torch.full((P,), -1, dtype=torch.int32, device=dev)
    smap[10], owner[2] = 2, 10            # sequence 0: valid
    smap[16], owner[5] = 5, 99            # sequence 2: slot owned by another block -> plain 4-bit
    if mode == "timing":
        owner = torch.empty(0, dtype=torch.int32, device=dev)
        smap[13] = 3
    if mode == "outside":
        bt[1, 0] = nmap + 5
    return (o.contiguous(), ml, q, bt, smap, owner, sk, sv, G, SM, k8.P_SHIFT_C2)


def check_random(dev):
    E = k8.ext()
    worst, nbf = {}, 0.0
    modes = ("owner", "timing", "outside", "masked0")
    for G, GK in ((4, 4), (8, 8), (7, 8)):
        for mode in modes:
            for splits in range(1, 65):
                args = random_case(3, splits, G, GK, 1000 * G + 100 * modes.index(mode) + splits, mode, dev)
                old32 = E.merge_sink_pool_c2_f32(*args)
                old16 = E.merge_sink_pool_c2(*args)
                if not torch.equal(old16, old32.to(torch.bfloat16)):
                    report(f"A old-bf16-vs-f32 G{G} {mode} s{splits}", False, "templated store changed the old kernel")
                if not torch.isfinite(old32).all():
                    report(f"A old finite G{G} {mode} s{splits}", False, "non-finite output of the old kernel")
                for mw in (2, 8, 16):
                    v32 = E.merge_sink_pool_c2_v2(*args, mw, True)
                    r = rel(v32, old32)
                    worst[(G, mw)] = max(worst.get((G, mw), 0.0), r)
                    if not (r <= TOL) or not torch.isfinite(v32).all():
                        report(f"A G{G} {mode} s{splits} w{mw}", False, f"rel {r:.2e}")
                u, frac = bf16_ulps(E.merge_sink_pool_c2_v2(*args, 8, False), old16)
                nbf = max(nbf, u)
                if u > 1:
                    report(f"A bf16 G{G} {mode} s{splits}", False, f"{u:.2f} ulps ({frac:.2%} differ)", hard=False)
    for (G, mw), r in sorted(worst.items()):
        report(f"A random partials G{G} max_warps {mw}", r <= TOL,
               f"worst normwise rel over splits 1..64 x 4 modes {r:.2e} (tol {TOL:.0e})")
    report("A bf16 outputs", nbf <= 1, f"max {nbf:.2f} bf16 ulp between v2 and old", hard=False)


def check_real(dev):
    E = k8.ext()
    G, lens = 4, [65536, 20000, 300]
    B = len(lens)
    k, v, q, kq, ts_v, cq, sq, kd, vd = cc.make_case(lens, G, seed=5, S=65536, vmean=0.5, kstrong=False)
    del kd, vd
    kc, smul, omul = k8.args_for_c2(kq, ts_v, cc.SM)
    pages, bt, sl = k8.pack_pages_c2(kc, cq, sq, lens, poison=True, shuffle=True)
    del kc, cq, sq, kq
    q8, qs, _ = k8.ext().prep_q8(mg.prep_q_rot(q, HKV, False))
    P = 8
    smap = torch.full((pages.shape[0] + 8,), -1, dtype=torch.int32, device=dev)
    owner = torch.full((P,), -1, dtype=torch.int32, device=dev)
    sk = torch.zeros(P, HKV, NSK, D, dtype=torch.bfloat16, device=dev)
    sv = torch.zeros_like(sk)
    for b in (0, 2):  # sequence 1 has no sink slot
        smap[bt[b, 0]] = b
        owner[b] = bt[b, 0]
        sk[b] = k[b, :, :NSK].to(torch.bfloat16)
        sv[b] = v[b, :, :NSK].to(torch.bfloat16)
    del k, v
    worst = 0.0
    for sp in (16, 33, 64):
        o, ml = k8.decode_paged_c2(pages, bt, sl, q8, qs, smul, omul, sp, G, smap, owner, NSK)
        args = (o, ml, q, bt, smap, owner, sk, sv, G, SM, k8.P_SHIFT_C2)
        old32 = E.merge_sink_pool_c2_f32(*args)
        for mw in (8, 16):
            r = rel(E.merge_sink_pool_c2_v2(*args, mw, True), old32)
            worst = max(worst, r)
            print(f"  real partials splits {sp} max_warps {mw}: rel {r:.2e}", flush=True)
    report("B real C2 decode partials (ragged 64K / 20K / 300, sinks, splits 16 / 33 / 64)", worst <= TOL,
           f"worst normwise rel {worst:.2e}")
    del pages
    torch.cuda.empty_cache()


def check_e2e(dev):
    """c2_check.decode_checks' sink case with the v2 merge, at splits 16 and 33."""
    lens = [300, 1000, 64, 2304, 257, 33]
    B = len(lens)
    for G in (4, 8):
        k, v, q, kq, ts_v, cq, sq, kd, vd = cc.make_case(lens, G, vmean=2.0, kstrong=False)
        kc, smul, omul = k8.args_for_c2(kq, ts_v, cc.SM)
        pages, bt, sl = k8.pack_pages_c2(kc, cq, sq, lens, poison=True, shuffle=True)
        q8, qs, qd = k8.ext().prep_q8(mg.prep_q_rot(q, HKV, False))
        hw = cc.hw_operands(kq, cq, sq, ts_v, q8, qs)
        P = 8
        slots = {0: 2, 3: 5, 1: 6, 5: 7}
        smap = torch.full((pages.shape[0] + 8,), -1, dtype=torch.int32, device=dev)
        owner = torch.full((P,), -1, dtype=torch.int32, device=dev)
        sk = torch.zeros(P, HKV, 4, D, dtype=torch.bfloat16, device=dev)
        sv = torch.zeros_like(sk)
        for b, slot in slots.items():
            smap[bt[b, 0]] = slot
            owner[slot] = bt[b, 0] if b != 1 else bt[b, 0] + 1000
            sk[slot] = k[b, :, :4].to(torch.bfloat16)
            sv[slot] = v[b, :, :4].to(torch.bfloat16)
        qf = q.float().reshape(B, HKV, G, D)
        for timing in (False, True):
            own = torch.empty(0, dtype=torch.int32, device=dev) if timing else owner
            valid = [b in (0, 3, 5) or (timing and b == 1) for b in range(B)]
            ns = [4 if valid[b] else 0 for b in range(B)]
            sinks = [(qf[b], sk[slots[b]].float(), sv[slots[b]].float()) if valid[b] else None for b in range(B)]
            for sp in (16, 33):
                o, ml = k8.decode_paged_c2(pages, bt, sl, q8, qs, smul, omul, sp, G, smap, own, 4)
                ref = cc.finish(cc.c2_ref_hw(*hw, lens, G, sp, F=None, nskip=ns), sinks)
                for name, out in (("old", k8.ext().merge_sink_pool_c2(o, ml, q, bt, smap, own, sk, sv, G, SM,
                                                                      k8.P_SHIFT_C2)),
                                  ("v2", k8.ext().merge_sink_pool_c2_v2(o, ml, q, bt, smap, own, sk, sv, G, SM,
                                                                        k8.P_SHIFT_C2, 8, False))):
                    out = out.float().reshape(B, HKV, G, D)
                    e0, u0 = rel(out, ref), cc.ulps(out, ref)
                    nan = bool(torch.isnan(out).any())
                    report(f"C e2e G={G} timing={timing} splits={sp} merge={name}",
                           e0 < 1.2e-2 and u0 <= 1.0 and not nan,
                           f"max rel err {e0:.2e} (bar 1.2e-2), {u0:.2f} bf16 ulp (bar 1), NaN {nan}")


def timing():
    em, ek = mg.ext(), k8.ext()
    G = 4
    for b, s in ((1, 16384), (1, 32768), (1, 65536), (2, 32768)):
        fns, q = cc.make_impls(b, s, G, impls=("paged_k8", "paged_c2"))
        pg8, bt8, sl8, smul8, omul8 = fns["paged_k8"].__defaults__[1:6]
        pgc, btc, slc, smulc, omulc = fns["paged_c2"].__defaults__[1:6]
        qh = mg.prep_q_rot(q, HKV, False)
        q8, qs, _ = ek.prep_q8(qh)
        e = torch.empty(0, dtype=torch.int32, device="cuda")
        sk = torch.zeros(b, HKV, 4, D, dtype=torch.bfloat16, device="cuda")
        smap8 = torch.full((pg8.shape[0] + 8,), -1, dtype=torch.int32, device="cuda")
        smap8[bt8[:, 0].long()] = torch.arange(b, dtype=torch.int32, device="cuda")
        smapc = torch.full((pgc.shape[0] + 8,), -1, dtype=torch.int32, device="cuda")
        smapc[btc[:, 0].long()] = torch.arange(b, dtype=torch.int32, device="cuda")
        cap = lambda c: max(1, min(c, 264 // (b * HKV)))  # noqa: E731  (the plugin's split rule)
        r = {}
        for sp in sorted({cap(16), cap(33)}):
            dec = lambda sp=sp: k8.decode_paged_c2(pgc, btc, slc, q8, qs, smulc, omulc, sp, G, smapc, e, 4)  # noqa: E731
            r[f"c2 s{sp} decode"] = timeit(dec)
            r[f"c2 s{sp} +old merge"] = timeit(lambda dec=dec: ek.merge_sink_pool_c2(*dec(), q, btc, smapc, e, sk, sk,
                                                                                  G, SM, k8.P_SHIFT_C2))
            r[f"c2 s{sp} +v2 merge"] = timeit(lambda dec=dec: ek.merge_sink_pool_c2_v2(*dec(), q, btc, smapc, e, sk,
                                                                                    sk, G, SM, k8.P_SHIFT_C2, 8,
                                                                                    False))
        sp = cap(33)
        r[f"k8 s{sp} +v2 merge"] = timeit(lambda: em.merge_sink_pool_v2(
            *ek.decode_k8_paged(pg8, bt8, sl8, q8, qs, smul8, omul8, sp, G), q, qh, bt8, smap8, e, sk, sk, sk, sk,
            G, SM, 1.0, 1.0, mg.P_SHIFT, 8, False))
        print(f"TIME B={b} S={s}: " + "; ".join(f"{k_} {v_ * 1000:.1f} us" for k_, v_ in r.items()), flush=True)
        del fns
        torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    p.add_argument("--timing", action="store_true")
    a = p.parse_args()
    dev = torch.device("cuda")
    print(torch.cuda.get_device_name(), "commit", os.environ.get("KV4_COMMIT", "unset"), flush=True)
    if a.check:
        check_random(dev)
        check_real(dev)
        check_e2e(dev)
        print(f"CHECK {'FAIL ' + ', '.join(fails) if fails else 'all PASS'}", flush=True)
    if a.timing:
        timing()
    if fails:
        sys.exit(1)


if __name__ == "__main__":
    main()

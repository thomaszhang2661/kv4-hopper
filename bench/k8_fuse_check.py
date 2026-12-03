"""11-21: C1 q prep in one launch (merge.cu prep_q_rot8) against the two-launch path it replaces
(merge.cu prep_q_rot, then decode_fp4_k8.cu prep_q8). docs/c1_plugin_log.md, "fused q prep".

1. Bit-exactness: q8 bytes, the per-(sequence, kv head) scales qs and the dequantized q qd must be identical
   (torch.equal), for bf16 and fp32 q, rotation on and off, G = 1, 4, 7, 8, batches 1..129, magnitudes 1e-3..300,
   a (sequence, kv head) group that is all zero (scale 1), and single outliers.
2. Paged K8 decode with the fused (q8, qs) vs decode_paged(prep_q_rot(q)): (o, ml) identical.
3. Timing (H200): N = 32 layers' worth of (q prep + decode_k8_paged + merge) captured in one CUDA graph, B = 1 and 8,
   two-launch vs one-launch prep; per-layer microseconds (median of replays), as a kernel-level check of the
   vLLM per-step prediction.

    python bench/k8_fuse_check.py
"""
import math
import os

import torch

from kv4_hopper.cuda import decode_fp4_k8 as k8
from kv4_hopper.cuda import merge as mg
from kv4_hopper.formats import quantize

D = 128
SM = 1 / math.sqrt(D)


def two_launch(q, hkv, rot):
    qh = mg.prep_q_rot(q, hkv, rot)
    return k8.ext().prep_q8(qh)


def prep_checks():
    ok, n = True, 0
    cases = [(1, 8, 4), (3, 8, 4), (8, 8, 4), (64, 8, 4), (129, 8, 4), (2, 4, 8), (5, 2, 7), (2, 1, 1), (4, 28, 1),
             (16, 4, 7)]
    for dtype in (torch.bfloat16, torch.float32):
        for rot in (True, False):
            for (b, hkv, g) in cases:
                for mag in (1e-3, 1.0, 30.0, 300.0):
                    torch.manual_seed(n)
                    q = (torch.randn(b, hkv * g, D, device="cuda") * mag).to(dtype)
                    q[0, :g] = 0                                   # sequence 0, kv head 0: all zero -> scale 1
                    if b > 1:
                        q[-1, -1, 17] = 40.0 * mag                 # an outlier sets one group's scale
                    a8, as_, ad = two_launch(q, hkv, rot)
                    f8, fs, fd = mg.prep_q_rot8(q, hkv, rot)
                    eq = torch.equal(a8, f8) and torch.equal(as_, fs) and torch.equal(ad, fd)
                    if not eq:
                        print(f"FAIL dtype={dtype} rot={rot} b={b} hkv={hkv} g={g} mag={mag}: q8 bytes differ "
                              f"{int((a8 != f8).sum())}, qs differ {int((as_ != fs).sum())}, qd differ "
                              f"{int((ad != fd).sum())}", flush=True)
                    ok &= eq
                    n += 1
    print(f"prep bit-exactness: {n} cases -> {'ok' if ok else 'FAIL'}", flush=True)
    f8, fs, fd = mg.prep_q_rot8(torch.zeros(2, 32, D, device="cuda", dtype=torch.bfloat16), 8, True)
    z = bool((fs == 1.0).all()) and not bool(f8.any()) and not bool(fd.any())
    print(f"all-zero q: scales 1, q8 0, qd 0 -> {'ok' if z else 'FAIL'}", flush=True)
    return ok and z


def make_pages(b, s, hkv, seed=0):
    torch.manual_seed(seed)
    k = torch.randn(b, hkv, s, D, device="cuda")
    v = torch.randn(b, hkv, s, D, device="cuda") * 0.5
    kq, vq = quantize(k, "nvfp4_g32_h"), quantize(v, "nvfp4")
    cache, smul, omul = k8.args_for(kq, vq, SM)
    pages, bt, sl = k8.pack_pages_k8(cache, [s] * b, poison=False, shuffle=True)
    return pages, bt, sl, smul, omul


def decode_checks():
    ok = True
    for (b, s, hkv, g, gk, sp) in ((1, 4096, 8, 4, 4, 16), (3, 2048, 8, 4, 4, 4), (2, 1024, 4, 7, 8, 2),
                                   (2, 1024, 4, 8, 8, 1)):
        pages, bt, sl, smul, omul = make_pages(b, s, hkv, seed=b)
        q = torch.randn(b, hkv * g, D, device="cuda", dtype=torch.bfloat16) * 3
        o0, ml0, qd0 = k8.decode_paged(pages, bt, sl, mg.prep_q_rot(q, hkv, True), smul, omul, sp, gk)
        q8, qs, qd1 = mg.prep_q_rot8(q, hkv, True)
        o1, ml1 = k8.decode_paged_q8(pages, bt, sl, q8, qs, smul, omul, sp, gk)
        eq = torch.equal(o0, o1) and torch.equal(ml0, ml1) and torch.equal(qd0, qd1)
        ok &= eq
        print(f"paged K8 decode b={b} s={s} hkv={hkv} g={g} (kernel G {gk}) splits={sp}: two-launch vs fused "
              f"(o, ml, qd) identical {eq}", flush=True)
    return ok


def graph_time(fn, reps=200):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    for _ in range(10):
        g.replay()
    ts = []
    for _ in range(reps):
        a, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        g.replay()
        e.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(e))
    ts.sort()
    return ts[len(ts) // 2]


def timing():
    nl, hkv, g = 32, 8, 4
    for (b, s) in ((1, 16384), (1, 32768), (8, 16384)):
        pages, bt, sl, smul, omul = make_pages(b, s, hkv)
        sp = max(1, min(16, 264 // (b * hkv)))
        qs_ = [torch.randn(b, hkv * g, D, device="cuda", dtype=torch.bfloat16) for _ in range(nl)]
        ek, em = k8.ext(), mg.ext()

        def two():
            for q in qs_:
                o, ml, _ = k8.decode_paged(pages, bt, sl, mg.prep_q_rot(q, hkv, True), smul, omul, sp, 4)
                em.merge(o, ml)

        def one():
            for q in qs_:
                q8, qs, _ = mg.prep_q_rot8(q, hkv, True)
                em.merge(*ek.decode_k8_paged(pages, bt, sl, q8, qs, smul, omul, sp, 4))

        def prep_two():
            for q in qs_:
                k8.ext().prep_q8(mg.prep_q_rot(q, hkv, True))

        def prep_one():
            for q in qs_:
                mg.prep_q_rot8(q, hkv, True)

        t2, t1 = graph_time(two), graph_time(one)
        p2, p1 = graph_time(prep_two), graph_time(prep_one)
        print(f"TIMING B={b} S={s} splits={sp}, {nl} layers in one CUDA graph: decode+merge with two-launch prep "
              f"{t2 * 1e3 / nl:.2f} us/layer, fused {t1 * 1e3 / nl:.2f} us/layer (saves {(t2 - t1) * 1e3 / nl:.2f}); "
              f"prep alone {p2 * 1e3 / nl:.2f} vs {p1 * 1e3 / nl:.2f} us/layer", flush=True)
        del pages
        torch.cuda.empty_cache()


def main():
    print(torch.cuda.get_device_name(), "commit", os.environ.get("KV4_COMMIT", "unset"), flush=True)
    ok = prep_checks()
    ok &= decode_checks()
    print("all checks", "ok" if ok else "FAIL", flush=True)
    timing()


if __name__ == "__main__":
    main()

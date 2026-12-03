"""11-22: KV4_MERGE=v2 (merge.cu merge_sink_pool_v2_kernel) against the plugin's current sink merge
(merge_sink_pool_kernel), then kernel timing of prep + decode + merge with both. docs/smallbatch_merge_log.md.

--check (exit status 1 on any FAIL):
  A. random partials: B = 3 (sequence 0 valid sink slot, 1 no slot, 2 slot owned by another block), splits 1..64,
     G = 4 (GK 4), G = 8 (GK 8) and G = 7 (GK 8, padded rows), ~15% empty splits (m = -inf, l = 0, o = 0) plus an
     empty tail, split-0 weights on both sides of the 4-bit sink mass (so "all of split 0 in the sinks" occurs), also
     timing mode (no owner array) and a block id outside the sink map. Both kernels with an fp32 output
     (merge_sink_pool_f32 = the old kernel templated on its store): normwise max|v2 - old| / max|old| <= 1e-5 for
     max_warps 2, 8, 16. bf16 outputs: the old bf16 kernel equals bf16(old fp32) exactly (the templating changed
     nothing), and v2 bf16 differs from old bf16 by at most 1 bf16 ulp where it differs at all.
  B. real partials: decode_fp4_paged on NVFP4 pages with ragged lengths (64K, 20K, 300 tokens: many empty splits)
     at splits 16 / 33 / 64, then both merges (fp32 outputs), same tolerance.
--timing: B = 1, 2, 4 x 16K, 32K, 64K, 128K; splits 16, 32, 64 and the plugin's default; merge old and v2 (8 warps;
  16 warps too at 64 splits). As bench/smallbatch_splits.py: one CUDA graph of 32 layers (32 page pools) of
  prep_q_rot + decode_fp4_paged + merge, replay / 32, rounds alternating old / v2 (median of 3 rounds x 20 replays),
  and the mean kernel durations from one profiled replay. CSV: results/merge_v2/merge_v2_timing_<job>.csv.

    python bench/merge_v2_check.py --check --timing
"""
import argparse
import csv
import math
import os
import statistics
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kv4_hopper.cuda import decode_fp4 as df  # noqa: E402
from kv4_hopper.cuda import merge as mg  # noqa: E402
import profile_trace as pt  # noqa: E402
import smallbatch_splits as sbs  # noqa: E402

D, NSK, HKV = 128, 4, 8
SM = 1 / math.sqrt(D) * 1.4426950408889634
TOL = 1e-5
fails = []


def rel(a, b):
    return ((a - b).abs().max() / b.abs().max().clamp_min(1e-30)).item()


def bf16_ulps(a, b):
    """max |a - b| of two bf16 tensors in units of the bf16 ulp of max(|a|, |b|) (so a sign flip of two values near 0
    counts as ~1-2 ulps, not as the integer distance), and the fraction of elements that differ"""
    a, b = a.float(), b.float()
    x = torch.maximum(a.abs(), b.abs())
    ulp = torch.where(x > 0, torch.exp2(torch.floor(torch.log2(x.clamp_min(1e-38))) - 7), torch.ones_like(x))
    return ((a - b).abs() / ulp).max().item(), (a != b).float().mean().item()


def report(name, ok, msg, hard=True):
    """hard checks set the exit status (the fp32 tolerance, finiteness); soft ones (bf16 rounding) only print"""
    print(f"{'PASS' if ok else ('FAIL' if hard else 'WARN')} {name}: {msg}", flush=True)
    if not ok and hard:
        fails.append(name)


def random_case(B, splits, G, GK, seed, mode, dev):
    g = torch.Generator(device=dev).manual_seed(seed)
    rn = lambda *s: torch.randn(*s, generator=g, device=dev)  # noqa: E731
    ru = lambda *s: torch.rand(*s, generator=g, device=dev)  # noqa: E731
    o = rn(B, HKV, splits, GK, D)
    m = rn(B, HKV, splits, GK) * 3 + 2
    lsum = (ru(B, HKV, splits, GK) * 60 + 0.5) * 1024  # l carries 2^P_SHIFT
    lsum[:, :, 0] = (ru(B, HKV, GK) * 8 + 0.02) * 1024  # split 0: sometimes below the 4-bit sink mass
    empty = ru(B, HKV, splits, GK) < 0.15
    if splits > 4:
        empty[:, :, -max(1, splits // 5):] = True  # an empty tail (short sequence)
    empty[:, :, 0] = False  # split 0 always holds tokens (as in decode; else an invalid sequence would be 0 / 0)
    m = torch.where(empty, torch.full_like(m, -math.inf), m)
    lsum = torch.where(empty, torch.zeros_like(lsum), lsum)
    o = torch.where(empty[..., None], torch.zeros_like(o), o)
    ml = torch.stack([m, lsum], -1).contiguous()
    q = (rn(B, HKV * G, D)).to(torch.bfloat16).contiguous()
    qh = torch.zeros(B, HKV, 8, D, device=dev, dtype=torch.float16)
    qh[:, :, :G] = (rn(B, HKV, G, D)).half()
    P, nmap = 8, 64
    sk, sv, k4, v4 = ((rn(P, HKV, NSK, D) * s).to(torch.bfloat16).contiguous() for s in (2.0, 1.0, 2.0, 1.0))
    bt = torch.tensor([[10 + 3 * b, 7, 9] for b in range(B)], dtype=torch.int32, device=dev)
    smap = torch.full((nmap,), -1, dtype=torch.int32, device=dev)
    owner = torch.full((P,), -1, dtype=torch.int32, device=dev)
    smap[10], owner[2] = 2, 10            # sequence 0: valid
    smap[16], owner[5] = 5, 99            # sequence 2: slot owned by another block -> plain 4-bit
    if mode == "timing":                  # no owner array: every mapped block is valid
        owner = torch.empty(0, dtype=torch.int32, device=dev)
        smap[13] = 3                      # sequence 1 gets a slot too
    if mode == "outside":                 # sequence 1's block id beyond the sink map
        bt[1, 0] = nmap + 5
    return (o.contiguous(), ml, q, qh, bt, smap, owner, sk, sv, k4, v4, G, SM, 0.37, 0.21, mg.P_SHIFT)


def check_random(dev):
    M = mg.ext()
    worst = {}
    nbf = 0
    for G, GK in ((4, 4), (8, 8), (7, 8)):
        for mode in ("owner", "timing", "outside"):
            for splits in range(1, 65):
                seed = 1000 * G + 100 * ("owner", "timing", "outside").index(mode) + splits
                args = random_case(3, splits, G, GK, seed, mode, dev)
                old32 = M.merge_sink_pool_f32(*args)
                old16 = M.merge_sink_pool(*args)
                if not torch.equal(old16, old32.to(torch.bfloat16)):
                    report(f"A old-bf16-vs-f32 G{G} {mode} s{splits}", False, "templated store changed the old kernel", hard=False)
                if not torch.isfinite(old32).all():
                    report(f"A old finite G{G} {mode} s{splits}", False, "non-finite output of the old kernel")
                for mw in (2, 8, 16):
                    v32 = M.merge_sink_pool_v2(*args, mw, True)
                    r = rel(v32, old32)
                    key = (G, mw)
                    worst[key] = max(worst.get(key, 0.0), r)
                    if not (r <= TOL) or not torch.isfinite(v32).all():
                        report(f"A G{G} {mode} s{splits} w{mw}", False, f"rel {r:.2e}")
                v16 = M.merge_sink_pool_v2(*args, 8, False)
                u, frac = bf16_ulps(v16, old16)
                nbf = max(nbf, u)
                if u > 1:
                    report(f"A bf16 G{G} {mode} s{splits}", False, f"{u:.2f} ulps ({frac:.2%} differ)", hard=False)
    for (G, mw), r in sorted(worst.items()):
        report(f"A random partials G{G} max_warps {mw}", r <= TOL, f"worst normwise rel over splits 1..64 x 3 modes "
               f"{r:.2e} (tol {TOL:.0e})")
    report("A bf16 outputs", nbf <= 1, f"max {nbf:.2f} bf16 ulp between v2 and old", hard=False)


def check_real(dev):
    E, M = df.ext(), mg.ext()
    from kv4_hopper.cuda.store_fp4 import StoreNVFP4
    G, lens = 4, [65536, 20000, 300]
    B, npb = len(lens), 65536 // 64
    nb = B * npb + 8
    perm = torch.randperm(nb, generator=torch.Generator().manual_seed(3))[: B * npb]
    bt = perm.view(B, npb).to(torch.int32).to(dev).contiguous()
    pages = torch.zeros(nb, HKV, 9216, dtype=torch.uint8, device=dev)
    st = StoreNVFP4(dev, 0.02, 0.01, rot_k=True)
    for b in range(B):
        slots = (bt[b].long()[:, None] * 64 + torch.arange(64, device=dev)[None]).reshape(-1)[: lens[b]]
        st(torch.randn(lens[b], HKV, D, device=dev, dtype=torch.bfloat16) * 2,
           torch.randn(lens[b], HKV, D, device=dev, dtype=torch.bfloat16), slots, pages)
    sl = torch.tensor(lens, dtype=torch.int32, device=dev)
    q = torch.randn(B, HKV * G, D, device=dev, dtype=torch.bfloat16)
    P = 8
    sk, sv, k4, v4 = (torch.randn(P, HKV, NSK, D, device=dev, dtype=torch.bfloat16) * 0.5 for _ in range(4))
    smap = torch.full((nb,), -1, dtype=torch.int32, device=dev)
    owner = torch.full((P,), -1, dtype=torch.int32, device=dev)
    for b in (0, 2):  # sequence 1 has no sink slot
        smap[bt[b, 0].long()] = b
        owner[b] = bt[b, 0]
    qh = mg.prep_q_rot(q, HKV, True)
    worst = 0.0
    for sp in (16, 33, 64):
        o, ml = E.decode_fp4_paged(pages, bt, sl, qh, *st.decode_args(1 / math.sqrt(D)), sp, False, 0, G)
        args = (o, ml, q, qh, bt, smap, owner, sk, sv, k4, v4, G, SM, 0.02, 0.01, mg.P_SHIFT)
        old32 = M.merge_sink_pool_f32(*args)
        for mw in (8, 16):
            r = rel(M.merge_sink_pool_v2(*args, mw, True), old32)
            worst = max(worst, r)
            print(f"  real partials splits {sp} max_warps {mw}: rel {r:.2e}", flush=True)
    report("B real decode partials (ragged 64K / 20K / 300, splits 16 / 33 / 64)", worst <= TOL,
           f"worst normwise rel {worst:.2e}")


def plugin_splits(b, cap=16, ctas=264):
    return max(1, min(cap, ctas // max(1, b * HKV)))


def timing(dev, out_dir):
    E, M = df.ext(), mg.ext()
    tag = os.environ.get("SLURM_JOB_ID", "local")
    rows = []
    L, G = sbs.L, sbs.G
    for B in (1, 2, 4):
        for S in (16384, 32768, 65536, 131072):
            d = sbs.build(B, S, dev)
            pools, bt, sl, q, args = d["pools"], d["bt"], d["sl"], d["q"], d["args"]
            smap, owner, sk, sv, k4, v4 = d["sink"]
            spl = sorted({16, 32, 64, plugin_splits(B)})
            for sp in spl:
                variants = [("old", 0), ("v2", 8)] + ([("v2w16", 16)] if sp == 64 else [])
                graphs = {}
                for name, mw in variants:
                    def full(sp=sp, mw=mw):
                        for i in range(L):
                            qh = mg.prep_q_rot(q, HKV, True)
                            o, ml = E.decode_fp4_paged(pools[i], bt, sl, qh, *args, sp, False, 0, G)
                            a = (o, ml, q, qh, bt, smap, owner, sk, sv, k4, v4, G, sbs.SC * sbs.LOG2E, sbs.TS_K,
                                 sbs.TS_V, mg.P_SHIFT)
                            M.merge_sink_pool_v2(*a, mw, False) if mw else M.merge_sink_pool(*a)
                    graphs[name] = sbs.graph(full)
                ts = {n: [] for n, _ in variants}
                for _ in range(3):
                    for n, _ in variants:
                        ts[n].append(sbs.replay_us(graphs[n]) / L)
                base = None
                for n, mw in variants:
                    from torch.profiler import ProfilerActivity, profile
                    with profile(activities=[ProfilerActivity.CUDA]) as prof:
                        graphs[n].replay()
                        torch.cuda.synchronize()
                    tr = os.path.join(out_dir, f"_tmp_trace_{tag}.json")
                    prof.export_chrome_trace(tr)
                    ks = pt.kernels(pt.load(tr))
                    os.remove(tr)
                    kd = {}
                    for k in ks:
                        x = kd.setdefault(pt.kernel_category(k["name"]), [0, 0.0])
                        x[0] += 1
                        x[1] += k["dur"]
                    mean = {c: x[1] / x[0] for c, x in kd.items()}
                    t = statistics.median(ts[n])
                    kdc, km, kp = (mean.get(c, float("nan")) for c in ("kv4_decode", "kv4_merge_sink", "kv4_prep_q"))
                    if n == "old":
                        base = (t, kdc + km)
                    row = dict(gpu=torch.cuda.get_device_name(), commit=os.environ.get("KV4_COMMIT", "unset"), B=B,
                               S=S, splits=sp, plugin_default=int(sp == plugin_splits(B)), merge=n, max_warps=mw,
                               layer_us=f"{t:.2f}", layer_rounds=" ".join(f"{x:.2f}" for x in ts[n]),
                               k_prep_us=f"{kp:.2f}", k_dec_us=f"{kdc:.2f}", k_merge_us=f"{km:.2f}",
                               dec_plus_merge_us=f"{kdc + km:.2f}", layer_vs_old=f"{t / base[0]:.4f}",
                               dm_vs_old=f"{(kdc + km) / base[1]:.4f}")
                    rows.append(row)
                    print(f"TIME B={B} S={S:6d} splits={sp:2d} {n:5s}: layer {t:6.2f} us (rounds {row['layer_rounds']}); "
                          f"prep {kp:5.2f} dec {kdc:6.2f} merge {km:5.2f} dec+merge {kdc + km:6.2f}; "
                          f"layer/old {t / base[0]:.3f}, dec+merge/old {(kdc + km) / base[1]:.3f}", flush=True)
                del graphs
                torch.cuda.synchronize()
            del d, pools
            torch.cuda.empty_cache()
    path = os.path.join(out_dir, f"merge_v2_timing_{tag}.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", path, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    p.add_argument("--timing", action="store_true")
    p.add_argument("--out", default="results/merge_v2")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda")
    print(torch.cuda.get_device_name(), "commit", os.environ.get("KV4_COMMIT", "unset"), flush=True)
    if os.environ.get("KV4_CHECK_ONLY") == "1" and not a.timing:  # tests/gpu/test_cuda_kernels.py
        a.check = True
    if a.check:
        check_random(dev)
        check_real(dev)
        print(f"CHECK {'FAIL ' + ', '.join(fails) if fails else 'all PASS'}", flush=True)
        if fails:
            sys.exit(1)
    if a.timing:
        timing(dev, a.out)


if __name__ == "__main__":
    main()

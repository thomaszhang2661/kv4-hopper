"""11-22: split-count sweep of the plugin's decode path at small batch, kernel level (docs/prefill_smallbatch_profile.md,
question 2). The exact calls of integrations/vllm_plugin/kv4_vllm/backend.py _decode_attention for the recipe
(NVFP4 pages written by the store kernel, prep_q_rot, decode_fp4_paged, merge_sink_pool with valid BF16 sink slots),
Llama-3.1-8B head shape (32 q heads, 8 kv heads, head dim 128), shapes 1x16K, 1x64K, 4x32K.

Per split count:
  graph_layer_us   one CUDA graph of 32 "layers" (32 distinct page pools, so no layer hits L2 with another's pages),
                   each prep + decode + merge; replay time / 32. This is the in-step cost, launch gaps included.
  graph_decode_us  the same graph with the decode kernel only (q prepared once outside)
  k_prep/k_dec/k_merge_us   mean kernel durations inside the full graph (profiler), gap_us = what is left of
                   graph_layer_us (idle time between the three kernels and between layers)
  iso_write_us / iso_read_us  one prep + decode + merge call timed alone (bench_decode.timeit, median of 50) after an
                   L2 flush by writing (the paper tables' timer: up to ~60 MB of dirty lines are written back during
                   the call) or by reading (clean L2)
  bw_graph         bytes of the pages (B * 8 * S * 144) / graph_decode_us, as a fraction of 4.8 TB/s
CTAs = splits * 8 * B; 132 SMs, 2 CTAs per SM fit (80 KB shared memory each, __launch_bounds__(288, 2)).
Reference: a read-only reduction over the same bytes (sum of the pool as int32), read flush.

    python bench/smallbatch_splits.py [--shapes 1x16384,1x65536,4x32768] [--out results/profile_11-22]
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
from bench.bench_decode import timeit  # noqa: E402
from kv4_hopper.cuda import decode_fp4 as df  # noqa: E402
from kv4_hopper.cuda import merge as mg  # noqa: E402
from kv4_hopper.cuda.store_fp4 import StoreNVFP4  # noqa: E402
import profile_trace as pt  # noqa: E402

HQ, HKV, D, G, L, NSK = 32, 8, 128, 4, 32, 4
SC = 1 / math.sqrt(D)
LOG2E = 1.4426950408889634
PEAK = 4.8e12
TS_K, TS_V = 0.02, 0.01
SPLITS = {1: [4, 8, 16, 24, 32, 33, 48, 64, 128], 4: [2, 4, 8, 12, 16, 24, 32, 64]}


def plugin_splits(b, cap):
    return max(1, min(cap, (2 * 132) // max(1, b * HKV)))


def build(B, S, dev):
    npb = S // 64
    nb = B * npb + 16
    perm = torch.randperm(nb, generator=torch.Generator().manual_seed(B * 7 + S))[: B * npb]
    bt = perm.view(B, npb).to(torch.int32).to(dev).contiguous()
    pages = torch.zeros(nb, HKV, 9216, dtype=torch.uint8, device=dev)
    st = StoreNVFP4(dev, TS_K, TS_V, rot_k=True)
    for b in range(B):
        slots = (bt[b].long()[:, None] * 64 + torch.arange(64, device=dev)[None]).reshape(-1)
        k = torch.randn(S, HKV, D, device=dev, dtype=torch.bfloat16) * 2
        v = torch.randn(S, HKV, D, device=dev, dtype=torch.bfloat16)
        st(k, v, slots, pages)
        del k, v
    pools = [pages] + [pages.clone() for _ in range(L - 1)]
    sl = torch.full((B,), S, dtype=torch.int32, device=dev)
    P = max(8, B)
    bf = dict(device=dev, dtype=torch.bfloat16)
    sk, sv, k4, v4 = (torch.randn(P, HKV, NSK, D, **bf) * 0.5 for _ in range(4))
    owner = torch.full((P,), -1, dtype=torch.int32, device=dev)
    smap = torch.full((nb,), -1, dtype=torch.int32, device=dev)
    for b in range(B):  # every sequence has a valid sink slot (the recipe's normal path)
        smap[bt[b, 0].long()] = b
        owner[b] = bt[b, 0]
    q = torch.randn(B, HQ, D, **bf).contiguous()
    return dict(pools=pools, bt=bt, sl=sl, sink=(smap, owner, sk, sv, k4, v4), q=q, args=st.decode_args(SC))


def graph(fn):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    return g


def replay_us(g, reps=20):
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        g.replay()
        b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b) * 1e3)
    return statistics.median(ts)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shapes", default="1x16384,1x65536,4x32768")
    p.add_argument("--out", default="results/profile_11-22")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda")
    E, M = df.ext(), mg.ext()
    print(torch.cuda.get_device_name(), "commit", os.environ.get("KV4_COMMIT", "unset"), flush=True)
    rows = []
    for shape in a.shapes.split(","):
        B, S = map(int, shape.split("x"))
        d = build(B, S, dev)
        pools, bt, sl, q, args = d["pools"], d["bt"], d["sl"], d["q"], d["args"]
        smap, owner, sk, sv, k4, v4 = d["sink"]
        nbytes = B * HKV * S * 144
        print(f"SHAPE {shape}: pages {nbytes / 1e6:.1f} MB per layer; plugin splits for KV4_MAX_SPLITS 8/16/32/64: "
              f"{[plugin_splits(B, c) for c in (8, 16, 32, 64)]}", flush=True)
        os.environ["KV4_FLUSH"] = "read"
        ref = timeit(lambda: pools[0].view(torch.int32).sum())
        print(f"REF {shape}: read-only reduction over the same bytes {ref * 1e3:.1f} us "
              f"({nbytes / (ref * 1e-3) / PEAK:.0%} of peak)", flush=True)
        qh0 = mg.prep_q_rot(q, HKV, True)
        for sp in SPLITS.get(B, SPLITS[4]):
            def layer(i, sp=sp):
                qh = mg.prep_q_rot(q, HKV, True)
                o, ml = E.decode_fp4_paged(pools[i], bt, sl, qh, *args, sp, False, 0, G)
                return M.merge_sink_pool(o, ml, q, qh, bt, smap, owner, sk, sv, k4, v4, G, SC * LOG2E, TS_K, TS_V,
                                         mg.P_SHIFT)

            def full(sp=sp):
                for i in range(L):
                    layer(i, sp)

            def dec_only(sp=sp):
                for i in range(L):
                    E.decode_fp4_paged(pools[i], bt, sl, qh0, *args, sp, False, 0, G)

            gf, gd = graph(full), graph(dec_only)
            t_full, t_dec = replay_us(gf) / L, replay_us(gd) / L
            from torch.profiler import ProfilerActivity, profile
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                gf.replay()
                torch.cuda.synchronize()
            tr = os.path.join(a.out, "_tmp_trace.json")
            prof.export_chrome_trace(tr)
            ks = pt.kernels(pt.load(tr))
            os.remove(tr)
            busy, span, pre = pt.gaps(ks)
            kd = {}
            for k, gp in zip(ks, pre):
                c = pt.kernel_category(k["name"])
                x = kd.setdefault(c, [0, 0.0, 0.0])
                x[0] += 1
                x[1] += k["dur"]
                x[2] += gp
            mean = {c: (x[1] / x[0], x[2] / x[0]) for c, x in kd.items()}
            os.environ["KV4_FLUSH"] = "write"
            iso_w = timeit(lambda: layer(0)) * 1e3
            os.environ["KV4_FLUSH"] = "read"
            iso_r = timeit(lambda: layer(0)) * 1e3
            iso_dr = timeit(lambda: E.decode_fp4_paged(pools[0], bt, sl, qh0, *args, sp, False, 0, G)) * 1e3
            kp, kdc, km = (mean.get(c, (float("nan"), 0))[0] for c in ("kv4_prep_q", "kv4_decode", "kv4_merge_sink"))
            row = dict(gpu=torch.cuda.get_device_name(), commit=os.environ.get("KV4_COMMIT", "unset"), shape=shape,
                       splits=sp, ctas=sp * HKV * B, graph_layer_us=f"{t_full:.2f}", graph_decode_us=f"{t_dec:.2f}",
                       k_prep_us=f"{kp:.2f}", k_dec_us=f"{kdc:.2f}", k_merge_us=f"{km:.2f}",
                       gap_us=f"{t_full - kp - kdc - km:.2f}",
                       gap_before_dec_us=f"{mean.get('kv4_decode', (0, 0))[1]:.2f}",
                       gap_before_merge_us=f"{mean.get('kv4_merge_sink', (0, 0))[1]:.2f}",
                       gap_before_prep_us=f"{mean.get('kv4_prep_q', (0, 0))[1]:.2f}",
                       iso_write_us=f"{iso_w:.2f}", iso_read_us=f"{iso_r:.2f}", iso_dec_read_us=f"{iso_dr:.2f}",
                       bw_graph=f"{nbytes / (t_dec * 1e-6) / PEAK:.3f}", bw_kernel=f"{nbytes / (kdc * 1e-6) / PEAK:.3f}",
                       ref_read_us=f"{ref * 1e3:.2f}")
            rows.append(row)
            print(f"SPLIT {shape} s={sp:3d} CTAs {sp * HKV * B:4d}: layer {t_full:6.2f} us (prep {kp:5.2f} + dec "
                  f"{kdc:6.2f} + merge {km:5.2f} + gaps {t_full - kp - kdc - km:5.2f}); decode-only graph {t_dec:6.2f} us "
                  f"({nbytes / (t_dec * 1e-6) / PEAK:.0%} of peak; kernel {nbytes / (kdc * 1e-6) / PEAK:.0%}); "
                  f"isolated prep+dec+merge write-flush {iso_w:6.2f} read-flush {iso_r:6.2f}, decode alone read "
                  f"{iso_dr:6.2f}", flush=True)
            del gf, gd
            torch.cuda.synchronize()
        del d, pools
        torch.cuda.empty_cache()
    out = os.path.join(a.out, f"smallbatch_splits_{os.environ.get('SLURM_JOB_ID', 'local')}.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()

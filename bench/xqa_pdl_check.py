"""12-01: does XQA's default PDL bias the paper's XQA FP8 numbers (tab:fa4, abstract "1.10-1.48x")?

The FlashInfer PR benchmark (flashinfer_port_plan.md, 12276255) found XQA 14-16% slower with enable_pdl on (FlashInfer's
SM90 default, and how vLLM 0.33 and every paper script call it) when calls run back to back in one CUDA graph. The
paper's timer (bench.bench_decode.timeit) writes a 256 MB flush buffer before every timed call, so an XQA call never
follows another XQA call there. This script times the paper's XQA FP8 call (same inputs as bench/fa4_fp8_bench.py
part_paged: seed 0, E4M3 scale 1, HND pages 16/32/64/128, workspace 512 MB) with enable_pdl None (default) and False:
  eager   timeit(call)                    the paper's eager timer
  graph   timeit(replay of a 1-call graph) the paper's tab:fa4 timer (fa4_fp8_bench.time_both)
  b2b     timeit(replay of a 10-call graph) / 10   positive control: back-to-back calls, as the PR benchmark

    python bench/xqa_pdl_check.py --tag v1
"""
import argparse
import csv
import math
import os
from pathlib import Path

import torch

from bench.bench_decode import timeit
from bench.fa4_fp8_bench import HKV, HQ, D, PAGES, SHAPES, SM, inputs
from bench.xqa_compare import paged

ROOT = Path(__file__).resolve().parent.parent
N_B2B = 10


def graph_of(fn, n):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(n):
            fn()
    torch.cuda.synchronize()
    return g


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="v1")
    p.add_argument("--shapes", default=SHAPES)
    args = p.parse_args()
    from flashinfer.decode import xqa_batch_decode_with_kv_cache
    import flashinfer

    gpu, commit = torch.cuda.get_device_name(), os.environ.get("KV4_COMMIT", "unset")
    print(gpu, "commit", commit, "flashinfer", flashinfer.__version__, "torch", torch.__version__, flush=True)
    ws = torch.zeros(512 * 2**20, dtype=torch.uint8, device="cuda")
    rows, summary = [], []
    for shape in args.shapes.split(","):
        b, s = map(int, shape.split("x"))
        q, k, v = inputs(b, s)
        k8c, v8c = k.to(torch.float8_e4m3fn), v.to(torch.float8_e4m3fn)
        qb = q.to(torch.bfloat16)
        del q, k, v
        res = {}
        for page in PAGES:
            if s % page:
                continue
            kpg, vpg = paged(k8c, b, s, page), paged(v8c, b, s, page)
            bt = torch.arange(b * (s // page), dtype=torch.int32, device="cuda").reshape(b, s // page)
            sl = torch.full((b,), s, dtype=torch.uint32, device="cuda")
            ob = torch.empty(b, HQ, D, dtype=torch.bfloat16, device="cuda")
            for pdl in (None, False):
                def call():
                    xqa_batch_decode_with_kv_cache(qb, (kpg, vpg), ws, bt, sl, s, bmm1_scale=SM, bmm2_scale=1.0,
                                                   out=ob, kv_layout="HND", enable_pdl=pdl)
                t = {"eager": timeit(call)}
                g1 = graph_of(call, 1)
                t["graph"] = timeit(g1.replay)
                del g1
                g10 = graph_of(call, N_B2B)
                t["b2b"] = timeit(g10.replay) / N_B2B
                del g10
                for timing, ms in t.items():
                    res[(timing, pdl, page)] = ms
                    rows.append(dict(gpu=gpu, commit=commit, tag=args.tag, batch=b, ctx=s, page=page,
                                     enable_pdl=str(pdl), timing=timing, ms=f"{ms:.4f}"))
                print(f"B={b:3d} S={s:6d} page={page:3d} pdl={str(pdl):5s} " +
                      " ".join(f"{kk} {vv:.4f}" for kk, vv in t.items()) + " ms", flush=True)
            del kpg, vpg, bt, sl, ob
        summary.append((b, s, res))
        del k8c, v8c, qb
        torch.cuda.empty_cache()
    out = ROOT / "results" / f"xqa_pdl_check_H200_{args.tag}.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", out, flush=True)
    print("\nbest over pages, ms; ratio = default (PDL on) / PDL off (> 1: the default is slower)")
    print(f"{'shape':>10} " + " ".join(f"{t + '_on':>10} {t + '_off':>10} {'ratio':>6}" for t in ("eager", "graph", "b2b")))
    for b, s, res in summary:
        cells = []
        for t in ("eager", "graph", "b2b"):
            on = min((ms, pg) for (tt, pdl, pg), ms in res.items() if tt == t and pdl is None)
            off = min((ms, pg) for (tt, pdl, pg), ms in res.items() if tt == t and pdl is False)
            cells.append(f"{on[0]:7.4f}p{on[1]:<3d}{off[0]:7.4f}p{off[1]:<3d}{on[0] / off[0]:6.3f}")
        print(f"{b:>3d}x{s:<6d} " + " ".join(cells), flush=True)


if __name__ == "__main__":
    main()

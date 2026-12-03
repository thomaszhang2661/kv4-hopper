"""11-22 (P4): is the Qwen2.5-7B-Instruct B = 1 deficit (ours 3% slower than XQA FP8) caused by G = 7 padded to 8?

Kernel level, 4 KV heads (Qwen2.5-7B-Instruct), same KV bytes for every G. The plugin runs G = 7 through the gqa = 8
kernel with query row 7 zero (kv4_vllm/backend.py: gk = 4 if g <= 4 else 8). Per shape and G in {4, 7, 8}
(HQ = 16, 28, 32), timed together with the split merge (the number of final_table.py):
  ours_nvfp4  the paged NVFP4 kernel, splits = the plugin's rule min(16, 264 // (B * HKV)), and 16 / 32 for comparison
  xqa_fp8     XQA (flashinfer.decode.xqa_batch_decode_with_kv_cache), page 64, FP8 E4M3 cache, BF16 query
Cache and query values are random (timing only); the same K / V tensors serve every G, only the query changes.
Eager (CUDA events, L2 flush as bench_decode.timeit) and CUDA-graph replay.

    python bench/g7_check.py --tag v1
"""
import argparse
import csv
import math
import os
from pathlib import Path

import torch

from bench.bench_decode import PEAK_GBS, quantize_chunked, timeit
from bench.final_table_recipe import graph_time
from kv4_hopper.cuda import decode_fp4 as df
from kv4_hopper.cuda import merge as mg

HKV, D = 4, 128
SM = 1 / math.sqrt(D)
SHAPES = "1x16384,1x31744,8x16384,8x31744,32x16384,64x8192,128x8192"
PAGE = 64


def q_rows(q, g, gk):
    """(B, HKV*g, D) -> (B, HKV, 8, D) fp16 with rows g..7 zero (what the plugin passes for G = 7 and G = 4)."""
    b = q.shape[0]
    qh = torch.zeros(b, HKV, 8, D, device=q.device, dtype=torch.float16)
    qh[:, :, :g] = q.reshape(b, HKV, g, D).half()
    return qh if gk == 8 else qh.contiguous()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="v1")
    p.add_argument("--shapes", default=SHAPES)
    args = p.parse_args()
    from flashinfer.decode import xqa_batch_decode_with_kv_cache
    gpu = torch.cuda.get_device_name()
    peak = next((v for k, v in PEAK_GBS.items() if k in gpu), float("nan"))
    commit = os.environ.get("KV4_COMMIT", "unset")
    print(gpu, "commit", commit, flush=True)
    ef, em = df.ext(), mg.ext()
    ws = torch.zeros(512 * 2**20, dtype=torch.uint8, device="cuda")
    rows = []
    for shape in args.shapes.split(","):
        b, s = map(int, shape.split("x"))
        torch.manual_seed(0)
        k = torch.randn(b, HKV, s, D, device="cuda", dtype=torch.bfloat16)
        v = torch.randn_like(k)
        kq, vq = quantize_chunked(k, "nvfp4", chunk=1), quantize_chunked(v, "nvfp4", chunk=1)
        a = df.args_for(kq, vq, SM)
        pages, bt, _ = df.pack_pages(a[0], [s] * b, poison=False)
        sl = torch.full((b,), s, dtype=torch.int32, device="cuda")
        del kq, vq
        k8, v8 = k.to(torch.float8_e4m3fn), v.to(torch.float8_e4m3fn)
        kp = k8.reshape(b, HKV, s // PAGE, PAGE, D).permute(0, 2, 1, 3, 4).reshape(-1, HKV, PAGE, D).contiguous()
        vp = v8.reshape(b, HKV, s // PAGE, PAGE, D).permute(0, 2, 1, 3, 4).reshape(-1, HKV, PAGE, D).contiguous()
        xbt = torch.arange(b * (s // PAGE), dtype=torch.int32, device="cuda").reshape(b, s // PAGE)
        xsl = torch.full((b,), s, dtype=torch.uint32, device="cuda")
        del k, v, k8, v8
        rule = max(1, min(16, 264 // (b * HKV)))
        for g in (4, 7, 8):
            hq, gk = HKV * g, 4 if g <= 4 else 8
            q = torch.randn(b, hq, D, device="cuda")
            qh = q_rows(q, g, gk)
            qb = q.to(torch.bfloat16)
            nb4, nb8 = b * HKV * s * 2 * 72, b * HKV * s * 2 * 128

            def rec(impl, cfg, fn, nbytes):
                t = timeit(fn)
                tg = graph_time(fn)
                rows.append(dict(gpu=gpu, commit=commit, tag=args.tag, impl=impl, config=cfg, g=g, hq=hq, hkv=HKV,
                                 batch=b, ctx=s, ms=f"{t:.4f}", graph_ms="" if tg is None else f"{tg:.4f}",
                                 gbs=f"{nbytes / t / 1e6:.0f}", peak_frac=f"{nbytes / t / 1e6 / peak:.3f}"))
                print(f"{impl:11s} G={g} B={b:3d} S={s:6d} {cfg:10s} {t:8.4f} ms  graph "
                      f"{'' if tg is None else f'{tg:8.4f}'}  {nbytes / t / 1e6:6.0f} GB/s", flush=True)

            for sp in sorted({rule, 16, 32}):
                if sp * HKV * b > 32768 or sp > s // 256:
                    continue
                rec("ours_nvfp4", f"splits={sp}" + ("(rule)" if sp == rule else ""),
                    lambda sp=sp: em.merge(*ef.decode_fp4_paged(pages, bt, sl, qh, a[1], a[2], a[3], a[4], sp, a[5],
                                                                0, gk)), nb4)
            out = torch.empty(b, hq, D, dtype=torch.bfloat16, device="cuda")

            def run_x():
                return xqa_batch_decode_with_kv_cache(qb, (kp, vp), ws, xbt, xsl, s, bmm1_scale=SM, bmm2_scale=1.0,
                                                      out=out, kv_layout="HND")
            try:
                run_x()
                torch.cuda.synchronize()
                rec("xqa_fp8", f"page={PAGE}", run_x, nb8)
            except Exception as ex:  # noqa: BLE001
                print(f"xqa G={g} B={b} S={s} failed: {str(ex).splitlines()[0][:160]}", flush=True)
            del q, qh, qb, out
        del a, pages, bt, kp, vp
        torch.cuda.empty_cache()
    gtag = next((k for k in PEAK_GBS if k in gpu), gpu.replace(" ", "_"))
    out = Path(__file__).resolve().parent.parent / "results" / f"g7_check_{gtag}_{args.tag}.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", out, flush=True)
    # summary: per shape, ours at the rule and at the best split, and XQA, for each G; ratios G7 / G8
    by = {}
    for r in rows:
        by.setdefault((int(r["batch"]), int(r["ctx"]), int(r["g"])), []).append(r)
    print("\nshape       G  ours_rule  ours_best(sp)  xqa     xqa/ours_rule  xqa/ours_best   (ms, eager)")
    for (b, s, g), rs in sorted(by.items()):
        o = [r for r in rs if r["impl"] == "ours_nvfp4"]
        rl = next(float(r["ms"]) for r in o if "(rule)" in r["config"])
        bs = min(o, key=lambda r: float(r["ms"]))
        xq = next((float(r["ms"]) for r in rs if r["impl"] == "xqa_fp8"), float("nan"))
        print(f"{b:3d}x{s:<6d} {g}  {rl:8.4f}  {float(bs['ms']):8.4f} ({bs['config'][7:9]:>2s})  {xq:8.4f}  "
              f"{xq / rl:8.2f}x  {xq / float(bs['ms']):8.2f}x", flush=True)


if __name__ == "__main__":
    main()

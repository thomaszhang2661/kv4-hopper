"""12-03: which side of the paged NVFP4 kernel's pipeline sets its time? (docs/prereg_pipeline_trace_12-03.md)

Three JIT builds of kv4_hopper/cuda/decode_fp4.cu with the shipped flags:
  base   no extra define: the shipped kernel (same source, same flags as the wheel's module)
  trace  -DKV4_TRACE: clock64 marks around the producer's empty-wait, the consumers' full-wait, the two
         warpgroup barriers and four stage phases; per-warp sums for every CTA, per-stage clocks for 8 CTAs
  pf     -DKV4_PREFETCH_L2: the producer also prefetches the pages of stage it + 2 into L2 (experiment B)

Per shape (Llama-3.1-8B heads, the plugin's own pages written by StoreNVFP4, as kv4-bench): best split of `base`
under the paper's timer, then trace and pf at that split. Outputs of trace and pf must equal base bit for bit.
One process = one timing of each variant (order rotated by --proc) and 10 traced calls. `--summarize` combines the
processes' JSON files and applies the pre-registered rules.

    python bench/trace_pipeline.py run --proc 0 --out results/pipeline_trace/run_<job>_0.json
    python bench/trace_pipeline.py summarize results/pipeline_trace/run_<job>_*.json
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHAPES = ((32, 16384), (8, 65536), (16, 32768))
PEAK = 4800e9            # H200 SXM HBM, bytes / s
READ_ONLY = 0.94         # read-only ceiling (93-95%, v3 App.)
BYTES_PER_TOKEN = 144    # K and V per token and KV head at head dim 128
VARIANTS = ("base", "trace", "pf")
TRACED_CALLS = 10
NCW = 8                  # consumer warps; warp 8 is the producer
# trace slots (decode_fp4.cu): consumer 0 full-wait, 1 K+QK, 2 softmax (+2 barriers), 3 V+PV, 4 O update + arrive,
# 5 barrier time, 6 steady stages, 7 stages not yet arrived, 8 issue->seen (those), 9 issue->seen (all), 10 total;
# producer 0 empty-wait, 6 stages, 10 total; warp 0: 12 cycles, 13 globaltimer ns since kernel entry


def build(variant):
    from torch.utils.cpp_extension import load
    from kv4_hopper.cuda import _build
    here = ROOT / "kv4_hopper" / "cuda"
    _, flags = _build.MODULES["decode_fp4"]
    extra = {"base": [], "trace": ["-DKV4_TRACE"], "pf": ["-DKV4_PREFETCH_L2"]}[variant]
    return load(name=f"kv4_pipetrace_{variant}", sources=[str(here / "decode_fp4.cu")],
                extra_include_paths=[str(here)], extra_cflags=_build.CFLAGS,
                extra_cuda_cflags=[*flags, *extra, "--ptxas-options=-v"], verbose=True)


def make_case(b, s):
    """The plugin's pages for random K / V (kv4_vllm.bench.kv4_nvfp4, without the reference)."""
    import torch
    from kv4_vllm import bench as kb
    from kv4_hopper.cuda import merge as mg
    from kv4_hopper.cuda.store_fp4 import StoreNVFP4
    q, k, v = kb.inputs(b, s)
    amax = lambda x: max(float(t.abs().amax()) for t in x)  # noqa: E731
    st = StoreNVFP4("cuda", amax(k) / (6 * 448), amax(v) / (6 * 448), rot_k=True)
    npg = s // kb.PAGE
    total = b * npg
    gen = torch.Generator().manual_seed(0)
    phys = torch.randperm(total + 7, generator=gen)[:total]
    bt = phys.view(b, npg).to(device="cuda", dtype=torch.int32).contiguous()
    pages = torch.zeros(total + 7, kb.HKV, StoreNVFP4.PAGE_BYTES, dtype=torch.uint8, device="cuda")
    tok = torch.arange(s, device="cuda")
    for i in range(b):
        slots = bt[i].long()[tok // kb.PAGE] * kb.PAGE + tok % kb.PAGE
        st(k[i].transpose(0, 1).contiguous(), v[i].transpose(0, 1).contiguous(), slots, pages)
    del k, v
    sl = torch.full((b,), s, dtype=torch.int32, device="cuda")
    qh = mg.prep_q_rot(q.to(torch.bfloat16), kb.HKV, True)
    return dict(pages=pages, bt=bt, sl=sl, qh=qh, args=st.decode_args(kb.SM), bytes=b * s * kb.HKV * BYTES_PER_TOKEN)


def caller(ext, case, sp):
    from kv4_vllm import bench as kb
    smul, omul, nbk, nbv = case["args"]
    p, bt, sl, qh = case["pages"], case["bt"], case["sl"], case["qh"]
    return lambda: ext.decode_fp4_paged(p, bt, sl, qh, smul, omul, nbk, nbv, sp, False, 0, kb.G)


def trace_metrics(sm):
    """sm: (CTAs, 9, 16) int64 sums of one call -> medians over CTAs with steady stages."""
    import torch
    sm = sm.double()
    c, p = sm[:, :NCW], sm[:, NCW]
    ok = (c[:, :, 6].min(1).values > 0) & (c[:, :, 10].min(1).values > 0) & (p[:, 10] > 0)
    c, p, w0 = c[ok], p[ok], sm[ok, 0]
    tot = c[:, :, 10]
    med = lambda x: float(x.median())  # noqa: E731
    share = lambda k: med((c[:, :, k] / tot).mean(1))  # noqa: E731
    mhz = w0[:, 12] / w0[:, 13] * 1e3
    m = {
        "ctas": int(ok.sum()),
        "f_c": share(0), "phase_kqk": share(1), "phase_softmax": share(2), "phase_vpv": share(3),
        "phase_epi": share(4), "barriers": share(5),
        "closure": med(((c[:, :, 0] + c[:, :, 1] + c[:, :, 2] + c[:, :, 3] + c[:, :, 4]) / tot).mean(1)),
        "f_p": med(p[:, 0] / p[:, 10]),
        "waited_frac": med((c[:, :, 7] / c[:, :, 6]).mean(1)),
        "stage_cycles": med((tot / c[:, :, 6]).mean(1)),
        "issue_to_seen_cycles": med((c[:, :, 9] / c[:, :, 6]).mean(1)),
        "sm_mhz": med(mhz),
    }
    waited = c[:, :, 7].sum(1)
    lat = (c[:, :, 8].sum(1) / waited.clamp(min=1))[waited > 0]
    m["latency_waited_cycles"] = med(lat) if lat.numel() else None
    for k in ("stage_cycles", "issue_to_seen_cycles", "latency_waited_cycles"):
        if m[k] is not None:
            m[k.replace("cycles", "ns")] = m[k] / m["sm_mhz"] * 1e3
    return m


def run(args):
    import torch
    from kv4_vllm import bench as kb
    exts = {v: build(v) for v in VARIANTS}
    print("built:", ", ".join(VARIANTS), flush=True)
    timer = kb.Timer("paper", args.reps)
    order = VARIANTS[args.proc % 3:] + VARIANTS[:args.proc % 3]
    res = {"proc": args.proc, "gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "shapes": {}}
    for b, s in SHAPES:
        key = f"{b}x{s}"
        print(f"\n-- {key}", flush=True)
        case = make_case(b, s)
        splits = [sp for sp in kb.SPLITS if s % (sp * 256) == 0 and sp * kb.HKV * b <= 32768]
        by = {sp: timer(caller(exts["base"], case, sp)) for sp in splits}
        sp = min(by, key=by.get)
        print("  base by split:", {k: round(v, 4) for k, v in by.items()}, "-> best", sp, flush=True)
        ncta = sp * kb.HKV * b
        maxst = -(-s // (256 * sp))
        tsum = torch.zeros(ncta, NCW + 1, exts["trace"].TRACE_SLOTS, dtype=torch.int64, device="cuda")
        tst = torch.zeros(exts["trace"].TRACE_SAMPLE, NCW + 1, maxst, 8, dtype=torch.int64, device="cuda")
        exts["trace"].set_trace(tsum, tst, maxst)
        outs = {v: caller(exts[v], case, sp)() for v in VARIANTS}
        torch.cuda.synchronize()
        eq = {v: all(torch.equal(a, b_) for a, b_ in zip(outs["base"], outs[v])) for v in ("trace", "pf")}
        print("  bit-identical to base:", eq, flush=True)
        ms = {v: timer(caller(exts[v], case, sp)) for v in order}
        per_call = []
        for _ in range(TRACED_CALLS):
            tsum.zero_(), tst.zero_()
            timer.flush.zero_()
            caller(exts["trace"], case, sp)()
            torch.cuda.synchronize()
            per_call.append(trace_metrics(tsum.cpu()))
        stage_path = Path(args.out).with_name(Path(args.out).stem + f"_stages_{key}.pt")
        torch.save(tst.cpu(), stage_path)
        metrics = {k: (statistics.median([m[k] for m in per_call]) if per_call[0][k] is not None else None)
                   for k in per_call[0]}
        frac = case["bytes"] / (ms["base"] * 1e-3) / PEAK
        res["shapes"][key] = {"split": sp, "ms": ms, "by_split": by, "bit_identical": eq, "peak_frac": frac,
                              "gap": 1 - frac / READ_ONLY, "trace": metrics, "stage_file": str(stage_path)}
        print(f"  ms base {ms['base']:.4f} trace {ms['trace']:.4f} pf {ms['pf']:.4f} | peak {frac:.3f} "
              f"gap {1 - frac / READ_ONLY:.3f}", flush=True)
        print("  trace:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in metrics.items()}, flush=True)
        del case, tsum, tst, outs
        torch.cuda.empty_cache()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1))
    print("wrote", args.out, flush=True)
    return 0 if all(all(v["bit_identical"].values()) for v in res["shapes"].values()) else 1


def summarize(args):
    runs = [json.loads(Path(f).read_text()) for f in args.files]
    med = statistics.median
    rows, overhead_ok, r1, r2, b1, b2 = {}, True, 0, 0, 0, 0
    for key in runs[0]["shapes"]:
        sh = [r["shapes"][key] for r in runs]
        ms = {v: med([x["ms"][v] for x in sh]) for v in VARIANTS}
        tr = {k: med([x["trace"][k] for x in sh]) for k in sh[0]["trace"] if sh[0]["trace"][k] is not None}
        gap = med([x["gap"] for x in sh])
        ov, pf = ms["trace"] / ms["base"] - 1, ms["pf"] / ms["base"] - 1
        overhead_ok &= ov <= 0.03
        r1 += tr["f_c"] >= 0.5 * gap
        r2 += tr["f_c"] <= 0.05 and tr["f_p"] >= 0.5
        b1 += -pf >= 0.05 / (1 + 0.05)   # pf at least 5% faster: base / pf >= 1.05
        b2 += abs(pf) <= 0.02
        rows[key] = dict(ms=ms, overhead=ov, pf_change=pf, gap=gap, split=sh[0]["split"],
                         identical=all(all(x["bit_identical"].values()) for x in sh), **tr)
        print(f"{key}: split {sh[0]['split']} base {ms['base']:.4f} ms (peak {1 - gap:.3f} of the read-only ceiling "
              f"x {READ_ONLY}) trace {ov:+.1%} pf {pf:+.1%} identical {rows[key]['identical']}")
        print(f"   f_c {tr['f_c']:.3f} (0.5 gap = {0.5 * gap:.3f}) f_p {tr['f_p']:.3f} waited {tr['waited_frac']:.3f} "
              f"| K+QK {tr['phase_kqk']:.3f} softmax {tr['phase_softmax']:.3f} V+PV {tr['phase_vpv']:.3f} "
              f"epi {tr['phase_epi']:.3f} barriers {tr['barriers']:.3f} closure {tr['closure']:.3f}")
        print(f"   stage {tr.get('stage_ns', float('nan')):.0f} ns, issue->seen {tr.get('issue_to_seen_ns', float('nan')):.0f}"
              f" ns, latency when waited {tr.get('latency_waited_ns', float('nan')):.0f} ns, SM {tr['sm_mhz']:.0f} MHz"
              f"{' (below 1900)' if tr['sm_mhz'] < 1900 else ''}")
    n = len(rows)
    if not overhead_ok:
        verdict = "PERTURBED (trace overhead > 3% at some shape; rerun with sums only)"
    elif r1 >= 2:
        verdict = "R1 H_load"
    elif r2 >= 2:
        verdict = "R2 H_cons"
    else:
        verdict = "MIXED"
    bv = "agrees with R1" if b1 >= 2 else ("agrees with R2" if b2 == n else "neither")
    print(f"RESULT A: {verdict} (R1 at {r1}/{n}, R2 at {r2}/{n} shapes) | RESULT B: prefetch {bv} "
          f"(>= 5% faster at {b1}/{n}, within 2% at {b2}/{n}) | processes {len(runs)}")
    if args.out:
        Path(args.out).write_text(json.dumps({"rows": rows, "verdict_a": verdict, "verdict_b": bv,
                                              "files": args.files}, indent=1))
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--proc", type=int, default=0)
    r.add_argument("--reps", type=int, default=50)
    r.add_argument("--out", required=True)
    s = sub.add_parser("summarize")
    s.add_argument("files", nargs="+")
    s.add_argument("--out")
    a = ap.parse_args()
    return run(a) if a.cmd == "run" else summarize(a)


if __name__ == "__main__":
    sys.exit(main())

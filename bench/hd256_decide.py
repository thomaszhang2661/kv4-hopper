"""12-03: the decision rules of docs/prereg_hd256_step0_12-03.md, applied to the step-0 outputs (fixed with the prereg).

    python bench/hd256_decide.py results/hd256/kernels_v1_<job>.csv results/hd256/vllm_summary_Qwen3.5-27B-FP8_*_<job>.csv
"""
import csv
import sys

PEAK = 4800e9  # B/s
D, HKV, LAYERS = 256, 4, 16  # Qwen3.5-27B: 4 KV heads, 16 full-attention layers
DECISION_SHAPES = [(8, 65536), (32, 16384), (32, 32768)]
GATE = (32, 32768)
EFF = (0.55, 0.65, 0.75)  # assumed fraction of peak for a D = 256 kernel; 0.65 decides, the others are sensitivity


def nvfp4_bytes(b, s):
    return b * HKV * s * (D // 2 + D // 16) * 2


def fp8_bytes(b, s):
    return b * HKV * s * D * 2


def main(paths):
    kern = [r for p in paths if "kernels_" in p for r in csv.DictReader(open(p))]
    vll = [r for p in paths if "vllm_summary_" in p for r in csv.DictReader(open(p))]
    kern = [r for r in kern if r["heads"] == "qwen35"]

    def best(b, s, impls):
        rs = [r for r in kern if int(r["batch"]) == b and int(r["ctx"]) == s and r["impl"] in impls]
        return min(rs, key=lambda r: float(r["ms"])) if rs else None

    print("== K: kernels, Qwen3.5-27B heads (24/4, D 256)")
    r0 = 0
    f8_gate = None
    for b, s in DECISION_SHAPES:
        f8 = best(b, s, ("xqa_fp8", "fa2_fp8"))
        n4 = best(b, s, ("fa2_nvfp4",))
        t_ours = nvfp4_bytes(b, s) / (0.65 * PEAK) * 1e3
        if f8 is None:
            print(f"{b}x{s}: no FP8 path ran")
            continue
        frac = float(f8["peak_frac"])
        if (b, s) == GATE:
            f8_gate = (float(f8["ms"]), frac)
        ratio = float(n4["ms"]) / t_ours if n4 else float("inf")
        r0 += ratio >= 1.25
        print(f"{b}x{s}: best FP8 {f8['impl']}/{f8['config']} {float(f8['ms']):.4f} ms ({frac:.1%} of peak); "
              f"fa2 NVFP4 {n4['ms'] if n4 else 'did not run'} ms; predicted ours {t_ours:.4f} ms; "
              f"fa2 NVFP4 / ours {ratio:.2f}; FP8 / ours {float(f8['ms']) / t_ours:.2f}")
    R0 = r0 >= 2
    print(f"R0 (fa2 NVFP4 >= 1.25x predicted ours at >= 2 of 3 shapes): {'holds' if R0 else 'fails'} ({r0} of 3)")

    print("== V: vLLM, Qwen3.5-27B-FP8, dummy weights")
    g = [r for r in vll if r["shape"] == f"{GATE[0]}x{GATE[1]}"]
    for r in vll:
        print(f"{r['config']:12s} {r['shape']:9s} step {r['step_ms_median']} ms span {r['gpu_span_ms']} ms "
              f"full attn {r['full_attn_ms']} ms ({float(r['full_attn_share']):.1%}), linear {r['linear_attn_share']}, "
              f"gemm {r['gemm_share']}")
    if not g:
        print("no vLLM run at the gate shape: no decision")
        return
    v = min(g, key=lambda r: float(r["step_ms_median"]))  # the faster FP8 baseline decides
    span, attn = float(v["gpu_span_ms"]), float(v["full_attn_ms"])
    A = attn / span
    print(f"gate config (faster step): {v['config']}; A = {A:.1%}")
    E = {}
    for eff in EFF:
        ours = LAYERS * nvfp4_bytes(*GATE) / (eff * PEAK) * 1e3
        E[eff] = (attn - ours) / span
        print(f"  efficiency {eff:.2f}: predicted ours {ours:.2f} ms over {LAYERS} layers, E = {E[eff]:.1%} of the span")
    go = R0 and E[0.65] >= 0.10
    flips = len({(R0 and E[e] >= 0.10) for e in EFF}) > 1
    print(f"DECISION: {'GO' if go else 'NO-GO'}{' (marginal: flips within 0.55-0.75, author decides)' if flips else ''}")
    if f8_gate:
        print(f"note's original gate (descriptive): best FP8 {f8_gate[1]:.1%} < 60%: {f8_gate[1] < 0.60}; "
              f"A {A:.1%} >= 25%: {A >= 0.25}")


if __name__ == "__main__":
    main(sys.argv[1:])

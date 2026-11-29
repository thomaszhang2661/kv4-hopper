"""11-23: steady-state analysis of the serving reruns (docs/steady_state_rerun_plan.md).
For each `vllm bench serve --save-detailed` JSON (same file naming as bench/analyze_serve.py):
- only requests that ARRIVE in the measured window [W, W + M) after the first arrival count (W = --warmup, M =
  --measure seconds); the warm-up requests are served but excluded. `vllm bench serve` waits for every request to
  finish, so no request of the window is cut off; a failed request misses the SLO;
- SLO per request as in analyze_serve.py (TTFT <= 2 s and TPOT <= 100 ms);
- per run and pooled over seeds (same model / workload / config / rate, tags differing only in the seed): measured
  requests, SLO share, request-bootstrap 95% interval.

Plateau tests on the per-second /metrics csv over the measured window. The metrics are aligned with the FIRST ARRIVAL
(epoch = result "date", saved at the end in local time with 1-s resolution, minus "duration"), as the request window
is; the t0 file is written before `vllm bench serve` starts and its warm-up requests delay the first arrival by minutes
with 8K outputs (261 s in job 12098049); the offset is reported.
- v1 (written 11-23 before any run): KV-cache use (percentage points) and running requests must have |slope x M| < 5
  points (running: < 5% of the mean) and |mean(second half) - mean(first half)| < 5 points (running: 5%).
- v2 (11-24, after the first run showed v1's 5% to be below the noise of a stationary system at ~70 concurrent
  requests; docs/plan_EN.md 11-24). The noise is NOT estimated from the window itself (a drifting run would widen its
  own band). It is computed from the measured requests: with Poisson arrivals at rate lambda (measured requests / M),
  the running count and the resident KV tokens are shot-noise processes (each request contributes a profile over its
  lifetime: 1 while it is in the system; input tokens plus output tokens generated linearly between first token and
  completion), so their stationary autocovariance is C(h) = lambda * E[integral f(u) f(u + h) du] over the measured
  requests' profiles (M/G/infinity approximation; with a finite cache and load-dependent step time the real noise is
  larger, so the test errs towards "not steady"). From C: the standard deviations of the half-mean difference and of
  the least-squares drift over M; KV tokens are scaled to percentage points by observed mean KV % / model mean tokens
  (scale only), and the model mean running count is reported next to the observed one as a check (Little's law).
  steady: |z| < 2 for the drift and the half difference of both series, and the headroom rule holds;
  headroom rule (independent of any run): the fitted KV line, continued one more window M past the window's end, stays
  below 100% (a drift that fills the cache within one more window is not a held rate whatever its z).
  saturated: cache >= 99% over the second half with growing waiting requests (a steady failure).
- C (11-24): SLO share of the requests arriving in the second half of M, with n and a one-sided 95% Clopper-Pearson
  lower bound. Used with v2, never alone (it cannot see a slow drift that has not yet caused misses).
Pure Python; run on a CPU node (`short`), not on the login node.
    python bench/analyze_steady.py results/vllm_serve_ss --warmup 600 --measure 1800 --boot 2000 > results/serve_steady.csv
"""
import argparse
import csv
import glob
import json
import math
import os
import random
import re
import sys
import time
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import serve_stats  # noqa: E402  (11-24: block bootstrap + Clopper-Pearson with effective n; columns after the old ones)

ap = argparse.ArgumentParser()
ap.add_argument("dir")
ap.add_argument("--warmup", type=float, required=True, help="seconds of arrivals not counted (W)")
ap.add_argument("--measure", type=float, required=True, help="measured arrival window (M)")
ap.add_argument("--ttft", type=float, default=2.0)
ap.add_argument("--tpot", type=float, default=0.100)
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--dt", type=float, default=10.0, help="grid step of the noise model (s)")
ap.add_argument("--model", default="", help="only files whose model part contains this string")
ap.add_argument("--validate", default="", help="11-28: also write the noise-model validation of rule 3 (plan 11-23) to this CSV: "
                "observed SD of 300-s window means of the detrended series vs the model SD, per run and series")
ap.add_argument("--vblock", type=float, default=300.0, help="window length of the validation means (s)")
a = ap.parse_args()

pat = re.compile(r"(?P<model>.+?)_(?P<cfg>recipe_k8|recipe|fp8_fi|fp8_xqa|fp8_fa4)_(?P<w>[a-z]+)_(?:prefix\d+_)?"
                 r"i\d+_o\d+(?:_x[\d.]+)?_r(?P<r>[\d.]+)(?P<tag>(?:_[a-z0-9]+)?)\.json$")


def boot(ok, draws, seed=1):
    if not ok or draws <= 0:
        return "", ""
    rng, n = random.Random(seed), len(ok)
    xs = sorted(sum(ok[rng.randrange(n)] for _ in range(n)) / n for _ in range(draws))
    return round(xs[int(0.025 * draws)], 4), round(xs[int(0.975 * draws) - 1], 4)


def cp_lower(x, n, alpha=0.05):
    """One-sided Clopper-Pearson lower bound for a success probability (x successes of n)."""
    if n == 0:
        return ""
    if x == 0:
        return 0.0

    def tail(p):  # P(X >= x | n, p)
        return sum(math.exp(math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
                            + k * math.log(p) + (n - k) * math.log1p(-p)) for k in range(x, n + 1))
    lo, hi = 0.0, x / n
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if tail(mid) < alpha else (lo, mid)
    return round(lo, 4)


def slope(ts, ys):
    n = len(ts)
    mt, my = sum(ts) / n, sum(ys) / n
    den = sum((t - mt) ** 2 for t in ts)
    return sum((t - mt) * (y - my) for t, y in zip(ts, ys)) / den if den > 0 else 0.0


def noise_model(reqs, lam):
    """reqs: (latency, ttft, input_len, output_len) of the measured requests. Returns, for the running count and the
    resident KV tokens: model mean and the standard deviations of (second-half mean - first-half mean) and of the
    least-squares drift over M, on a grid of step dt (M/G/infinity shot noise)."""
    dt, n = a.dt, len(reqs)
    N = int(a.measure // dt)
    out = {}
    for name in ("run", "kv"):
        maxk = max(int(math.ceil(L / dt)) for L, _, _, _ in reqs)
        acc = [0.0] * (maxk + 1)
        mean = 0.0
        for L, T, i, o in reqs:
            K = max(1, int(math.ceil(L / dt)))
            if name == "run":
                p = [1.0] * K
            else:
                p = [i + o * min(1.0, max(0.0, (k * dt - T) / max(L - T, 1e-9))) for k in range(K)]
            mean += sum(p) * dt
            for j in range(K):
                acc[j] += sum(p[k] * p[k + j] for k in range(K - j)) * dt
        C = [lam / n * x for x in acc] + [0.0] * max(0, N - len(acc))
        mean *= lam / n
        h = N // 2
        cAA = sum((h - abs(j)) * C[abs(j)] for j in range(-(h - 1), h))            # sum over pairs inside a half
        cAB = sum(C[abs(b - a_)] for a_ in range(h) for b in range(h, N))        # pairs across halves
        var_diff = 2 * cAA / h ** 2 - 2 * cAB / (h * (N - h))
        tm = (N - 1) / 2
        den = sum((m - tm) ** 2 for m in range(N))
        wv = [(m - tm) / den for m in range(N)]
        var_slope = sum(wv[m] * wv[q] * C[abs(m - q)] for m in range(N) for q in range(N))   # per grid step
        B = max(1, int(a.vblock // dt))  # 11-28 validation: variance of a mean over B grid steps
        var_block = sum((B - abs(j)) * C[abs(j)] for j in range(-(B - 1), B)) / B ** 2
        out[name] = (mean, math.sqrt(max(var_diff, 0.0)), math.sqrt(max(var_slope, 0.0)) * N, math.sqrt(max(var_block, 0.0)))  # drift = slope*N steps
    return out


VAL = []  # 11-28: validation rows (--validate)


def plateau(model, cfg, w, r, tag, s0e, reqs, lam):
    mf = os.path.join(a.dir, f"metrics_{model}_{cfg}_{w}_r{r}{tag}.csv")
    tf = os.path.join(a.dir, "t0", f"{model}_{cfg}_{w}_r{r}{tag}.txt")
    blank = {}
    if s0e is None or not (os.path.exists(mf) and os.path.exists(tf)):
        return dict(blank, plateau_v1="no-metrics", plateau_v2="no-metrics")
    t0 = float(open(tf).read().split()[0])
    off = round(s0e - t0, 1)
    rows = [x for x in csv.DictReader(open(mf)) if x.get("t")]
    win = [x for x in rows if a.warmup <= float(x["t"]) - s0e < a.warmup + a.measure]
    if len(win) < 20 or not reqs:
        return dict(blank, plateau_v1="too-few-samples", plateau_v2="too-few-samples", first_arrival_after_t0_s=off)
    ts = [float(x["t"]) - s0e for x in win]
    kv = [100 * float(x["kv_cache_usage_perc"]) for x in win]
    run = [float(x["num_requests_running"]) for x in win]
    wait = [float(x["num_requests_waiting"]) for x in win]
    h = len(win) // 2
    mkv, mrun = sum(kv) / len(kv), (sum(run) / len(run) or 1.0)
    kv_slope = slope(ts, kv)
    kv_drift = kv_slope * a.measure
    kv_half = sum(kv[h:]) / (len(kv) - h) - sum(kv[:h]) / h
    run_drift = slope(ts, run) * a.measure
    run_half = sum(run[h:]) / (len(run) - h) - sum(run[:h]) / h
    saturated = min(kv[h:]) >= 99 and slope(ts, wait) > 0
    # v1
    if saturated:
        v1 = "saturated"
    elif abs(kv_drift) < 5 and abs(kv_half) < 5 and abs(100 * run_drift / mrun) < 5 and abs(100 * run_half / mrun) < 5:
        v1 = "steady"
    else:
        v1 = "not-steady"
    # v2
    nm = noise_model(reqs, lam)
    scale = mkv / nm["kv"][0] if nm["kv"][0] > 0 else float("nan")
    sd_kv_half, sd_kv_drift = scale * nm["kv"][1], scale * nm["kv"][2]
    sd_run_half, sd_run_drift = nm["run"][1], nm["run"][2]
    z = dict(z_kv_drift=kv_drift / sd_kv_drift, z_kv_half=kv_half / sd_kv_half,
             z_run_drift=run_drift / sd_run_drift, z_run_half=run_half / sd_run_half)
    tbar = sum(ts) / len(ts)
    kv_proj = mkv + kv_slope * (a.warmup + a.measure - tbar) + kv_slope * a.measure
    headroom = kv_proj < 100 or kv_slope <= 0
    if saturated:
        v2 = "saturated"
    elif not headroom:
        v2 = "headroom-fail"
    elif all(abs(v) < 2 for v in z.values()):
        v2 = "steady"
    else:
        v2 = "not-steady"
    res = dict(plateau_v1=v1, plateau_v2=v2, kv_drift_pts=round(kv_drift, 2), kv_half_diff_pts=round(kv_half, 2),
               running_drift_pct=round(100 * run_drift / mrun, 2), running_half_diff_pct=round(100 * run_half / mrun, 2),
               sd_kv_drift_pts=round(sd_kv_drift, 2), sd_kv_half_pts=round(sd_kv_half, 2),
               sd_running_drift_pct=round(100 * sd_run_drift / mrun, 2), sd_running_half_pct=round(100 * sd_run_half / mrun, 2),
               kv_projected_pct=round(kv_proj, 1), mean_kv_pct=round(mkv, 1), mean_running=round(mrun, 1),
               model_mean_running=round(nm["run"][0], 1), max_kv_pct=round(max(kv), 1), first_arrival_after_t0_s=off)
    res.update({k: round(v, 2) for k, v in z.items()})
    if a.validate:  # 11-28: rule 3 (plan 11-23): runs far from the limit only (peak KV < 85%, no waiting) qualify
        nb = int(a.measure // a.vblock)
        vrow = dict(model=model, config=cfg, rate=float(r), tag=tag.lstrip("_"), max_kv_pct=round(max(kv), 1),
                    max_waiting=max(wait), qualifies=int(max(kv) < 85 and max(wait) == 0), blocks=nb)
        for name, ys, sdm in (("run", run, nm["run"][3]), ("kv", kv, scale * nm["kv"][3])):
            b = slope(ts, ys)
            my = sum(ys) / len(ys)
            res_ = [y - my - b * (t - tbar) for t, y in zip(ts, ys)]
            means = []
            for k in range(nb):
                seg = [e for t, e in zip(ts, res_) if a.warmup + k * a.vblock <= t < a.warmup + (k + 1) * a.vblock]
                if seg:
                    means.append(sum(seg) / len(seg))
            mm = sum(means) / len(means)
            sdo = math.sqrt(sum((x - mm) ** 2 for x in means) / (len(means) - 1)) if len(means) > 1 else float("nan")
            vrow.update({f"sd_obs_{name}": round(sdo, 3), f"sd_model_{name}": round(sdm, 3),
                         f"ratio_{name}": round(sdo / sdm, 3) if sdm > 0 else ""})
        VAL.append(vrow)
    return res


COLS = ["model", "workload", "config", "rate", "tag", "measured", "met", "slo_share", "slo_lo", "slo_hi",
        "half2_n", "half2_met", "half2_share", "half2_cp_lower95",
        "plateau_v1", "plateau_v2", "kv_drift_pts", "sd_kv_drift_pts", "z_kv_drift", "kv_half_diff_pts", "sd_kv_half_pts",
        "z_kv_half", "running_drift_pct", "sd_running_drift_pct", "z_run_drift", "running_half_diff_pct",
        "sd_running_half_pct", "z_run_half", "kv_projected_pct", "mean_kv_pct", "max_kv_pct", "mean_running",
        "model_mean_running", "first_arrival_after_t0_s", "warmup_excluded", "after_window_excluded"]
# 11-24: block-bootstrap intervals over the measured requests in arrival order (blocks of 1 / 2 / 4 x their p99
# latency) and Clopper-Pearson lower bounds with nominal and effective n (window for the n_eff rule = M);
# per run only, blank on the pooled rows (there the run is the unit). docs/serving_stats_11-24.md.
COLS += list(serve_stats.BLOCK_COLS)
out = csv.DictWriter(sys.stdout, fieldnames=COLS, extrasaction="ignore")
out.writeheader()
pooled = defaultdict(list)
for f in sorted(glob.glob(os.path.join(a.dir, "*.json"))):
    m = pat.match(os.path.basename(f))
    if not m or a.model not in m["model"]:
        continue
    d = json.load(open(f))
    st = d.get("start_times")
    if not st:
        print(f"# {os.path.basename(f)}: no start_times, skipped", file=sys.stderr)
        continue
    s0 = min(st)
    ok, ok2, reqs, nw, na = [], [], [], 0, 0
    ilens = d.get("input_lens") or [0] * len(st)
    for s, t, l, o, e, il in zip(st, d["ttfts"], d["latencies"], d["output_lens"], d["errors"], ilens):
        rel = s - s0
        if rel < a.warmup:
            nw += 1
            continue
        if rel >= a.warmup + a.measure:
            na += 1
            continue
        if e:
            hit = 0
        else:
            tp = (l - t) / (o - 1) if o > 1 else 0.0
            hit = int(t <= a.ttft and tp <= a.tpot)
            reqs.append((l, t, il, o))
        ok.append(hit)
        if rel >= a.warmup + a.measure / 2:
            ok2.append(hit)
    lo, hi = boot(ok, a.boot)
    s0e = (time.mktime(time.strptime(d["date"], "%Y%m%d-%H%M%S")) - d["duration"]) if "date" in d else None
    lam = len(ok) / a.measure
    row = dict(model=m["model"], workload=m["w"], config=m["cfg"], rate=float(m["r"]), tag=m["tag"].lstrip("_"),
               measured=len(ok), met=sum(ok), slo_share=round(sum(ok) / len(ok), 4) if ok else "", slo_lo=lo, slo_hi=hi,
               half2_n=len(ok2), half2_met=sum(ok2), half2_share=round(sum(ok2) / len(ok2), 4) if ok2 else "",
               half2_cp_lower95=cp_lower(sum(ok2), len(ok2)), warmup_excluded=nw, after_window_excluded=na)
    row.update(plateau(m["model"], m["cfg"], m["w"], m["r"], m["tag"], s0e, reqs, lam))
    bh, bs, bl = serve_stats.hits_in_arrival_order(d, a.ttft, a.tpot, keep=lambda rel: a.warmup <= rel < a.warmup + a.measure)
    row.update(serve_stats.block_columns(bh, bs, bl, a.measure, draws=a.boot))
    out.writerow(row)
    pooled[(m["model"], m["w"], m["cfg"], float(m["r"]), re.sub(r"s\d+", "", m["tag"].lstrip("_")))].extend(ok)
for (model, w, cfg, r, base), ok in sorted(pooled.items()):
    lo, hi = boot(ok, a.boot)
    out.writerow(dict(model=model, workload=w, config=cfg, rate=r, tag=f"pooled({base or 'none'})", measured=len(ok),
                      met=sum(ok), slo_share=round(sum(ok) / len(ok), 4) if ok else "", slo_lo=lo, slo_hi=hi))
if a.validate and VAL:  # 11-28: noise-model validation rows (rule 3); per-model medians are taken over qualifying runs
    with open(a.validate, "w", newline="") as fv:
        wv = csv.DictWriter(fv, fieldnames=list(VAL[0]))
        wv.writeheader()
        wv.writerows(VAL)

"""Why the steady-state capacity gain is small: split each serving run's throughput into batch size and step time.

11-25. For every run in DIR (the steady-state serving layout of analyze_steady.py: <model>_<cfg>_<w>_..._r<rate><tag>.json,
metrics_<...>.csv every 2 s, t0/<...>.txt), over the same measured window [W, W + M) as analyze_steady.py:
  - server side (metrics csv): mean KV-cache use, share of samples with KV >= 99%, mean running requests (the decode
    batch B), mean waiting, preemptions inside the window;
  - token side (benchmark json): every output token is placed at arrival + TTFT + cumulative ITL; tokens that fall in
    the window give the output token rate (tok/s) and the mean / median inter-token latency there (the decode step as
    seen by a request, i.e. one engine step at the running batch, prefill chunks included).
Throughput = B / step: tok_s should be close to mean_running / mean_itl (check column).
11-26: that holds only without preemption. A preempted request leaves the running batch, but its next client gap
includes the wait (and the recompute), so mean_itl overstates the step by the stall share. Added: itl_excl_ms = mean
of the in-window gaps <= --stall-s (default 1.0 s, about 20 steps; fixed before the rerun), stall_share = share of the
in-window gap time in gaps > --stall-s, check_running_over_itl_excl_tok_s; the summary adds ratio_itl_excl and
ratio_running_over_ratio_itl_excl.
The per-model summary compares, for each configuration, the run with the highest token rate (its throughput ceiling
under this workload) and reports recipe / FP8 ratios of tok/s, B and step time. Only reads results; no GPU.
11-27: the highest-tok/s pick moved to a held post-hoc run once those existed (32B recipe 0.33), so the paper's pairs
are now given explicitly with --pair (column pair_source = explicit / auto). Pairs used for the paper (plan 11-26):
  Qwen3-32B=0.275_ss1a4,0.4_ss0a4   (FP8 seed 1 vs ours seed 0, both overloaded)
  Llama-3.1-8B=1.3_ss0a4,1.65_ss0a4 (both overloaded)
  Qwen2.5-72B=0.15_ss1a4,0.275_ss0a4 (FP8 held vs ours overloaded; the equal-overload pair is 0.275_ph0a4,0.275_ss0a4
                                      once kv4phF275 has run)

usage: python bench/bottleneck_steady.py results/vllm_serve_ss --warmup 600 --measure 1800 --model Qwen3 > out.csv
"""
import argparse
import csv
import glob
import json
import os
import re
import statistics
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("dir")
ap.add_argument("--warmup", type=float, required=True)
ap.add_argument("--measure", type=float, required=True)
ap.add_argument("--model", default="")
ap.add_argument("--summary", default="", help="also write the per-model summary csv here")
ap.add_argument("--stall-s", type=float, default=1.0, help="gaps above this count as preemption stalls (11-26)")
ap.add_argument("--pair", action="append", default=[], metavar="MODEL=FP8RUN,RECIPERUN",
                help="11-27: compare these two runs for every model whose name contains MODEL; a run is "
                     "<rate>_<tag> as in the run label, e.g. Qwen3-32B=0.275_ss1a4,0.4_ss0a4 (repeatable). "
                     "Models without --pair fall back to each configuration's highest-tok/s run (pair_source=auto).")
a = ap.parse_args()
PAIRS = {}
for p in a.pair:
    mname, _, runs = p.partition("=")
    f8run, _, rcrun = runs.partition(",")
    if not (mname and f8run and rcrun):
        sys.exit(f"bad --pair {p!r}: expected MODEL=FP8RUN,RECIPERUN")
    PAIRS[mname] = (f8run, rcrun)

pat = re.compile(r"(?P<model>.+?)_(?P<cfg>recipe_k8|recipe|fp8_fi|fp8_xqa|fp8_fa4)_(?P<w>[a-z]+)_(?:prefix\d+_)?"
                 r"i\d+_o\d+(?:_x[\d.]+)?_r(?P<r>[\d.]+)(?P<tag>(?:_[a-z0-9]+)?)\.json$")
W0, W1 = a.warmup, a.warmup + a.measure
COLS = ["model", "config", "rate", "tag", "n_req_window", "mean_kv_pct", "share_kv_ge99", "mean_running", "mean_waiting",
        "preemptions_window", "tok_s", "mean_itl_ms", "median_itl_ms", "check_running_over_itl_tok_s", "tok_s_per_req", "itl_excl_ms", "stall_share",
        "check_running_over_itl_excl_tok_s"]
rows = []
for f in sorted(glob.glob(os.path.join(a.dir, "*.json"))):
    m = pat.match(os.path.basename(f))
    if not m or a.model not in m["model"]:
        continue
    d = json.load(open(f))
    st = d.get("start_times")
    if not st or "itls" not in d:
        print(f"# {os.path.basename(f)}: no start_times / itls, skipped", file=sys.stderr)
        continue
    s0 = min(st)
    ntok, itl_win, nreq = 0, [], 0
    for s, ttft, itls, e in zip(st, d["ttfts"], d["itls"], d["errors"]):
        if e or ttft is None:
            continue
        t = s - s0 + ttft
        if W0 <= s - s0 < W1:
            nreq += 1
        if W0 <= t < W1:
            ntok += 1  # first token
        for x in itls or []:
            t += x
            if t >= W1:
                break
            if t >= W0:
                ntok += 1
                itl_win.append(x)
    row = dict(model=m["model"], config=m["cfg"], rate=float(m["r"]), tag=m["tag"].lstrip("_"), n_req_window=nreq,
               tok_s=round(ntok / a.measure, 1),
               mean_itl_ms=round(1000 * statistics.fmean(itl_win), 2) if itl_win else "",
               median_itl_ms=round(1000 * statistics.median(itl_win), 2) if itl_win else "")
    short = [x for x in itl_win if x <= a.stall_s]
    if short:
        row.update(itl_excl_ms=round(1000 * statistics.fmean(short), 2),
                   stall_share=round(1 - sum(short) / sum(itl_win), 4))
    mf = os.path.join(a.dir, f"metrics_{m['model']}_{m['cfg']}_{m['w']}_r{m['r']}{m['tag']}.csv")
    s0e = (time.mktime(time.strptime(d["date"], "%Y%m%d-%H%M%S")) - d["duration"]) if "date" in d else None
    if s0e is not None and os.path.exists(mf):
        mr = [x for x in csv.DictReader(open(mf)) if x.get("t")]
        win = [x for x in mr if W0 <= float(x["t"]) - s0e < W1]
        if len(win) >= 20:
            kv = [100 * float(x["kv_cache_usage_perc"]) for x in win]
            run = [float(x["num_requests_running"]) for x in win]
            wait = [float(x["num_requests_waiting"]) for x in win]
            pre = [float(x["num_preemptions_total"]) for x in win]
            row.update(mean_kv_pct=round(statistics.fmean(kv), 1),
                       share_kv_ge99=round(sum(k >= 99 for k in kv) / len(kv), 3),
                       mean_running=round(statistics.fmean(run), 1), mean_waiting=round(statistics.fmean(wait), 1),
                       preemptions_window=int(pre[-1] - pre[0]))
            if itl_win:
                row["check_running_over_itl_tok_s"] = round(row["mean_running"] / statistics.fmean(itl_win), 1)
                row["tok_s_per_req"] = round(row["tok_s"] / row["mean_running"], 2) if row["mean_running"] else ""
                if short:
                    row["check_running_over_itl_excl_tok_s"] = round(row["mean_running"] / statistics.fmean(short), 1)
    rows.append(row)

out = csv.DictWriter(sys.stdout, fieldnames=COLS, extrasaction="ignore")
out.writeheader()
for r in sorted(rows, key=lambda r: (r["model"], r["config"], r["rate"], r["tag"])):
    out.writerow(r)

# per model: each config's run with the highest token rate (its throughput ceiling here), recipe / FP8 ratios
best = {}
for r in rows:
    k = (r["model"], "recipe" if r["config"].startswith("recipe") else "fp8")
    if r["config"] in ("recipe", "fp8_xqa") and (k not in best or r["tok_s"] > best[k]["tok_s"]):
        best[k] = r
def run_label(r):
    return f"{r['rate']}{'_' + r['tag'] if r['tag'] else ''}"


# explicit pairs (11-27) replace the highest-tok/s pick for the models they name
src = {}
for mname, (f8run, rcrun) in PAIRS.items():
    models = sorted({r["model"] for r in rows if mname in r["model"]})
    if not models:
        sys.exit(f"--pair {mname}: no run of a matching model in {a.dir}")
    for model in models:
        for cls, cfg, want in (("fp8", "fp8_xqa", f8run), ("recipe", "recipe", rcrun)):
            hit = [r for r in rows if r["model"] == model and r["config"] == cfg and run_label(r) == want]
            if len(hit) != 1:
                have = sorted(run_label(r) for r in rows if r["model"] == model and r["config"] == cfg)
                sys.exit(f"--pair {mname}: {cfg} run {want!r} matched {len(hit)} runs of {model}; runs: {have}")
            best[(model, cls)] = hit[0]
        src[model] = "explicit"
SC = ["model", "pair_source", "fp8_run", "recipe_run", "fp8_tok_s", "recipe_tok_s", "ratio_tok_s", "fp8_running", "recipe_running",
      "ratio_running", "fp8_itl_ms", "recipe_itl_ms", "ratio_itl", "ratio_running_over_ratio_itl", "fp8_kv_pct",
      "recipe_kv_pct", "fp8_itl_excl_ms", "recipe_itl_excl_ms", "ratio_itl_excl", "ratio_running_over_ratio_itl_excl"]
summ = []
for model in sorted({k[0] for k in best}):
    f8, rc = best.get((model, "fp8")), best.get((model, "recipe"))
    if not (f8 and rc):
        continue

    def q(x, y):
        try:
            return round(float(x) / float(y), 3)
        except (TypeError, ValueError, ZeroDivisionError):
            return ""
    s = dict(model=model, pair_source=src.get(model, "auto"), fp8_run=run_label(f8),
             recipe_run=run_label(rc), fp8_tok_s=f8["tok_s"],
             recipe_tok_s=rc["tok_s"], ratio_tok_s=q(rc["tok_s"], f8["tok_s"]), fp8_running=f8.get("mean_running", ""),
             recipe_running=rc.get("mean_running", ""), ratio_running=q(rc.get("mean_running"), f8.get("mean_running")),
             fp8_itl_ms=f8["mean_itl_ms"], recipe_itl_ms=rc["mean_itl_ms"], ratio_itl=q(rc["mean_itl_ms"], f8["mean_itl_ms"]),
             fp8_kv_pct=f8.get("mean_kv_pct", ""), recipe_kv_pct=rc.get("mean_kv_pct", ""))
    s["ratio_running_over_ratio_itl"] = q(s["ratio_running"], s["ratio_itl"]) if s["ratio_running"] and s["ratio_itl"] else ""
    s.update(fp8_itl_excl_ms=f8.get("itl_excl_ms", ""), recipe_itl_excl_ms=rc.get("itl_excl_ms", ""),
             ratio_itl_excl=q(rc.get("itl_excl_ms"), f8.get("itl_excl_ms")))
    s["ratio_running_over_ratio_itl_excl"] = (q(s["ratio_running"], s["ratio_itl_excl"])
                                              if s["ratio_running"] and s["ratio_itl_excl"] else "")
    summ.append(s)
dst = open(a.summary, "w") if a.summary else sys.stderr
sw = csv.DictWriter(dst, fieldnames=SC)
sw.writeheader()
sw.writerows(summ)

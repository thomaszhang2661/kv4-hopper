"""11-24: post-hoc exclusion-rule analysis of the old serving runs (results/vllm_serve_x; docs/plan_EN.md 11-24
"User review of the interval / exclusion plan"; docs/serving_stats_11-24.md). Written AFTER the two non-reproducing
runs were seen, so any rule derived from it is post hoc and is reported as such.

Statistic, measured separately from the outcome (SLO share): low-load time per output token = median TPOT of the
first 20 completed requests in arrival order. Reference: median of that statistic over all runs of the same model,
workload and configuration in the directory. A run is flagged at threshold T if statistic > T x reference, T = 2, 3, 5.
Secondary (not the rule): median inter-token gap of all tokens emitted in the first 30 s after the first arrival.

Host evidence (independent of the request outcomes): job, node, start / end of the job that wrote the file (sacct dump
results/serve_jobs_sacct_11-24.txt; the job whose run interval contains the file's mtime), our other serving jobs on
the same node at overlapping times, and from the server log (one API-server process only; with several, vLLM prints no
engine stats) the decode time per step with exactly 5 requests running and no prefill (warm-up and drain lines,
5000 / generation tokens/s). A second CSV lists that log statistic for every server log of the mapped jobs, including
servers that wrote no result (e.g. the FP8 server of 12009230, cut by the time limit).
    python bench/serve_exclusion.py results/vllm_serve_x --sacct results/serve_jobs_sacct_11-24.txt --logs logs \
        --out results/serve_exclusion_11-24.csv --hostlog results/serve_exclusion_hostlog_11-24.csv
Pure Python; run on a CPU node.
"""
import argparse
import csv
import glob
import json
import os
import re
import sys
import time
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import serve_stats  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("dir")
ap.add_argument("--sacct", required=True)
ap.add_argument("--logs", default="logs")
ap.add_argument("--out", required=True)
ap.add_argument("--hostlog", required=True)
ap.add_argument("--ttft", type=float, default=2.0)
ap.add_argument("--tpot", type=float, default=0.100)
ap.add_argument("--first", type=int, default=20)
a = ap.parse_args()

pat = re.compile(r"(?P<model>.+?)_(?P<cfg>recipe_k8|recipe|fp8_fi|fp8_xqa|fp8_fa4)_(?P<w>[a-z]+)_(?:prefix\d+_)?"
                 r"i\d+_o\d+(?:_x[\d.]+)?_r(?P<r>[\d.]+)(?P<tag>(?:_[a-z0-9]+)?)\.json$")


def ts(s):
    return time.mktime(time.strptime(s, "%Y-%m-%dT%H:%M:%S")) if s and s[0].isdigit() else None


# --- jobs from sacct: JobID|JobName|Account|NodeList|Start|End|State|SubmitLine
jobs = []
for line in open(a.sacct):
    f = line.rstrip("\n").split("|")
    if len(f) < 8:
        continue
    jid, name, acct, node, st, en, state, sub = f[:8]
    m = re.search(r"--export=ALL,(.*?) slurm/vllm_serve\.sbatch", sub)
    env = {}
    if m:
        for k, v in re.findall(r"(?:^|,)([A-Za-z_][A-Za-z0-9_]*)=([^,]*)", m.group(1)):
            env[k] = v
    model = os.path.basename(env.get("MODEL", "meta-llama/Llama-3.1-8B"))
    cfgs = env.get("CONFIGS", "recipe fp8_xqa").split()
    keys = set()
    for c in cfgs:
        for r in env.get(f"RATES_{c}", env.get("RATES", "")).split():
            keys.add((model, c, env.get("W", "").lstrip("_"), r, env.get("RTAG", "")))
    jobs.append(dict(job=jid, name=name, account=acct, node=node, start=ts(st), end=ts(en), start_s=st, end_s=en,
                     state=state, apisrv=int(env.get("APISRV", "1") or 1), seed=env.get("SEED", "0"), cfgs=cfgs,
                     keys=keys))


def find_job(key, mtime):
    cands = [j for j in jobs if key in j["keys"] and j["start"]]
    inside = [j for j in cands if j["start"] - 60 <= mtime <= (j["end"] or 0) + 300]
    if inside:
        return inside[-1], len(cands)
    if cands:  # nearest end before the file time
        return min(cands, key=lambda j: abs((j["end"] or j["start"]) - mtime)), len(cands)
    return None, 0


def overlap(j):
    out = []
    for o in jobs:
        if o is j or o["node"] != j["node"] or not o["start"] or not j["start"]:
            continue
        if o["start"] < (j["end"] or 9e18) and (o["end"] or 9e18) > j["start"]:
            out.append(o)
    return out


ENG = re.compile(r"Avg prompt throughput: ([\d.]+) tokens/s, Avg generation throughput: ([\d.]+) tokens/s, "
                 r"Running: (\d+) reqs, Waiting: (\d+) reqs")
_logcache = {}


def server_log_stat(job, cfg):
    """ms per decode step with exactly 5 requests running, none waiting, no prefill in the 10-s window."""
    k = (job, cfg)
    if k in _logcache:
        return _logcache[k]
    f = os.path.join(a.logs, f"serve-{job}-{cfg}.log")
    res = dict(log_exists=os.path.exists(f), b5_lines=0, b5_ms_median="", b5_ms_first="", b5_ms_max="")
    if res["log_exists"]:
        xs = []
        for line in open(f, errors="replace"):
            m = ENG.search(line)
            if m and float(m[1]) == 0.0 and int(m[3]) == 5 and int(m[4]) == 0 and float(m[2]) > 0:
                xs.append(5000.0 / float(m[2]))
        if xs:
            s = sorted(xs)
            res.update(b5_lines=len(xs), b5_ms_median=round(s[len(s) // 2], 2), b5_ms_first=round(xs[0], 2),
                       b5_ms_max=round(s[-1], 2))
    _logcache[k] = res
    return res


def group(model, w, r, tag):
    r = float(r)
    if model != "Llama-3.1-8B":
        return "capacity"
    if w == "reason":
        if r in (0.75, 1.0, 1.25) and tag in ("", "s1"):
            return "table9"
        if r in (1.35, 1.5) and tag in ("", "s1", "diag", "a4", "s1a4"):
            return "table9"
        if r == 1.4 and tag == "":
            return "table9"
        if (r in (0.25, 0.5) and tag == "") or (r in (1.25, 1.5) and tag == "s2"):
            return "appC_nonreproducing"
        if (r in (0.25, 0.5) and tag in ("a4", "rep")) or (r == 1.25 and tag == "s2a4"):
            return "appC_rerun"
        return "capacity"
    if w == "longctx" and r in (0.5, 1.0, 1.5) and tag == "":
        return "table9"
    if w == "prefill" and r in (0.75, 1.25) and tag == "":
        return "table9"
    return "other"


rows = []
for f in sorted(glob.glob(os.path.join(a.dir, "*.json"))):
    m = pat.match(os.path.basename(f))
    if not m:
        continue
    d = json.load(open(f))
    hits, _, _ = serve_stats.hits_in_arrival_order(d, a.ttft, a.tpot)
    tag = m["tag"].lstrip("_")
    key = (m["model"], m["cfg"], m["w"], m["r"], m["tag"])
    j, ncand = find_job(key, os.path.getmtime(f))
    row = dict(model=m["model"], workload=m["w"], config=m["cfg"], rate=float(m["r"]), tag=tag,
               group=group(m["model"], m["w"], m["r"], tag), n=len(hits), slo_share=round(sum(hits) / len(hits), 4),
               low_load_tpot_ms=round(serve_stats.low_load_tpot(d, a.first), 2),
               itl_first30s_ms=round(serve_stats.early_itl(d, 30.0), 2),
               file_mtime=time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(os.path.getmtime(f))))
    if j:
        row.update(job=j["job"], job_candidates=ncand, node=j["node"], job_start=j["start_s"], job_end=j["end_s"],
                   job_state=j["state"], api_servers=j["apisrv"], account=j["account"],
                   same_node_overlap=";".join(f"{o['job']}({'+'.join(o['cfgs'])};{o['start_s'][11:16]}-{o['end_s'][11:16]})"
                                              for o in overlap(j)))
        row.update(server_log_stat(j["job"], m["cfg"]))
    rows.append(row)
    del d

ref = defaultdict(list)
for r in rows:
    ref[(r["model"], r["workload"], r["config"])].append(r["low_load_tpot_ms"])
for r in rows:
    xs = sorted(ref[(r["model"], r["workload"], r["config"])])
    h = len(xs) // 2
    med = xs[h] if len(xs) % 2 else (xs[h - 1] + xs[h]) / 2
    r["ref_ms"], r["ref_runs"] = round(med, 2), len(xs)
    r["ratio"] = round(r["low_load_tpot_ms"] / med, 2)
    for t in (2, 3, 5):
        r[f"flag{t}x"] = int(r["low_load_tpot_ms"] > t * med)

COLS = ["model", "workload", "config", "rate", "tag", "group", "n", "slo_share", "low_load_tpot_ms", "ref_ms",
        "ref_runs", "ratio", "flag2x", "flag3x", "flag5x", "itl_first30s_ms", "job", "job_candidates", "node",
        "job_start", "job_end", "job_state", "api_servers", "account", "b5_lines", "b5_ms_median", "b5_ms_first",
        "b5_ms_max", "same_node_overlap", "file_mtime"]
with open(a.out, "w", newline="") as fo:
    w = csv.DictWriter(fo, fieldnames=COLS, extrasaction="ignore")
    w.writeheader()
    for r in sorted(rows, key=lambda r: (r["model"], r["workload"], r["config"], r["rate"], r["tag"])):
        w.writerow(r)

# every server log of the mapped jobs (also servers without a result file)
with open(a.hostlog, "w", newline="") as fo:
    w = csv.writer(fo)
    w.writerow(["job", "node", "job_start", "job_end", "state", "api_servers", "config", "log_exists", "b5_lines",
                "b5_ms_median", "b5_ms_first", "b5_ms_max"])
    for j in jobs:
        for c in j["cfgs"]:
            s = server_log_stat(j["job"], c)
            w.writerow([j["job"], j["node"], j["start_s"], j["end_s"], j["state"], j["apisrv"], c, int(s["log_exists"]),
                        s["b5_lines"], s["b5_ms_median"], s["b5_ms_first"], s["b5_ms_max"]])
print(f"wrote {a.out} ({len(rows)} runs) and {a.hostlog}", file=sys.stderr)
for t in (2, 3, 5):
    print(f"flag{t}x:", ", ".join(f"{r['config']} {r['workload']} r{r['rate']} {r['tag'] or 's0'} ({r['ratio']}x)"
                                for r in rows if r[f"flag{t}x"]), file=sys.stderr)

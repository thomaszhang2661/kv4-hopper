"""12-03: run-to-run flips per KV format (does the format change vLLM's noise floor?).

Input: CSVs of bench/vllm_reasoning_check.py, grouped as name=glob (all groups of one model in one call; the first
group is the reference, normally BF16 "auto"). Per group: each file with its accuracy (to check the file-to-config
mapping), the flip count of every run pair (problems whose correctness differs between the two runs), min / max /
mean. Format comparison: per problem i and group c with k runs and s correct, the unbiased per-pair disagreement
rate f_ci = 2 s (k - s) / (k (k - 1)) (its mean over problems x n = mean flips per pair). Against the reference:
mean of d_i = f_ci - f_ref,i times n (extra flips per pair), paired sign-flip permutation test over problems
(20000 draws, seed 0, two-sided). Problems are the unit, so the shared runs inside a group do not make pairs look
independent. Pre-registration: kv-silent-failures docs/plan.md, 12-03 entry.

    python bench/flip_pairs.py --model q25_7bi bf16='results/..._500*_auto.csv' recipe='results/...'
"""
import argparse
import csv
import glob
import random
import statistics


def load(f):
    return {r["id"]: int(r["correct"]) for r in csv.DictReader(open(f))}


def perm_p(d, draws, seed=0):
    rng = random.Random(seed)
    obs = abs(sum(d))
    hits = 0
    for _ in range(draws):
        if abs(sum(x if rng.random() < 0.5 else -x for x in d)) >= obs - 1e-12:
            hits += 1
    return (hits + 1) / (draws + 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--draws", type=int, default=20000)
    p.add_argument("groups", nargs="+", help="name=glob[|glob...]; the first group is the reference")
    a = p.parse_args()
    runs, files = {}, {}
    for g in a.groups:
        name, _, pat = g.partition("=")
        fs = sorted({x for q in pat.split("|") for x in glob.glob(q)})  # "|" joins several globs
        assert len(fs) >= 2, f"{name}: need >= 2 runs, got {fs}"
        files[name] = fs
        runs[name] = [load(f) for f in fs]
    ids = sorted(set.intersection(*[set(r) for rs in runs.values() for r in rs]))
    n = len(ids)
    print(f"== {a.model}: {n} problems common to all runs")
    f = {}
    for name, rs in runs.items():
        k = len(rs)
        print(f"-- {name}: {k} runs")
        for fn, r in zip(files[name], rs):
            print(f"   {100 * sum(r[i] for i in ids) / n:5.1f}  {fn}")
        pairs = [(x, y, sum(rs[x][i] != rs[y][i] for i in ids)) for x in range(k) for y in range(x + 1, k)]
        fl = [c for _, _, c in pairs]
        print("   flips per pair: " + " ".join(f"{x}-{y}:{c}" for x, y, c in pairs))
        print(f"   min {min(fl)}  max {max(fl)}  mean {statistics.mean(fl):.1f}  (rate {statistics.mean(fl) / n:.3f})")
        f[name] = {i: 2 * sum(r[i] for r in rs) * (k - sum(r[i] for r in rs)) / (k * (k - 1)) for i in ids}
    ref = a.groups[0].partition("=")[0]
    print(f"-- against {ref}: extra flips per pair (mean of f_c - f_ref over problems x n), sign-flip p")
    for name in runs:
        if name == ref:
            continue
        d = [f[name][i] - f[ref][i] for i in ids]
        mr = statistics.mean(f[ref].values()) * n
        mc = statistics.mean(f[name].values()) * n
        ratio = mc / mr if mr else float("inf")
        print(f"   {name:14s} {mc:6.1f} vs {mr:6.1f}  diff {sum(d):+6.1f}  ratio {ratio:4.2f}  p = {perm_p(d, a.draws):.4f}")


if __name__ == "__main__":
    main()

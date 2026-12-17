"""12-04: where do same-order reruns differ? (descriptive follow-up to bench/flip_pairs.py, job 12373912)

For each pair of MATH-500 result CSVs from runs with the same submission order, count problems whose
gen_tokens, head text or correctness differ, and where those problems sit (row = submission position).
Usage: python bench/same_order_diff.py label=a.csv,b.csv [label=...]
"""
import csv, statistics, sys


def load(f):
    rows = list(csv.DictReader(open(f)))
    return [r["id"] for r in rows], {r["id"]: r for r in rows}


for arg in sys.argv[1:]:
    label, files = arg.split("=", 1)
    fa, fb = files.split(",")
    oa, a = load(fa)
    ob, b = load(fb)
    same_order = oa == ob
    ids = [i for i in oa if i in b]
    tok = [i for i in ids if a[i]["gen_tokens"] != b[i]["gen_tokens"]]
    head = [i for i in ids if a[i]["head"] != b[i]["head"]]
    corr = [i for i in ids if a[i]["correct"] != b[i]["correct"]]
    pos = {i: k for k, i in enumerate(oa)}
    print(f"== {label}: n={len(ids)} same_order={same_order}")
    print(f"   differ: gen_tokens {len(tok)}  head(first chars) {len(head)}  correct {len(corr)}")
    if tok:
        p = sorted(pos[i] for i in tok)
        ta = [int(a[i]["gen_tokens"]) for i in tok]
        tall = [int(a[i]["gen_tokens"]) for i in ids]
        print(f"   positions of gen_tokens diffs: min {p[0]} median {statistics.median(p)} max {p[-1]}")
        print(f"   gen_tokens of differing problems (run a): median {statistics.median(ta)}  "
              f"all problems median {statistics.median(tall)}")
        print(f"   correct-flips that also differ in gen_tokens: {sum(i in tok for i in corr)} of {len(corr)}")
    unfinished = [sum(r["finished"] != "1" for r in d.values()) for d in (a, b)]
    print(f"   unfinished (hit max tokens): a {unfinished[0]}  b {unfinished[1]}")

"""Paired comparison of bench/sglang_gsm8k.py runs: accuracy, difference vs a reference config, 95% bootstrap CI
over problems, exact McNemar p.   python bench/sglang_gsm8k_compare.py ref.json other.json [...]"""
import json
import math
import random
import sys


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def main():
    runs = [json.load(open(p)) for p in sys.argv[1:]]
    ref = runs[0]
    print(f"{ref['config']}: {ref['acc']:.4f} ({sum(ref['correct'])}/{ref['n']})")
    rng = random.Random(0)
    for r in runs[1:]:
        a, b = r["correct"], ref["correct"]
        assert len(a) == len(b)
        n = len(a)
        d = [x - y for x, y in zip(a, b)]
        boots = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(2000))
        only_r, only_ref = sum(x and not y for x, y in zip(a, b)), sum(y and not x for x, y in zip(a, b))
        print(f"{r['config']}: {r['acc']:.4f}  diff vs {ref['config']} {100 * sum(d) / n:+.2f} pts "
              f"[{100 * boots[50]:+.2f}, {100 * boots[1949]:+.2f}]  (only {r['config']} {only_r}, only "
              f"{ref['config']} {only_ref}, McNemar p {mcnemar(only_r, only_ref):.3f})")


if __name__ == "__main__":
    main()

"""11-24: shared interval statistics for the serving analyses (bench/analyze_serve.py, bench/analyze_steady.py).
docs/plan_EN.md 11-24 "User review of the interval / exclusion plan"; results in docs/serving_stats_11-24.md.

Requests of one run share the queue, so their SLO hits are correlated in arrival order and resampling single requests
(the old `--boot`) understates the uncertainty. Here:
- circular block bootstrap over the hits in arrival order, block length L = k x p99 request latency of the run
  (latency = arrival to last token, completed requests), k = 1, 2, 4; block size in requests = arrivals per L
  (mean inter-arrival time from start_times), capped at n. With few blocks (n / b < ~10) the interval is not
  informative; with b = n every draw is a rotation of the run and the interval has zero width;
- a share at 0 or 1 gives a zero-width interval whatever the block, so every run also gets a one-sided 95%
  Clopper-Pearson lower bound (a) with the nominal n and (b) with an effective n:
  n_eff = n / deff, deff = max(1, var_block(k = 2) / (p (1 - p) / n)) when 0 < p < 1 (deff is not allowed below 1,
  so n_eff <= n); when p is 0 or 1, n_eff = number of non-overlapping blocks of length 1 x p99 latency in the arrival
  window = max(1, floor(window / L1)). The bound for non-integer n_eff uses x_eff = p n_eff in the beta form
  (lower = Beta^-1(0.05; x, n - x + 1); for p = 1 that is 0.05^(1 / n)).
Pure Python. `python bench/serve_stats.py --selftest` checks the beta-form bound against the binomial sum.
"""
import math
import random

KS = (1, 2, 4)
RULE = ("v2 (11-24): n_eff = min(n/deff, max(1, floor(window / (1 x p99 latency)))) with deff = max(1, var_block_k2 / "
        "(p(1-p)/n)) if 0<p<1, else the block count; v1 (n/deff alone if 0<p<1) kept as n_eff_v1")


def hits_in_arrival_order(d, ttft=2.0, tpot=0.100, keep=None):
    """Per-request SLO hits sorted by arrival (start_times; file order if absent). A failed request misses.
    keep(rel_start) -> bool selects requests by arrival time relative to the first arrival (default: all).
    Returns (hits, starts, latencies of the kept completed requests)."""
    n = len(d["ttfts"])
    st = d.get("start_times") or [float(i) for i in range(n)]
    s0 = min(st) if st else 0.0
    order = sorted(range(n), key=lambda i: st[i])
    hits, starts, lats = [], [], []
    for i in order:
        if keep is not None and not keep(st[i] - s0):
            continue
        e, t, l, o = d["errors"][i], d["ttfts"][i], d["latencies"][i], d["output_lens"][i]
        if e:
            hits.append(0)
        else:
            tp = (l - t) / (o - 1) if o > 1 else 0.0
            hits.append(int(t <= ttft and tp <= tpot))
            lats.append(l)
        starts.append(st[i])
    return hits, starts, lats


def pctl(xs, q):
    """Same nearest-rank convention as analyze_serve.pct."""
    xs = sorted(xs)
    if not xs:
        return float("nan")
    i = min(len(xs) - 1, max(0, int(round(q / 100 * (len(xs) - 1)))))
    return xs[i]


def circular_block_boot(ok, b, draws, seed=1):
    """Circular block bootstrap of the mean of ok with block size b (requests). Returns (lo, hi, var) with the same
    percentile convention as the request bootstrap (xs[int(0.025 D)], xs[int(0.975 D) - 1])."""
    n = len(ok)
    b = max(1, min(int(b), n))
    pre = [0]
    for v in ok + ok:
        pre.append(pre[-1] + v)
    rng = random.Random(seed)
    m, last = divmod(n, b)
    xs = []
    for _ in range(draws):
        s = 0
        for _ in range(m):
            j = rng.randrange(n)
            s += pre[j + b] - pre[j]
        if last:
            j = rng.randrange(n)
            s += pre[j + last] - pre[j]
        xs.append(s / n)
    xs.sort()
    mu = sum(xs) / draws
    var = sum((x - mu) ** 2 for x in xs) / (draws - 1)
    return xs[int(0.025 * draws)], xs[int(0.975 * draws) - 1], var


def _betacf(a, b, x):
    """Continued fraction of the incomplete beta function (modified Lentz)."""
    tiny, qab, qap, qam = 1e-300, a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 1000):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        de = d * c
        h *= de
        if abs(de - 1.0) < 1e-14:
            break
    return h


def betainc(a, b, x):
    """Regularized incomplete beta I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbt = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(lbt) * _betacf(a, b, x) / a
    return 1.0 - math.exp(lbt) * _betacf(b, a, 1.0 - x) / b


def cp_lower(x, n, alpha=0.05):
    """One-sided (1 - alpha) Clopper-Pearson lower bound, beta form, valid for non-integer x and n (0 <= x <= n)."""
    if n <= 0:
        return float("nan")
    if x <= 0:
        return 0.0
    if x >= n:
        return alpha ** (1.0 / n)
    a, b = x, n - x + 1.0
    lo, hi = 0.0, 1.0
    for _ in range(80):  # quantile: I_p(a, b) = alpha
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if betainc(a, b, mid) < alpha else (lo, mid)
    return lo


def block_columns(ok, starts, lats, window, draws=2000, seed=1, ks=KS):
    """New interval columns for one run. ok: hits in arrival order; starts: their arrival times; lats: latencies of
    the completed ones; window: arrival window (s) for the n_eff rule at p in {0, 1}."""
    n = len(ok)
    out = {}
    if n == 0:
        return out
    p = sum(ok) / n
    L1 = pctl(lats, 99) if lats else float("nan")
    span = (max(starts) - min(starts)) if n > 1 else 0.0
    gap = span / (n - 1) if n > 1 and span > 0 else float("nan")
    out["p99_latency_s"] = round(L1, 1)
    var2 = None
    for k in (ks if draws > 0 else ()):  # --boot 0: no bootstrap columns; n_eff then uses the block rule
        b = n if not (gap == gap and L1 == L1) else max(1, min(n, int(round(k * L1 / gap))))
        lo, hi, var = circular_block_boot(ok, b, draws, seed)
        out[f"bb{k}_block"] = b
        out[f"bb{k}_nblocks"] = round(n / b, 2)
        out[f"bb{k}_lo"] = round(lo, 4)
        out[f"bb{k}_hi"] = round(hi, 4)
        if k == 2:
            var2 = var
    out["cp_lo95_nominal"] = round(cp_lower(sum(ok), n), 4)
    nblk = float(max(1, int(math.floor(window / L1)))) if L1 == L1 and L1 > 0 else 1.0
    # v1 (11-24, specified before computing): deff from the k = 2 block bootstrap when 0 < p < 1, else the block count.
    # Flaw found on the data: when one k = 2 block spans the whole run its variance is 0, deff = 1, n_eff = n (the
    # least conservative answer where the data are weakest). v2 (user, 11-24): n_eff = min(n / deff, block count),
    # no threshold; both are reported.
    if 0 < p < 1 and var2 is not None:
        deff = max(1.0, var2 / (p * (1 - p) / n))
        neff1 = n / deff
        out["deff_k2"] = round(deff, 2)
    elif 0 < p < 1:  # no bootstrap was run
        neff1 = nblk
        out["deff_k2"] = ""
    else:
        neff1 = nblk
        out["deff_k2"] = ""
    neff = min(neff1, nblk)
    out["n_blocks_1xp99"] = nblk
    out["n_eff_v1"] = round(neff1, 1)
    out["cp_lo95_eff_v1"] = round(cp_lower(p * neff1, neff1), 4)
    out["neff_rule"] = "min(n/deff_k2;blocks_1xp99)"
    out["n_eff"] = round(neff, 1)
    out["cp_lo95_eff"] = round(cp_lower(p * neff, neff), 4)
    return out


BLOCK_COLS = (["p99_latency_s"] + [f"bb{k}_{c}" for k in KS for c in ("block", "nblocks", "lo", "hi")]
              + ["cp_lo95_nominal", "deff_k2", "n_blocks_1xp99", "n_eff_v1", "cp_lo95_eff_v1", "n_eff", "neff_rule",
                 "cp_lo95_eff"])


def low_load_tpot(d, first=20):
    """Median TPOT (ms) of the first `first` completed requests in arrival order (outputs > 1 token)."""
    n = len(d["ttfts"])
    st = d.get("start_times") or [float(i) for i in range(n)]
    xs = []
    for i in sorted(range(n), key=lambda i: st[i]):
        if d["errors"][i] or d["output_lens"][i] <= 1:
            continue
        xs.append((d["latencies"][i] - d["ttfts"][i]) / (d["output_lens"][i] - 1))
        if len(xs) == first:
            break
    xs.sort()
    if not xs:
        return float("nan")
    h = len(xs) // 2
    return 1e3 * (xs[h] if len(xs) % 2 else (xs[h - 1] + xs[h]) / 2)


def early_itl(d, seconds=30.0):
    """Secondary, closer to 'no load': median inter-token gap (ms) of all tokens emitted within `seconds` of the
    first arrival (needs itls and start_times)."""
    st, itls = d.get("start_times"), d.get("itls")
    if not st or not itls:
        return float("nan")
    s0, xs = min(st), []
    for s, t, e, gaps in zip(st, d["ttfts"], d["errors"], itls):
        if e or not gaps:
            continue
        tt = s + t
        for g in gaps:
            tt += g
            if tt - s0 >= seconds:
                break
            xs.append(g)
    xs.sort()
    if not xs:
        return float("nan")
    h = len(xs) // 2
    return 1e3 * (xs[h] if len(xs) % 2 else (xs[h - 1] + xs[h]) / 2)


def _selftest():
    def binom_tail_lower(x, n, alpha=0.05):  # the integer version of analyze_steady.cp_lower
        def tail(p):
            return sum(math.exp(math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
                                + k * math.log(p) + (n - k) * math.log1p(-p)) for k in range(x, n + 1))
        lo, hi = 0.0, x / n
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if tail(mid) < alpha else (lo, mid)
        return lo
    worst = 0.0
    for x, n in [(1, 1), (2, 2), (5, 10), (149, 150), (148, 150), (225, 225), (438, 443), (700, 750), (3, 900)]:
        a, b = cp_lower(x, n), binom_tail_lower(x, n)
        worst = max(worst, abs(a - b))
        print(f"selftest cp_lower x={x} n={n}: beta {a:.6f} binom {b:.6f}")
    rng = random.Random(0)
    iid = [int(rng.random() < 0.9) for _ in range(900)]
    lo, hi, var = circular_block_boot(iid, 1, 4000)
    print(f"selftest iid p=0.9 n=900, b=1: var ratio to binomial {var / (0.9 * 0.1 / 900):.3f} (expect ~1)")
    print(f"selftest max |beta - binom| = {worst:.2e}", "OK" if worst < 1e-4 else "FAIL")


if __name__ == "__main__":
    import sys
    if "--selftest" in sys.argv:
        _selftest()

"""Which token's K parameters does BitDecoding's Hopper decode apply to each token? (12-02)

docs/notes/bitdecoding_k_path_12-02.md: the source reading leaves the per-token scale / zero index inside
dequantize_Ktensor as the suspect for the wrong K scores (V and GQA are right, results/bitdecoding_diag_H200.txt).
Inputs that per-token asymmetric 4-bit quantization reproduces exactly, so any error is a layout error:

  V one-hot by token: v[t] = e_t (S = 128 = one block; codes 0 / 15, exact), so the output is the probability vector p.
  Test Z (zeros): k[h, t, :] = c[h, t] (constant rows -> scale 0, zero = c, exact); q = alpha * ones.
      log p_t = alpha * sm * 128 * c^_t + const, so c^_t (up to a constant) is the zero the decode used for token t.
  Test S (scales): k[h, t, :] = a[h, t] * w, w = (+1, -1, +1, ...) (codes 0 / 15, zero = -a, exact); q = beta * w.
      q . k^_t = beta * 15 * scale_used * 64 - (zero terms cancel, sum w = 0), so log p gives the scale used for t.
  Head identity: the values of KV head h are the base pattern times (1 + h / 8), so the fitted slope of the recovered
  values against the base pattern names the head whose parameters were read.
  Block 2: S = 256, block 1 pushed to probability ~0 (constant K far below), v[t] = e_{t - 128} on block 2.
For every case prints: the head each query head's parameters came from, how many of the 128 tokens map to themselves,
the first 16 entries of the recovered token map, the largest residual, and the error on random K for reference.
"""
import math

import torch

from baselines.bitdecoding.build import load
from bench.bench_bitdecoding import bd_inputs

ext = load()
D = 128
SM = 1 / math.sqrt(D)
W = torch.tensor([1.0 if d % 2 == 0 else -1.0 for d in range(D)])


def fwd(q, k, v):
    b, s, hkv, _ = k.shape
    kp, kpar, vp, vpar, cu = bd_inputs(k, v)
    ext.pack(k.reshape(b * s, hkv, D), kp, kpar, v.reshape(b * s, hkv, D), vp, vpar, cu, s)
    return ext.fwd(q, k, kp, kpar, v, vp, vpar, SM, 0).float()[0, 0]          # (Hq, D)


def recover(p, base, slopes, gain):
    """p (128,) probabilities over one block -> (source head, token map, max residual)."""
    x = torch.log(p.clamp_min(1e-30)) / gain                                  # value used, up to a constant
    xs, bs = torch.sort(x).values, torch.sort(base).values
    xs, bs = xs - xs.mean(), bs - bs.mean()
    slope = float((xs * bs).sum() / (bs * bs).sum())
    head = int(torch.argmin((slopes - slope).abs()))
    vals = base * float(slopes[head])
    x = x - x.mean() + vals.mean()
    tok = torch.argmin((x[:, None] - vals[None, :]).abs(), dim=1)
    res = float((x - vals[tok]).abs().max())
    return head, slope, tok, res


def case(test, hq, hkv, block2=False):
    torch.manual_seed(0)
    g = hq // hkv
    slopes = torch.tensor([1 + h / 8 for h in range(hkv)])
    t = torch.arange(128, dtype=torch.float32)
    if test == "Z":
        base = (t - 64) / 32                                                   # exact in fp16
        rows = base[None, :, None] * slopes[:, None, None] * torch.ones(D)     # (Hkv, 128, D)
        alpha = 0.18
        q = torch.full((hq, D), alpha)
        gain = alpha * SM * D
    else:
        base = 0.25 + t / 128
        rows = (base[None, :] * slopes[:, None])[:, :, None] * W                # (Hkv, 128, D)
        beta = 0.3
        q = beta * W.expand(hq, D)
        gain = beta * SM * D
    v = torch.eye(D)[None].expand(hkv, 128, D)                                  # v[h, t] = e_t
    if block2:
        k = torch.cat([torch.full((hkv, 128, D), -8.0), rows], dim=1)
        v = torch.cat([torch.zeros(hkv, 128, D), v], dim=1)
    else:
        k = rows
    k = k.permute(1, 0, 2)[None].contiguous().half().cuda()                     # (1, S, Hkv, D)
    v = v.permute(1, 0, 2)[None].contiguous().half().cuda()
    out = fwd(q.half().cuda()[None, None], k, v)                                # (Hq, D) = p over the block
    tag = f"test {test} Hq={hq} Hkv={hkv}{' block 2' if block2 else ''}"
    lines = []
    for h in range(hq):
        p = out[h].cpu()
        src, slope, tok, res = recover(p, base, slopes, gain)
        ident = int((tok == t.long()).sum())
        lines.append((h, h // g, src, slope, ident, tok[:16].tolist(), res, float(p.sum())))
    bad = [l for l in lines if l[2] != l[1] or l[4] != 128]
    print(f"{tag}: {len(lines) - len(bad)} of {hq} query heads exact (right head, 128/128 tokens)", flush=True)
    for h, want, src, slope, ident, first, res, psum in (bad[:4] if bad else lines[:1]):
        print(f"   q head {h}: kv head {want}, params from head {src} (slope {slope:.3f}), {ident}/128 tokens "
              f"map to themselves, first 16 {first}, max residual {res:.2e}, sum p {psum:.4f}", flush=True)


def random_ref(hq, hkv):
    torch.manual_seed(0)
    q = torch.randn(1, 1, hq, D, device="cuda", dtype=torch.float16)
    k = torch.randn(1, 1024, hkv, D, device="cuda", dtype=torch.float16)
    v = torch.randn_like(k)
    out = fwd(q, k, v)
    idx = torch.arange(hq, device="cuda") // (hq // hkv)
    kk, vv = k.float()[0][:, idx].permute(1, 0, 2), v.float()[0][:, idx].permute(1, 0, 2)
    ref = torch.einsum("hs,hsd->hd", torch.softmax(torch.einsum("hd,hsd->hs", q.float()[0, 0], kk) * SM, -1), vv)
    print(f"random K/V reference, Hq={hq} Hkv={hkv}, S=1024: err mean {(out - ref).abs().mean():.3e}, "
          f"|ref| mean {ref.abs().mean():.3e}", flush=True)


print(torch.cuda.get_device_name(), flush=True)
for test in ("Z", "S"):
    for hq, hkv in ((1, 1), (8, 8), (32, 8)):
        case(test, hq, hkv)
    case(test, 8, 8, block2=True)
for hq, hkv in ((8, 8), (32, 8)):
    random_ref(hq, hkv)
print("LAYOUT TEST DONE", flush=True)

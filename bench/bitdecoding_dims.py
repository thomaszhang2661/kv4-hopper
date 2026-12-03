"""Follow-up to bench/bitdecoding_layout.py (12-02): there, q.k^ came out at exactly 1/4 of q.k for constant and
+-a K rows, with the right head and token order. Which head dimensions of K survive the decode, and where do they go?

  D1: sequence b of a batch of 128 has K[b, t, :] = c_t e_b (one nonzero dimension, b; per-token 4-bit is exact:
      min / max are 0 and c_t), V one-hot by token (output = p), q = alpha * ones. The slope of log p against c over
      the 128 tokens, divided by alpha * sm, is the weight with which stored dimension b enters the score (1 if right).
  D2: the same K with q = alpha * e_j for each j: the slope gives M[b, j], the weight of stored dimension b in query
      dimension j (identity if right).
  D3: D1 with softmax_scale 1 instead of 1/sqrt(128): if the kernel applies the scale it is given, the weights agree.
"""
import math

import torch

from baselines.bitdecoding.build import load
from bench.bench_bitdecoding import bd_inputs

ext = load()
D, S, B = 128, 128, 128
SM = 1 / math.sqrt(D)
c = (torch.arange(S, dtype=torch.float32) - 64) / 32
ALPHA = 0.5

k = torch.zeros(B, S, 1, D)
for b in range(B):
    k[b, :, 0, b] = c
k = k.half().cuda()
v = torch.eye(D)[None, :, None, :].expand(B, S, 1, D).contiguous().half().cuda()
kp, kpar, vp, vpar, cu = bd_inputs(k, v)
ext.pack(k.reshape(B * S, 1, D), kp, kpar, v.reshape(B * S, 1, D), vp, vpar, cu, S)


def weights(q, sm):
    p = ext.fwd(q.half().cuda(), k, kp, kpar, v, vp, vpar, sm, 0).float()[:, 0, 0]     # (B, D) = p per sequence
    lp = torch.log(p.clamp_min(1e-30)).cpu()
    cc = c - c.mean()
    slope = ((lp - lp.mean(1, keepdim=True)) * cc).sum(1) / (cc * cc).sum()
    return slope / (ALPHA * sm)                                                          # (B,)


print(torch.cuda.get_device_name(), flush=True)
w1 = weights(torch.full((B, 1, 1, D), ALPHA), SM)
print("D1 weight of each stored dim (q = ones):", flush=True)
for r in range(0, D, 16):
    print("  dims %3d-%3d: " % (r, r + 15) + " ".join(f"{x:5.2f}" for x in w1[r:r + 16].tolist()), flush=True)
print(f"  dims with |w - 1| < 0.05: {int(((w1 - 1).abs() < 0.05).sum())}, |w| < 0.05: {int((w1.abs() < 0.05).sum())}",
      flush=True)
M = torch.zeros(D, D)
for j in range(D):
    q = torch.zeros(B, 1, 1, D)
    q[..., j] = ALPHA
    M[:, j] = weights(q, SM)
best = M.abs().argmax(1)
print("D2 for each stored dim b: query dim j with the largest |M[b, j]| and that weight", flush=True)
for r in range(0, D, 16):
    print("  b %3d-%3d: " % (r, r + 15) + " ".join(f"{int(best[i])}:{float(M[i, best[i]]):.2f}" for i in range(r, r + 16)),
          flush=True)
print(f"  identity entries |M[b, b] - 1| < 0.05: {int(((M.diag() - 1).abs() < 0.05).sum())} of {D}; "
      f"off-diagonal |M| > 0.05: {int(((M - torch.diag(M.diag())).abs() > 0.05).sum())}", flush=True)
w3 = weights(torch.full((B, 1, 1, D), ALPHA), 1.0)
print(f"D3 softmax_scale 1: max |w3 - w1| = {float((w3 - w1).abs().max()):.3e}", flush=True)
print("DIMS TEST DONE", flush=True)

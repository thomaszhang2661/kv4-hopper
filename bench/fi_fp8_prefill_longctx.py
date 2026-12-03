"""11-30: kernel-level check of FlashInfer's FP8 paged prefill at long context, called the way vLLM 0.33 calls it
(docs/lit/flashinfer_fp8_prefill_longctx_11-30.md; plan entry 11-30). Real activations, not random inputs: FP8 softmax
defects can be invisible on Gaussian data (flashinfer #5020).

For each length N: a RULER-style multi-key prompt of N tokens (bench/ruler_lite.make_trial, seed "fi3k-multikey-N-0",
disjoint from the test trials) runs through Llama-3.1-8B in BF16 up to the deepest requested layer; forward pre-hooks
rebuild that layer's q, k (post-RoPE) and v from its input hidden states. The last QL query positions attend to all N
keys (causal, as the final prefill chunk does).

Attention computed five ways, compared on the same QL x 32 heads x 128 outputs:
  ref      FP32 attention on the BF16 q, k, v (the target)
  ref8     FP32 attention on BF16 q and the FP8-at-scale-1.0 k, v (dequantized): the storage error alone
  fi_bf16  FlashInfer, BF16 q, BF16 paged KV
  fi_q16   FlashInfer, BF16 q, FP8 paged KV (vLLM with disable_flashinfer_q_quantization)
  fi_q8    FlashInfer, FP8 q (scaled_fp8_quant at q_scale 1.0, as vLLM), FP8 paged KV: vLLM's default on SM90
FP8 KV is cast at vLLM's default k_scale = v_scale = 1.0 (saturating at 448), pages of 16 tokens, NHD.
Metrics per (N, layer, config): relative L2 error ||o - ref|| / ||ref|| and the mean per-row cosine against ref,
and the same against ref8 (kernel error with the storage error removed). The wrapper's resolved backend is printed.

    python bench/fi_fp8_prefill_longctx.py --lens 8192,32768,65536,122880 --layers 2,15,30 \
        --out results/fi_fp8_prefill_longctx.csv
"""
import argparse
import csv
import os
import random
import time
import zlib

import torch

from bench.ruler_lite import make_trial
from bench.ruler_margin import rotate_half

E4M3 = torch.float8_e4m3fn
PAGE = 16


def to_fp8(x):
    return x.float().clamp(-448.0, 448.0).to(E4M3)


def attn_ref(q, k, v, scale):
    """q (QL, H, D) at the last QL positions of an N-token sequence; k, v (N, Hk, D); causal; FP32."""
    QL, H, D = q.shape
    N, Hk, _ = k.shape
    G = H // Hk
    kf = k.float().repeat_interleave(G, dim=1).transpose(0, 1)        # (H, N, D)
    vf = v.float().repeat_interleave(G, dim=1).transpose(0, 1)
    out = torch.empty(QL, H, D, device=q.device)
    pos_q = torch.arange(N - QL, N, device=q.device)
    for h in range(H):
        s = (q[:, h].float() @ kf[h].T) * scale                          # (QL, N)
        s.masked_fill_(torch.arange(N, device=q.device)[None, :] > pos_q[:, None], float("-inf"))
        out[:, h] = torch.softmax(s, -1) @ vf[h]
    return out


def fi_run(flashinfer, ws, q, k, v, scale, q_dtype, kv_dtype):
    """vLLM-style paged prefill: q (QL, H, D) already in q_dtype; k, v (N, Hk, D) in kv_dtype."""
    QL, H, D = q.shape
    N, Hk, _ = k.shape
    npg = (N + PAGE - 1) // PAGE
    cache = torch.zeros(npg, 2, PAGE, Hk, D, dtype=kv_dtype, device=q.device)
    for j, t in ((0, k), (1, v)):                                    # cache[:, j] is strided: fill via a padded buffer
        buf = torch.zeros(npg * PAGE, Hk, D, dtype=kv_dtype, device=q.device)
        buf[:N] = t
        cache[:, j] = buf.view(npg, PAGE, Hk, D)
    w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(ws, "NHD", backend="auto")
    w.plan(qo_indptr=torch.tensor([0, QL], dtype=torch.int32),
           paged_kv_indptr=torch.tensor([0, npg], dtype=torch.int32),
           paged_kv_indices=torch.arange(npg, dtype=torch.int32, device=q.device),
           paged_kv_last_page_len=torch.tensor([N - (npg - 1) * PAGE], dtype=torch.int32),
           num_qo_heads=H, num_kv_heads=Hk, head_dim_qk=D, page_size=PAGE, causal=True, sm_scale=scale,
           q_data_type=q_dtype, kv_data_type=kv_dtype, o_data_type=torch.bfloat16)
    o = torch.empty(QL, H, D, dtype=torch.bfloat16, device=q.device)
    w.run(q, cache, q_scale=1.0, k_scale=1.0, v_scale=1.0, out=o)
    return o.float(), getattr(w, "_backend", "?")


def metrics(o, r):
    rel = ((o - r).norm() / r.norm()).item()
    cos = torch.nn.functional.cosine_similarity(o.flatten(1), r.flatten(1), dim=-1).mean().item()
    return rel, cos


def main():
    import flashinfer
    from transformers import AutoModelForCausalLM, AutoTokenizer
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="meta-llama/Llama-3.1-8B")
    p.add_argument("--lens", default="8192,32768,65536,122880")
    p.add_argument("--layers", default="2,15,30")
    p.add_argument("--ql", type=int, default=64)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    commit = os.environ.get("KV4_COMMIT", "unset")
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).cuda().eval()  # vLLM env: no accelerate
    cfg = model.config
    H, Hk = cfg.num_attention_heads, cfg.num_key_value_heads
    D = getattr(cfg, "head_dim", None) or cfg.hidden_size // H
    scale = D ** -0.5
    want = [int(x) for x in a.layers.split(",")]
    grab = {}

    class Stop(Exception):
        pass

    def hook(li):
        def f(mod, args, kwargs):
            hs = kwargs.get("hidden_states", args[0] if args else None)
            cos, sin = kwargs.get("position_embeddings", args[1] if len(args) > 1 else None)
            with torch.no_grad():
                S = hs.shape[1]
                q = mod.q_proj(hs[:, -a.ql:]).view(1, a.ql, H, D).transpose(1, 2)
                k = mod.k_proj(hs).view(1, S, Hk, D).transpose(1, 2)
                v = mod.v_proj(hs).view(1, S, Hk, D)
                c, s_ = cos.unsqueeze(1), sin.unsqueeze(1)
                q = q * c[:, :, -a.ql:] + rotate_half(q) * s_[:, :, -a.ql:]
                k = k * c + rotate_half(k) * s_
                grab[li] = (q[0].transpose(0, 1).contiguous(), k[0].transpose(0, 1).contiguous(), v[0].contiguous())
            if li == max(want):
                raise Stop
        return f

    for li in want:
        model.model.layers[li].self_attn.register_forward_pre_hook(hook(li), with_kwargs=True)
    ws = torch.empty(256 << 20, dtype=torch.uint8, device="cuda")
    rows, t0 = [], time.time()
    print(f"{a.model} FlashInfer {flashinfer.__version__} FP8 prefill check, lens {a.lens}, layers {want}, QL {a.ql}, "
          f"commit {commit}, {torch.cuda.get_device_name()}", flush=True)
    for N in [int(x) for x in a.lens.split(",")]:
        ids, _ = make_trial("multikey", tok, N, random.Random(zlib.crc32(f"fi3k-multikey-{N}-0".encode())), None)
        grab.clear()
        with torch.no_grad():
            try:
                model(torch.tensor([ids], device="cuda"), use_cache=False)
            except Stop:
                pass
        for li in want:
            q, k, v = grab[li]                                        # (QL, H, D), (N', Hk, D), (N', Hk, D)
            Nn = k.shape[0]
            k8, v8 = to_fp8(k), to_fp8(v)
            ref = attn_ref(q, k, v, scale)
            ref8 = attn_ref(q, k8.to(torch.bfloat16), v8.to(torch.bfloat16), scale)
            outs = {"ref8": (ref8, "fp32")}
            # 11-30: 12247136 hit an illegal memory access at layer 30 (N = 8170), reported asynchronously; print and
            # synchronize around every FlashInfer call so a failure names its configuration
            for name, qq, kk_, vv, qd, kd in (("fi_bf16", q, k, v, torch.bfloat16, torch.bfloat16),
                                               ("fi_q16", q, k8, v8, torch.bfloat16, E4M3),
                                               ("fi_q8", to_fp8(q), k8, v8, E4M3, E4M3)):
                print(f"  calling {name} N {Nn} layer {li}", flush=True)
                outs[name] = fi_run(flashinfer, ws, qq, kk_, vv, scale, qd, kd)
                torch.cuda.synchronize()
            for name, (o, be) in outs.items():
                rel, cos = metrics(o, ref)
                rel8, cos8 = metrics(o, ref8)
                rows.append(dict(model=a.model, N=Nn, layer=li, config=name, backend=be, rel_err=f"{rel:.5f}",
                                 cos=f"{cos:.6f}", rel_err_vs_ref8=f"{rel8:.5f}", cos_vs_ref8=f"{cos8:.6f}",
                                 k_absmax=f"{k.abs().max().item():.2f}", v_absmax=f"{v.abs().max().item():.3f}",
                                 q_absmax=f"{q.abs().max().item():.2f}", commit=commit))
                print(f"N {Nn:6d} layer {li:2d} {name:8s} [{be}]: rel {rel:.4f} cos {cos:.5f} | vs ref8 rel {rel8:.4f} "
                      f"({time.time() - t0:.0f} s)", flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


if __name__ == "__main__":
    main()

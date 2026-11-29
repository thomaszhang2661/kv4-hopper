"""11-21 (C2): the cost of rounding P to FP8 E4M3 for P V on Hopper FP8 tensor cores (simulated), on top of a KV format.

Same measurement as bench/accuracy_kl.py (KL of next-token distributions from BF16 on wikitext-2 test windows, the
cache fake-quantized in DynamicCache.update; formats and configs imported from there), but the model's `sdpa`
attention is replaced by a wrapper: for the unquantized reference and for configs without `+p`, it calls HF's own
sdpa_attention_forward unchanged (so those numbers equal accuracy_kl.py's); for a config `name+p<scale>` it computes
attention explicitly in FP32 with the unnormalized probabilities P = exp(s - rowmax) (in [0, 1], 1 at the row max)
multiplied by <scale>, rounded to E4M3, and divided back:
    out = (E4M3(P * scale) / scale) V / l,   l = sum of the UNROUNDED P (FP32 row sum, as a kernel keeps it)
`+p1` is the plain cast (probabilities below 2^-10 of the row max flush to zero, E4M3's smallest subnormal is 2^-9);
`+p256` scales P by 2^8 first (max 256 < 448), a free choice for a kernel (the 1/256 folds into the output scale).
`+p-1` runs the explicit FP32 path without rounding (a check: it must match the sdpa config).
The row max is the exact final one (a flash kernel's running max can only make P smaller within a tile; split-K
decode has one max per split). Rounding applies only on quantized layers (not on `@` skipped layers, which run a BF16
kernel) and not to the `--sink` BF16 sink keys (the plugin merges those separately). Prefill windows only (q length
= k length, batch 1, no padding).

    python bench/accuracy_kl_pe4m3.py --model meta-llama/Llama-3.1-8B --dtype fp32 --device cpu --ctx 2048 \
        --windows 8 --sink 4 --configs nvfp4_khs@0,nvfp4_khs@0+p1,nvfp4_khs@0+p256 --out results/c2_pe4m3_x.csv
"""
import argparse
import csv
import math
import os
import time

import torch

from bench.accuracy_kl import CONFIGS, make_cache_cls

PSTATE = None  # (p scale, sink) while a quantized layer with P rounding is running; None = HF sdpa


def make_attn(sdpa):
    def attn(module, query, key, value, attention_mask, **kw):
        if PSTATE is None:
            return sdpa(module, query, key, value, attention_mask, **kw)
        pscale, sink = PSTATE
        S, T = query.shape[2], key.shape[2]
        assert S == T and query.shape[0] == 1, "prefill windows of batch 1 only"
        g = query.shape[1] // key.shape[1]
        k = key.float().repeat_interleave(g, 1)  # = HF repeat_kv
        v = value.float().repeat_interleave(g, 1)
        scaling = kw.get("scaling") or query.shape[-1] ** -0.5
        s = (query.float() @ k.transpose(-1, -2)) * scaling
        s = s.masked_fill(~torch.ones(S, T, dtype=torch.bool, device=s.device).tril(), float("-inf"))
        p = torch.exp(s - s.amax(-1, keepdim=True))
        del s
        l = p.sum(-1, keepdim=True)
        pr = p.clone() if pscale < 0 else (p * pscale).to(torch.float8_e4m3fn).float() / pscale  # -1: check
        pr[..., :sink] = p[..., :sink]
        out = (pr @ v) / l
        return out.to(query.dtype).transpose(1, 2).contiguous(), None
    return attn


def parse(n):
    """`cfg@0+p256` -> (cfg, skip layers, p scale or 0)"""
    core, _, ps = n.partition("+p")
    cfg, _, sk = core.partition("@")
    return cfg, {int(i) for i in sk.split("+") if i}, float(ps) if ps else 0.0


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    from transformers.modeling_utils import AttentionInterface
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="meta-llama/Llama-3.1-8B")
    p.add_argument("--ctx", type=int, default=2048)
    p.add_argument("--windows", type=int, default=8)
    p.add_argument("--configs", required=True)
    p.add_argument("--sink", type=int, default=4)
    p.add_argument("--chunk", type=int, default=1024)
    p.add_argument("--out", required=True)
    p.add_argument("--dtype", default="fp32", choices=["bf16", "fp32"])
    p.add_argument("--device", default="cpu", choices=["cuda", "cpu"])
    args = p.parse_args()
    commit = os.environ.get("KV4_COMMIT", "unset")
    AttentionInterface.register("sdpa", make_attn(sdpa_attention_forward))
    dt = torch.float32 if args.dtype == "fp32" else torch.bfloat16
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dt, device_map=args.device,
                                                 attn_implementation="sdpa")
    model.eval()
    assert model.config._attn_implementation == "sdpa", model.config._attn_implementation
    from datasets import load_dataset
    text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
    ids = tok(text, return_tensors="pt").input_ids[0]
    nwin = min(args.windows, ids.numel() // args.ctx)
    print(f"{args.model}: {nwin} windows of {args.ctx}, sink {args.sink}, commit {commit}", flush=True)

    Base = make_cache_cls()

    class PCache(Base):
        pscale = 0.0

        def update(self, key_states, value_states, layer_idx, *a, **kw):
            global PSTATE
            PSTATE = (self.pscale, self.sink) if self.pscale and layer_idx not in self.skip else None
            return super().update(key_states, value_states, layer_idx, *a, **kw)

    names = args.configs.split(",")
    acc = {n: dict(kl=0.0, nll=0.0, top1=0, kl_max=0.0, n=0, bnll=0.0) for n in names}
    t0 = time.time()
    global PSTATE
    with torch.no_grad():
        for w in range(nwin):
            x = ids[w * args.ctx:(w + 1) * args.ctx].unsqueeze(0).to(args.device)
            tgt = x[0, 1:]
            base = model(x, use_cache=True, past_key_values=PCache(None, None, 0)).logits[0, :-1]
            for n in names:
                cfg, skip, ps = parse(n)
                kf, vf = CONFIGS[cfg]
                c = PCache(kf, vf, args.sink)
                c.skip, c.pscale = skip, ps
                lg = model(x, use_cache=True, past_key_values=c).logits[0, :-1]
                PSTATE = None
                a = acc[n]
                for i in range(0, lg.shape[0], args.chunk):
                    lb = torch.log_softmax(base[i:i + args.chunk].float(), -1)
                    lq = torch.log_softmax(lg[i:i + args.chunk].float(), -1)
                    kl = (lb.exp() * (lb - lq)).sum(-1)
                    a["kl"] += kl.sum().item()
                    a["kl_max"] = max(a["kl_max"], kl.max().item())
                    t = tgt[i:i + args.chunk]
                    a["nll"] -= lq.gather(-1, t[:, None]).sum().item()
                    a["bnll"] -= lb.gather(-1, t[:, None]).sum().item()
                    a["top1"] += (lq.argmax(-1) == lb.argmax(-1)).sum().item()
                    a["n"] += t.numel()
                del lg
            print(f"window {w + 1}/{nwin} done ({time.time() - t0:.0f} s)", flush=True)
    rows = []
    for n in names:
        a = acc[n]
        cfg, skip, ps = parse(n)
        kf, vf = CONFIGS[cfg]
        ppl, bppl = math.exp(a["nll"] / a["n"]), math.exp(a["bnll"] / a["n"])
        r = dict(model=args.model, ctx=args.ctx, windows=nwin, sink=args.sink, config=n, k_fmt=kf or "bf16",
                 v_fmt=vf or "bf16", p_scale=ps or "exact", mean_kl=f"{a['kl'] / a['n']:.3e}",
                 max_kl=f"{a['kl_max']:.3f}", ppl=f"{ppl:.4f}", dppl=f"{ppl - bppl:+.4f}",
                 top1_agree=f"{a['top1'] / a['n']:.4f}", dtype=args.dtype, commit=commit)
        rows.append(r)
        print(r, flush=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print("saved", args.out)


if __name__ == "__main__":
    main()

"""11-29 (E3, mechanism of the 120K multi-key loss): per head, how far the needle leads the strongest distractor in the
attention scores of the last prompt token, in BF16 and with K quantized (FP8; the recipe's NVFP4 K), on the same
crc32-seeded trials as bench/ruler_lite.py and bench/vllm_ruler.py.

For trial i (multikey, length L): prefill in BF16 (SDPA); a forward pre-hook on every attention module keeps the last
position's hidden state and RoPE (cos, sin); q = RoPE(q_proj(h)) is rebuilt from them and scored against the cached,
post-RoPE K of that layer: s_h(p) = q_h . k_p / sqrt(d). The needle is the inserted line "One of the special magic uuids
for <key> is: <val>." (tokenized on its own, so it appears verbatim in the prompt); distractors are all other tokens of
the haystack (between the prompt's preamble and its question). Per head:
    margin_h = max over needle tokens of s - max over distractor tokens of s
in three variants of K: bf16; fp8 (one scale per tensor, as kv4_hopper.formats "fp8"); recipe (NVFP4 with K rotation and the
prompt's K mean, 4 BF16 sink tokens, layer 0 in BF16: config nvfp4_khs:4 with layer 0 skipped). V is not involved.
Also, per head, the score noise: std over distractors of (s_variant - s_bf16).

Output: one CSV row per trial (best head margin, heads with margin > 0, the best BF16 head and its margin in each
variant, the median noise of the 10 heads with the largest BF16 margins) and an .npz with every head's margins.

    python bench/ruler_margin.py --lens 122880 --first 0 --trials 50 --out results/ruler_margin_120k_0.csv
"""
import argparse
import csv
import os
import random
import re
import time
import zlib

import numpy as np
import torch

from bench.accuracy_kl import fake
from bench.ruler_lite import NIAH_TMPL, make_trial

SINK = 4


def find_sub(hay, needle):
    n = len(needle)
    first = needle[0]
    for i in range(len(hay) - n + 1):
        if hay[i] == first and hay[i:i + n] == needle:
            return i
    return -1


def rotate_half(x):
    a, b = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-b, a), -1)


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="meta-llama/Llama-3.1-8B")
    p.add_argument("--lens", default="122880")
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--trials", type=int, default=50)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    commit = os.environ.get("KV4_COMMIT", "unset")
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda").eval()
    cfg = model.config
    H, Hk = cfg.num_attention_heads, cfg.num_key_value_heads
    D = getattr(cfg, "head_dim", None) or cfg.hidden_size // H
    G, scale = H // Hk, 1.0 / (D ** 0.5)
    layers = model.model.layers
    grab = {}

    def hook(li):
        def f(mod, args, kwargs):
            hs = kwargs.get("hidden_states", args[0] if args else None)
            pe = kwargs.get("position_embeddings", args[1] if len(args) > 1 else None)
            cos, sin = pe
            # 11-29: clone, so only the last token is kept; a sliced view kept each layer's whole (1, S, 4096) hidden state
            # alive (32 x ~1 GB at 120K), and kv4e3m0 12244084 ran out of memory on an 80 GB A100
            grab[li] = (hs[:, -1:].detach().clone(), cos[:, -1:].detach().clone(), sin[:, -1:].detach().clone())
        return f

    for li, layer in enumerate(layers):
        layer.self_attn.register_forward_pre_hook(hook(li), with_kwargs=True)
    enc = lambda s: tok(s, add_special_tokens=False).input_ids  # noqa: E731
    rows, allm = [], {}
    t0 = time.time()
    print(f"{a.model} margins, lens {a.lens}, trials {a.first}..{a.first + a.trials - 1}, commit {commit}, "
          f"{torch.cuda.get_device_name()}", flush=True)
    for L in [int(x) for x in a.lens.split(",")]:
        for i in range(a.first, a.first + a.trials):
            ids, refs = make_trial("multikey", tok, L, random.Random(zlib.crc32(f"multikey-{L}-{i}".encode())), None)
            val = refs[0]
            tail = tok.decode(ids[-200:])
            key = re.search(r"special magic uuids for ([0-9a-f-]{36}) mentioned", tail).group(1)
            target = enc(f"One of the special magic uuids for {key} is: {val}.\n")
            pre = enc(NIAH_TMPL.format(t="uuids", ctx="\x00", q=key).split("\x00")[0])
            post = enc(NIAH_TMPL.format(t="uuids", ctx="\x00", q=key).split("\x00")[1])
            c0, c1 = 1 + len(pre), len(ids) - len(post)          # haystack [c0, c1) (BOS first)
            t_at = find_sub(ids[c0:c1], target)
            assert t_at >= 0, "needle line not found"
            n0, n1 = c0 + t_at, c0 + t_at + len(target)
            x = torch.tensor([ids], device="cuda")
            cache = DynamicCache()
            grab.clear()
            with torch.no_grad():
                model(x, use_cache=True, past_key_values=cache, logits_to_keep=1)
                dist = torch.ones(len(ids), dtype=torch.bool, device="cuda")
                dist[:max(c0, SINK)] = False
                dist[c1:] = False
                dist[n0:n1] = False
                marg = {v: np.zeros((len(layers), H), np.float32) for v in ("bf16", "fp8", "recipe")}
                noise = {v: np.zeros((len(layers), H), np.float32) for v in ("fp8", "recipe")}
                for li, layer in enumerate(layers):
                    hs, cos, sin = grab[li]
                    attn = layer.self_attn
                    q = attn.q_proj(hs).view(1, 1, H, D).transpose(1, 2).float()       # (1, H, 1, D)
                    q = q * cos.float().unsqueeze(1) + rotate_half(q) * sin.float().unsqueeze(1)
                    K = cache.layers[li].keys                                       # (1, Hk, S, D) bf16, post-RoPE
                    variants = {"bf16": K}
                    variants["fp8"] = fake(K, "fp8", 0)
                    if li == 0:
                        variants["recipe"] = K                                      # layer 0 in BF16
                    else:
                        mu = K[:, :, SINK:].float().mean(2, keepdim=True)
                        variants["recipe"] = fake(K, "nvfp4_h~s", SINK, mu)
                    sb = None
                    for vname, KK in variants.items():
                        Kf = KK[0].float().repeat_interleave(G, 0)                  # (H, S, D)
                        s = torch.einsum("hd,hsd->hs", q[0, :, 0], Kf) * scale      # (H, S)
                        m = s[:, n0:n1].max(1).values - s[:, dist].max(1).values
                        marg[vname][li] = m.cpu().numpy()
                        if vname == "bf16":
                            sb = s
                        else:
                            noise[vname][li] = (s[:, dist] - sb[:, dist]).std(1).cpu().numpy()
                        del Kf, s
            del cache
            torch.cuda.empty_cache()
            row = dict(model=a.model, ctx=L, trial=i, prompt_tokens=len(ids), needle_pos=n0, commit=commit)
            top = np.argsort(marg["bf16"].ravel())[::-1][:10]
            bl, bh = divmod(int(top[0]), H)
            for v in ("bf16", "fp8", "recipe"):
                mv = marg[v].ravel()
                row[f"best_margin_{v}"] = round(float(mv.max()), 4)
                row[f"heads_pos_{v}"] = int((mv > 0).sum())
                row[f"bf16best_head_margin_{v}"] = round(float(mv[top[0]]), 4)
            for v in ("fp8", "recipe"):
                row[f"top10_noise_{v}"] = round(float(np.median(noise[v].ravel()[top])), 4)
            row["bf16best_head"] = f"L{bl}H{bh}"
            rows.append(row)
            allm[i] = np.stack([marg["bf16"], marg["fp8"], marg["recipe"], noise["fp8"], noise["recipe"]])
            print(f"trial {i}: best margin bf16 {row['best_margin_bf16']:+.3f} fp8 {row['best_margin_fp8']:+.3f} "
                  f"recipe {row['best_margin_recipe']:+.3f}; heads>0 {row['heads_pos_bf16']}/{row['heads_pos_fp8']}/"
                  f"{row['heads_pos_recipe']}; best head {row['bf16best_head']} ({time.time() - t0:.0f} s)",
                  flush=True)
            with open(a.out, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
                w.writeheader()
                w.writerows(rows)
            np.savez_compressed(a.out.replace(".csv", ".npz"), **{str(k): v for k, v in allm.items()})


if __name__ == "__main__":
    main()

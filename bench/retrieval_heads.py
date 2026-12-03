"""11-29: find retrieval heads (Wu et al. 2024, "Retrieval Head Mechanistically Explains Long-Context Factuality") on
calibration prompts disjoint from the test trials, for the retrieval-head K precision experiment
(docs/notes/retrieval_heads_k_precision_11-29.md).

Calibration prompts: RULER-style multi-key at length L, seeded with crc32("calib-multikey-L-i"), so they never
coincide with the test trials of bench/ruler_lite.py / bench/vllm_ruler.py (seeded "multikey-L-i"). BF16 throughout.

Copy-paste score, per query head h: the model prefills the prompt, then greedily decodes up to NEW tokens. At each decode
step t, let w_t be the generated token. A forward pre-hook on every attention module keeps that step's hidden state and
RoPE (cos, sin); q_h = RoPE(q_proj(x)) is scored against the layer's cached post-RoPE K over the prompt positions. The
step is a hit for h when h's top-1 position p lies inside the target needle's value span and ids[p] == w_t (the head
attends to exactly the token being copied). score_h = hits / number of value tokens the model reproduces, averaged over
prompts (prompts whose answer copies no value token are skipped and counted). As in Wu et al., only the target needle
(the one the question asks about) counts.

Outputs: CSV per (layer, query head): score, hits, copies; and KV-head lists for --keep-heads (bench/ruler_lite.py):
<out stem>_top{k}.txt with the k KV heads of largest score (a KV head's score = max over its query heads), plus
<out stem>_rand{k}.txt, k random KV heads (seed 1129) as the control, for k in 8, 16, 32.

    python bench/retrieval_heads.py --lens 32768 --prompts 20 --out results/retrieval_heads_32k.csv
"""
import argparse
import csv
import os
import random
import time
import zlib

import torch

from bench.ruler_lite import make_trial
from bench.ruler_margin import find_sub, rotate_half

NEW = 48


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="meta-llama/Llama-3.1-8B")
    p.add_argument("--lens", default="32768")
    p.add_argument("--prompts", type=int, default=20)
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    commit = os.environ.get("KV4_COMMIT", "unset")
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda").eval()
    cfg = model.config
    H, Hk = cfg.num_attention_heads, cfg.num_key_value_heads
    D = getattr(cfg, "head_dim", None) or cfg.hidden_size // H
    G = H // Hk
    layers = model.model.layers
    nl = len(layers)
    grab = {}

    def hook(li):
        def f(mod, args, kwargs):
            hs = kwargs.get("hidden_states", args[0] if args else None)
            pe = kwargs.get("position_embeddings", args[1] if len(args) > 1 else None)
            cos, sin = pe
            grab[li] = (hs[:, -1:].detach().clone(), cos[:, -1:].detach().clone(), sin[:, -1:].detach().clone())
        return f

    for li, layer in enumerate(layers):
        layer.self_attn.register_forward_pre_hook(hook(li), with_kwargs=True)

    hits = torch.zeros(nl, H, dtype=torch.float64)
    score_sum = torch.zeros(nl, H, dtype=torch.float64)
    used, skipped, t0 = 0, 0, time.time()
    print(f"{a.model} retrieval heads, lens {a.lens}, prompts {a.first}..{a.first + a.prompts - 1}, commit {commit}, "
          f"{torch.cuda.get_device_name()}", flush=True)
    for L in [int(x) for x in a.lens.split(",")]:
        for i in range(a.first, a.first + a.prompts):
            rng = random.Random(zlib.crc32(f"calib-multikey-{L}-{i}".encode()))
            ids, refs = make_trial("multikey", tok, L, rng, None)
            val_ids = tok(refs[0], add_special_tokens=False).input_ids
            # the value as it appears inside the needle line (tokenized in context, after "is: ")
            at = -1
            for cand in (tok(" " + refs[0], add_special_tokens=False).input_ids, val_ids):
                at = find_sub(ids, cand)
                if at >= 0:
                    val_ids = cand
                    break
            assert at >= 0, "needle value not found in the prompt"
            span = range(at, at + len(val_ids))
            span_tok = {ids[q] for q in span}
            x = torch.tensor([ids], device="cuda")
            cache = DynamicCache()
            ph = torch.zeros(nl, H, dtype=torch.float64)
            copies = 0
            S = len(ids)

            def check(out):
                """the token this forward outputs, and the hits of this forward's query (the one that produced it)"""
                nonlocal copies
                w = out.logits[:, -1].argmax(-1).item()
                if w in span_tok:
                    copies += 1
                    for li, layer in enumerate(layers):
                        hs, cos, sin = grab[li]
                        attn = layer.self_attn
                        q = attn.q_proj(hs).view(1, 1, H, D).transpose(1, 2).float()       # (1, H, 1, D)
                        q = q * cos.float().unsqueeze(1) + rotate_half(q) * sin.float().unsqueeze(1)
                        K = cache.layers[li].keys[:, :, :S].float().repeat_interleave(G, dim=1)  # prompt only
                        top = (q @ K.transpose(-1, -2)).squeeze(2).argmax(-1)[0]            # (H,)
                        ph[li] += torch.tensor([(t in span) and ids[t] == w for t in top.tolist()]).double()
                return w

            with torch.no_grad():
                grab.clear()
                w = check(model(x, use_cache=True, past_key_values=cache, logits_to_keep=1))  # prefill's last query
                for _ in range(NEW - 1):
                    if w == tok.eos_token_id:
                        break
                    grab.clear()
                    w = check(model(torch.tensor([[w]], device="cuda"), use_cache=True, past_key_values=cache))
            if copies == 0:
                skipped += 1
            else:
                used += 1
                hits += ph
                score_sum += ph / copies
            print(f"L {L} prompt {i}: {copies} value tokens copied, best head score {(ph / max(copies, 1)).max():.2f} "
                  f"({time.time() - t0:.0f} s)", flush=True)
    score = score_sum / max(used, 1)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["model", "lens", "layer", "qhead", "kvhead", "score", "hits", "prompts_used", "prompts_skipped",
                     "commit"])
        for li in range(nl):
            for h in range(H):
                wr.writerow([a.model, a.lens, li, h, h // G, f"{score[li, h]:.4f}", int(hits[li, h]), used, skipped,
                             commit])
    kv = score.view(nl, Hk, G).amax(-1)                                             # (layers, KV heads)
    order = kv.flatten().argsort(descending=True).tolist()
    stem = os.path.splitext(a.out)[0]
    rnd = random.Random(1129).sample(range(nl * Hk), 32)
    for k in (8, 16, 32):
        with open(f"{stem}_top{k}.txt", "w") as f:
            f.write(f"# top {k} KV heads by copy score (max over query heads), {a.lens}, {used} prompts, {commit}\n")
            for j in order[:k]:
                f.write(f"{j // Hk} {j % Hk}  # {kv.flatten()[j]:.3f}\n")
        with open(f"{stem}_rand{k}.txt", "w") as f:
            f.write(f"# {k} random KV heads (seed 1129), control for top{k}\n")
            for j in rnd[:k]:
                f.write(f"{j // Hk} {j % Hk}\n")
    n01 = int((score >= 0.1).sum())
    print(f"done: {used} prompts used, {skipped} skipped; query heads with score >= 0.1: {n01} of {nl * H}; "
          f"top KV heads: {[(j // Hk, j % Hk) for j in order[:8]]}", flush=True)


if __name__ == "__main__":
    main()

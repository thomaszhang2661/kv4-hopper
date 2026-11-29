"""11-28: QServe-style (SmoothAttention + per-token INT4) and KIVI-4 KV caches next to the recipe, fake quant, MATH-500
(docs/notes/smoothattention_kivi_11-28.md). Decode mode as bench/reasoning_eval.py: the prompt is prefilled in BF16,
its cache is then quantized per row over real tokens, and generated tokens are quantized as they are written.

  qserve  K: per-token asymmetric INT4 over D of K / lambda (q * lambda is exact), lambda_j = (max_t |K_j|)^0.5 over
          the row's prompt, tied across RoPE pairs (j, j + D/2); V: per-token asymmetric INT4 over D
  kivi    K: per-channel asymmetric INT4 over groups of 128 consecutive tokens; V: per-token asymmetric INT4 over
          groups of 32 dims; the trailing incomplete 128-token group stays BF16 (KIVI's full-precision residual)
Other names go to bench/reasoning_eval.run_config with bench/accuracy_kl.CONFIGS (e.g. bf16, int4a, int4a_khs:4).
--skip-layers 0 keeps layer 0 in BF16 for every config of the call.

    python bench/reasoning_baselines.py --model Qwen/Qwen2.5-7B-Instruct --configs qserve --skip-layers 0 \
        --out results/reasoning_baselines/qwen25_qserve_l0.csv
"""
import argparse
import csv
import json
import os
import time

import torch

from bench.accuracy_kl import CONFIGS, make_cache_cls
from bench.reasoning_eval import PROMPT, last_boxed, norm, run_config

GROUP = 128   # KIVI: K group along tokens = residual length
VGROUP = 32   # KIVI: V group along dims


def q_asym(x, dim):
    """Asymmetric INT4 round trip along `dim` (scale and zero point in FP16, as KIVI / QServe store them)."""
    xf = x.float()
    mn, mx = xf.amin(dim, keepdim=True), xf.amax(dim, keepdim=True)
    s = ((mx - mn) / 15).clamp_min(1e-6).half().float()
    z = mn.half().float()
    return (((xf - z) / s).round().clamp(0, 15) * s + z).to(x.dtype)


def kivi_k(k):
    """(1, H, n, D), n a multiple of GROUP -> per-channel INT4 over each 128-token group."""
    _, H, n, D = k.shape
    return q_asym(k.reshape(1, H, n // GROUP, GROUP, D), 3).reshape(1, H, n, D)


def kivi_v(v):
    _, H, n, D = v.shape
    return q_asym(v.reshape(1, H, n, D // VGROUP, VGROUP), -1).reshape(1, H, n, D)


def smooth_lambda(k):
    """(1, H, n, D) post-RoPE K of one row -> (1, H, 1, D) lambda = sqrt(max |K|), tied across RoPE pairs."""
    m = k.float().abs().amax(2, keepdim=True)
    h = m.shape[-1] // 2
    t = torch.maximum(m[..., :h], m[..., h:])
    return torch.cat([t, t], -1).clamp_min(1e-4).sqrt()


def make_cache(Base):
    class BaselineCache(Base):
        def __init__(self, kind, pads, skip):
            super().__init__(None, None, 0)
            self.kind, self.pads, self.skip_l = kind, pads, set(skip)
            self.armed = False
            self.lam = {}

        def update(self, key_states, value_states, layer_idx, *args, **kwargs):
            if not self.armed or layer_idx in self.skip_l:
                return super().update(key_states, value_states, layer_idx, *args, **kwargs)
            if self.kind == "qserve":
                lam = self.lam[layer_idx]
                kq = (q_asym(key_states.float() / lam, -1).float() * lam).to(key_states.dtype)
                return super().update(kq, q_asym(value_states, -1), layer_idx, *args, **kwargs)
            out = super().update(key_states, value_states, layer_idx, *args, **kwargs)  # kivi: raw, then groups
            lay = self.layers[layer_idx]
            L = lay.keys.shape[2]
            qk, qv = self.kind in ("kivi", "kivi_k"), self.kind in ("kivi", "kivi_v")
            for r, p in enumerate(self.pads):
                n = L - p
                if n > 0 and n % GROUP == 0:
                    if qk:
                        lay.keys[r:r + 1, :, L - GROUP:L] = kivi_k(lay.keys[r:r + 1, :, L - GROUP:L])
                    if qv:
                        lay.values[r:r + 1, :, L - GROUP:L] = kivi_v(lay.values[r:r + 1, :, L - GROUP:L])
            return out

        def arm(self):
            """Quantize the prefilled cache per row over its real tokens, then quantize on every write."""
            for li, lay in enumerate(self.layers):
                if li in self.skip_l:
                    continue
                lams = []
                for r, p in enumerate(self.pads):
                    k, v = lay.keys[r:r + 1, :, p:], lay.values[r:r + 1, :, p:]
                    if self.kind == "qserve":
                        lam = smooth_lambda(k)
                        lams.append(lam)
                        lay.keys[r:r + 1, :, p:] = (q_asym(k.float() / lam, -1).float() * lam).to(k.dtype)
                        lay.values[r:r + 1, :, p:] = q_asym(v, -1)
                    else:
                        full = (k.shape[2] // GROUP) * GROUP
                        if full and self.kind in ("kivi", "kivi_k"):
                            lay.keys[r:r + 1, :, p:p + full] = kivi_k(k[:, :, :full])
                        if full and self.kind in ("kivi", "kivi_v"):
                            lay.values[r:r + 1, :, p:p + full] = kivi_v(v[:, :, :full])
                if self.kind == "qserve":
                    self.lam[li] = torch.cat(lams, 0)
            self.armed = True

    return BaselineCache


def run_baseline(model, tok, problems, kind, bs, new, skip, Cache):
    outs = []
    for i0 in range(0, len(problems), bs):
        chunk = problems[i0:i0 + bs]
        texts = [tok.apply_chat_template([{"role": "user", "content": PROMPT.format(problem=p["problem"])}],
                                         tokenize=False, add_generation_prompt=True) for p in chunk]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        ids, am = enc.input_ids, enc.attention_mask
        pads = (am == 0).sum(-1).tolist()
        with torch.no_grad():
            cache = Cache(kind, pads, skip)
            pos = (am.cumsum(-1) - 1).clamp(min=0)
            out = model(ids, attention_mask=am, position_ids=pos, use_cache=True, past_key_values=cache,
                        logits_to_keep=1)
            cache.arm()
            nxt = out.logits[:, -1].argmax(-1, keepdim=True)
            gen = [nxt]
            done = nxt[:, 0] == tok.eos_token_id
            cur = pos[:, -1:] + 1
            for _ in range(new - 1):
                am = torch.cat([am, torch.ones_like(nxt)], -1)
                out = model(nxt, attention_mask=am, position_ids=cur, use_cache=True, past_key_values=cache)
                nxt = out.logits[:, -1].argmax(-1, keepdim=True)
                nxt = torch.where(done[:, None], torch.full_like(nxt, tok.eos_token_id), nxt)
                gen.append(nxt)
                done |= nxt[:, 0] == tok.eos_token_id
                cur = cur + 1
                if bool(done.all()):
                    break
            g = torch.cat(gen, -1).tolist()
        for row in g:
            n = row.index(tok.eos_token_id) if tok.eos_token_id in row else len(row)
            outs.append((tok.decode(row[:n], skip_special_tokens=True), n, n < len(row)))
        del cache, out
        torch.cuda.empty_cache()
    return outs


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from huggingface_hub import snapshot_download
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--configs", default="bf16")
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--start", type=int, default=0, help="11-28: first problem index (collapsed configs run to the token cap; split them into jobs < 1 h)")
    p.add_argument("--bs", type=int, default=64)
    p.add_argument("--new", type=int, default=4096)
    p.add_argument("--skip-layers", default="")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    skip = tuple(int(x) for x in a.skip_layers.split(",") if x)
    commit = os.environ.get("KV4_COMMIT", "unset")
    tok = AutoTokenizer.from_pretrained(a.model, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda").eval()
    root = snapshot_download("HuggingFaceH4/MATH-500", repo_type="dataset")
    with open(os.path.join(root, "test.jsonl")) as f:
        problems = [json.loads(line) for line in f if line.strip()][a.start: a.start + a.n]
    Base = make_cache_cls()
    Cache = make_cache(Base)
    print(f"{a.model} MATH-500 first {len(problems)}, greedy, max {a.new}, skip {skip}, commit {commit}, "
          f"{torch.cuda.get_device_name()}", flush=True)
    rows, t0 = [], time.time()
    for spec in a.configs.split(","):
        name, _, sk = spec.partition(":")
        if name in ("qserve", "kivi", "kivi_k", "kivi_v"):  # kivi_k / kivi_v: KIVI on K only / V only (11-28)
            kf = vf = name
            outs = run_baseline(model, tok, problems, name, a.bs, a.new, skip, Cache)
            sink = 0
        else:
            sink = int(sk or 0)
            kf, vf = CONFIGS[name]
            outs = run_config(model, tok, problems, kf, vf, sink, a.bs, a.new, Base, skip)
        right = 0
        for prob, (text, n, finished) in zip(problems, outs):
            pred = last_boxed(text)
            ok = pred is not None and norm(pred) == norm(prob["answer"])
            right += ok
            rows.append(dict(model=a.model, config=spec + (f"@{a.skip_layers}" if skip else ""), k_fmt=kf or "bf16",
                             v_fmt=vf or "bf16", sink=sink, id=prob["unique_id"], level=prob["level"],
                             answer=prob["answer"], pred=pred or "", correct=int(ok), gen_tokens=n,
                             finished=int(finished), commit=commit, text=text))
        fin = sum(o[2] for o in outs)
        print(f"RESULT {spec}{'@' + a.skip_layers if skip else ''}: {right}/{len(problems)} = {right / len(problems):.1%}"
              f" correct, finished {fin}, mean {sum(o[1] for o in outs) / len(outs):.0f} tokens "
              f"({time.time() - t0:.0f} s)", flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("saved", a.out)


if __name__ == "__main__":
    main()

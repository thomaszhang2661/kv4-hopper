"""11-28 (mock TMLR review item 5): a layer-0 metric that should separate the Qwen2-family models whose FP8 KV collapses
from those that do not. Layer 0's input is the token embedding, so its K, V and Q follow from the weights and the token
ids alone: RMSNorm(embedding) -> q/k/v projections (+ bias) -> RoPE. Only the embedding and layer-0 tensors are read
(the shards that hold them are downloaded if not cached); no forward pass through the model, CPU only, FP32.

Per model (4,096 wikitext-2 test tokens, as bench/kv_stats.py) and kv head:
  mean_share_k / mean_share_v  ||mean over tokens||^2 / mean over tokens of ||x||^2 (post-RoPE K; V has no RoPE)
  snr_db_amax / snr_db_s1      layer-0 attention-score SNR under FP8 E4M3 K: for 512 query positions i in the second
                               half of the window and keys j <= i, signal = variance over j of q_i . k_j, noise = mean
                               over j of (q_i . (Q(k_j) - k_j))^2; median over i and over the kv head's query heads.
                               amax: one scale per tensor = amax / 448 over the layer's K (as kv4_hopper.formats "fp8", the
                               offline KL runs); s1: scale 1.0 (vLLM's default without checkpoint scales).
The score constant q_i . mean(k) cancels in softmax, so the signal is the token-dependent part only; the noise is set by
the full |k|, which a large mean inflates. A collapse label is attached from earlier measurements (see LABELS).

    python bench/layer0_metric.py --out results/layer0_metric.csv
"""
import argparse
import csv
import json
import math
import os

import torch

# label, source (plan / paper). "collapse": FP8 KV in all layers collapses the model and layer 0 in BF16 restores it.
LABELS = {
    "Qwen/Qwen2.5-1.5B": ("collapse", "offline KL 2.21, ppl 8.68 -> 77.3; fp8@0 0.0066 (results/acc_kl_layer0_qwen2_5-1_5b.csv)"),
    "Qwen/Qwen2.5-7B": ("collapse", "offline KL 2.53, ppl 6.31 -> 78.2 (results/acc_kl_layer0_qwen2_5-7b.csv)"),
    "Qwen/Qwen2.5-7B-Instruct": ("collapse", "vLLM MATH-500 (App. B)"),
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B": ("collapse", "vLLM MATH-500 (App. B)"),
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B": ("collapse", "offline and vLLM MATH-500, FP8 0.5% (App. B)"),
    "Qwen/Qwen2.5-14B": ("no collapse", "offline KL 0.0148, fp8@0 0.0142 (results/acc_kl_layer0_qwen2_5-14b.csv)"),
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B": ("no collapse", "vLLM MATH-500 70.0 BF16 / 73.0 FP8 (App. B)"),
    "meta-llama/Llama-3.1-8B": ("no collapse", "offline KL 0.0044 (results/acc_kl_layer0_llama-3_1-8b.csv)"),
    "deepseek-ai/DeepSeek-R1-Distill-Llama-8B": ("no collapse", "vLLM MATH-500 68.4 BF16 / 67.0 FP8 (App. B)"),
    "Qwen/Qwen2.5-14B-Instruct": ("no collapse (external)", "KVTuner reports Qwen2.5-14B / 32B unaffected"),
    "Qwen/Qwen2.5-32B-Instruct": ("no collapse (external)", "KVTuner reports Qwen2.5-14B / 32B unaffected"),
    "Qwen/Qwen2.5-1.5B-Instruct": ("unlabelled", ""),
    "Qwen/Qwen2-7B-Instruct": ("unlabelled", ""),
    # 11-28: k_norm model, label from llama.cpp (kv-silent-failures 10-model table; vLLM #63081 comment)
    "Qwen/Qwen3-8B": ("no collapse (llama.cpp)", "llama.cpp f8_e4m3 K, MATH-500 first 200: 62.0 / 60.0"),
}
E4M3_MAX = 448.0


def fetch(repo):
    """config, tokenizer and the layer-0 / embedding tensors of repo, reading only the shards that hold them."""
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open
    from transformers import AutoTokenizer
    def dl(f):  # cached copy first (gated repos need no token then), else download
        try:
            return hf_hub_download(repo, f, local_files_only=True)
        except Exception:  # noqa: BLE001
            return hf_hub_download(repo, f)

    cfg = json.load(open(dl("config.json")))
    names = ["model.embed_tokens.weight", "model.layers.0.input_layernorm.weight"] + [
        f"model.layers.0.self_attn.{p}_proj.{w}" for p in "qkv" for w in ("weight", "bias")] + [
        "model.layers.0.self_attn.q_norm.weight", "model.layers.0.self_attn.k_norm.weight"]  # Qwen3 (11-28)
    try:
        index = json.load(open(dl("model.safetensors.index.json")))["weight_map"]
    except Exception:  # noqa: BLE001  (single-file checkpoints)
        index = None
    files = {}
    for n in names:
        f = (index or {}).get(n, None if index else "model.safetensors")
        if f is not None:
            files.setdefault(f, []).append(n)
    t = {}
    for f, ns in files.items():
        with safe_open(dl(f), framework="pt") as h:
            keys = set(h.keys())
            for n in ns:
                if n in keys:
                    t[n] = h.get_tensor(n).float()
    try:  # online first: with only config.json cached, local_files_only can return an empty tokenizer (11-28)
        tk = AutoTokenizer.from_pretrained(repo)
    except Exception:  # noqa: BLE001  (gated repo without a token: use the cached files)
        tk = AutoTokenizer.from_pretrained(repo, local_files_only=True)
    return cfg, tk, t


def inv_freq(cfg, d):
    rp = cfg.get("rope_parameters") or {}
    theta = cfg.get("rope_theta", rp.get("rope_theta", 10000.0))
    inv = 1.0 / theta ** (torch.arange(0, d, 2, dtype=torch.float64) / d)
    rs = cfg.get("rope_scaling") or (rp if rp.get("rope_type") not in (None, "default") else None)
    if rs and rs.get("rope_type", rs.get("type")) == "llama3":
        f, lo, hi, orig = rs["factor"], rs["low_freq_factor"], rs["high_freq_factor"], rs["original_max_position_embeddings"]
        wl = 2 * math.pi / inv
        il = torch.where(wl > orig / lo, inv / f, inv)
        sm = (orig / wl - lo) / (hi - lo)
        smoothed = (1 - sm) * il / f + sm * il
        med = ~(wl < orig / hi) & ~(wl > orig / lo)
        inv = torch.where(med, smoothed, il)
    elif rs:
        raise SystemExit(f"rope scaling {rs} not handled")
    return inv.float(), theta


def rope(x, inv):
    """x (H, T, d), rotate-half convention (Qwen2 / Llama in transformers)."""
    T = x.shape[1]
    fr = torch.outer(torch.arange(T, dtype=torch.float32), inv)
    emb = torch.cat([fr, fr], -1)
    c, s = emb.cos(), emb.sin()
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return x * c + torch.cat([-x2, x1], -1) * s


def fp8(x, scale):
    return (x / scale).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn).float() * scale


def main():
    from datasets import load_dataset
    p = argparse.ArgumentParser()
    p.add_argument("--models", default=",".join(LABELS))
    p.add_argument("--ctx", type=int, default=4096)
    p.add_argument("--nq", type=int, default=512)
    p.add_argument("--out", default="results/layer0_metric.csv")
    a = p.parse_args()
    torch.manual_seed(0)
    text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
    rows = []
    for repo in a.models.split(","):
        try:
            cfg, tok, t = fetch(repo)
        except Exception as ex:  # noqa: BLE001
            print(f"== {repo}: fetch failed: {type(ex).__name__}: {str(ex)[:200]}", flush=True)
            continue
        H, Hkv = cfg["num_attention_heads"], cfg["num_key_value_heads"]
        d = cfg.get("head_dim") or cfg["hidden_size"] // H
        inv, theta = inv_freq(cfg, d)
        ids = tok(text, return_tensors="pt").input_ids[0][: a.ctx]
        T = len(ids)
        if T < a.ctx:
            print(f"== {repo}: only {T} tokens (tokenizer problem), skipped", flush=True)
            continue
        print(f"   {repo}: T {T}, H {H}, Hkv {Hkv}, d {d}, tensors " + ", ".join(f"{n.split('.', 3)[-1]} {tuple(v.shape)}" for n, v in t.items()), flush=True)
        x = t["model.embed_tokens.weight"][ids]
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + cfg.get("rms_norm_eps", 1e-6))
        x = x * t["model.layers.0.input_layernorm.weight"]
        proj = {}
        for n, nh in (("q", H), ("k", Hkv), ("v", Hkv)):
            w = t[f"model.layers.0.self_attn.{n}_proj.weight"]
            b = t.get(f"model.layers.0.self_attn.{n}_proj.bias", torch.zeros(w.shape[0]))
            proj[n] = (x @ w.T + b).reshape(T, nh, d).transpose(0, 1)  # (heads, T, d)
            nw = t.get(f"model.layers.0.self_attn.{n}_norm.weight")  # 11-28: Qwen3 per-head RMSNorm before RoPE
            if nw is not None:
                z = proj[n]
                proj[n] = z * torch.rsqrt(z.pow(2).mean(-1, keepdim=True) + cfg.get("rms_norm_eps", 1e-6)) * nw
        q, k, v = rope(proj["q"], inv), rope(proj["k"], inv), proj["v"]
        has_bias = "model.layers.0.self_attn.k_proj.bias" in t
        has_knorm = "model.layers.0.self_attn.k_norm.weight" in t
        s_amax = max(k.abs().amax().item() / E4M3_MAX, 1e-12)
        kq = {"amax": fp8(k, s_amax), "s1": fp8(k, 1.0)}
        qi = torch.sort(torch.randperm(T - T // 2)[: a.nq] + T // 2).values
        G = H // Hkv
        for h in range(Hkv):
            ms = lambda z: (z.mean(0).pow(2).sum() / z.pow(2).sum(-1).mean()).item()
            row = dict(model=repo, label=LABELS.get(repo, ("unlabelled", ""))[0], theta=theta, heads=H, kv_heads=Hkv,
                       head_dim=d, k_bias=int(has_bias), k_norm=int(has_knorm), kv_head=h, mean_share_k=round(ms(k[h]), 4),
                       mean_share_v=round(ms(v[h]), 4), k_absmax=round(k[h].abs().max().item(), 2),
                       fp8_amax_scale=round(s_amax, 5))
            for key, kk in kq.items():
                e = kk[h] - k[h]
                snr = []
                for g in range(G):
                    qq = q[h * G + g, qi]                       # (nq, d)
                    sc, ns = qq @ k[h].T, qq @ e.T              # (nq, T)
                    mask = torch.arange(T)[None, :] <= qi[:, None]
                    n = mask.sum(1)
                    mu = (sc * mask).sum(1) / n
                    var = (((sc - mu[:, None]) ** 2) * mask).sum(1) / n
                    noise = ((ns ** 2) * mask).sum(1) / n
                    snr.append(10 * torch.log10(var / noise.clamp_min(1e-30)))
                row[f"snr_db_{key}"] = round(torch.cat(snr).median().item(), 2)
            rows.append(row)
        mk = [r for r in rows if r["model"] == repo]
        med = lambda c: sorted(r[c] for r in mk)[len(mk) // 2]
        print(f"== {repo} [{mk[0]['label']}] theta {theta:g} H {H}/{Hkv} bias {int(has_bias)}: mean share K median "
              f"{med('mean_share_k'):.3f} max {max(r['mean_share_k'] for r in mk):.3f}; V median {med('mean_share_v'):.3f}; "
              f"score SNR (amax) min {min(r['snr_db_amax'] for r in mk):.1f} dB median {med('snr_db_amax'):.1f}; "
              f"(scale 1) min {min(r['snr_db_s1'] for r in mk):.1f} median {med('snr_db_s1'):.1f}", flush=True)
        del t, proj, q, k, v, kq
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        with open(a.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()

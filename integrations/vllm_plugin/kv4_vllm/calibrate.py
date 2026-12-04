"""`kv4-calibrate` (pkg-0.1): per-layer calibration of the recipe for a new model. The statistics are those of
bench/calib_kv.py (the research script that made the paper's files; kept unchanged there for the queued jobs):

  mu_k           per-layer, per-KV-head K channel mean, post-RoPE (as the cache stores K, before the Hadamard
                 rotation), positions >= 4 (the 4 BF16 sink tokens excluded)
  ts_k, ts_v     NVFP4 tensor scales (FP32): amax over 16-value blocks / (6 * 448), times HEADROOM; ts_k after mean
                 removal and rotation, ts_k_nomean without the mean
  *_s            the same without the first 4 tokens (used when the sinks are kept in BF16, the default)

    pip install "kv4-hopper[calib]"
    kv4-calibrate --model meta-llama/Llama-3.1-8B --out llama.pt        # one GPU, a few minutes for 8B

Text: wikitext-2 (the paper's files used the test split; `--text wikitext_train` uses the train split).
"""
from __future__ import annotations

import argparse
import importlib.util
import os
from pathlib import Path

HEADROOM = 2.0
SINKS = 4


def block_amax(x, block=16):
    return x.reshape(*x.shape[:-1], -1, block).abs().amax(-1).amax().item()


def calibrate(model_id: str, text: str = "wikitext", prompts: int = 8, tokens: int = 2048, device: str = "cuda",
              dtype: str = "bfloat16", log=print) -> dict:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from datasets import load_dataset

    from kv4_hopper.formats import rotate

    tok = AutoTokenizer.from_pretrained(model_id)
    # device_map loads straight onto the GPU, but transformers needs `accelerate` for it (12-04 stranger test: 0.2.0's
    # [calib] extra lacked it, and kv4-calibrate failed at once). Without it: load on the CPU, then move.
    if importlib.util.find_spec("accelerate") is not None:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=getattr(torch, dtype), device_map=device)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=getattr(torch, dtype)).to(device)
    model = model.eval()
    split = {"wikitext": "test", "wikitext_train": "train"}[text]
    ids = tok("\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)["text"]),
              return_tensors="pt").input_ids[0]
    if len(ids) < prompts * tokens:
        raise SystemExit(f"kv4-calibrate: the text has {len(ids)} tokens, {prompts} x {tokens} needed")
    head_dim = getattr(model.config, "head_dim", None) or model.config.hidden_size // model.config.num_attention_heads
    if head_dim != 128:
        raise SystemExit(f"kv4-calibrate: head dimension {head_dim}; the kv4-hopper kernels need 128")
    n_layers = model.config.num_hidden_layers
    s_k, cnt, keep = [None] * n_layers, 0, []
    for i in range(prompts):  # pass 1: means (positions >= 4); keep the caches for pass 2
        x = ids[i * tokens: (i + 1) * tokens][None].to(device)
        if tok.bos_token_id is not None and x[0, 0] != tok.bos_token_id:
            x = torch.cat([torch.tensor([[tok.bos_token_id]], device=device), x[:, :-1]], 1)
        with torch.no_grad():
            cache = model(x, use_cache=True).past_key_values
        kv = []
        for li in range(n_layers):
            lay = cache.layers[li] if hasattr(cache, "layers") else None
            k, v = (lay.keys, lay.values) if lay is not None else cache[li]
            k, v = k[0].float(), v[0].float()            # (Hk, S, D)
            s = k[:, SINKS:].sum(1)
            s_k[li] = s if s_k[li] is None else s_k[li] + s
            kv.append((k.cpu(), v.cpu()))
        cnt += x.shape[1] - SINKS
        keep.append(kv)
    mu = [s / cnt for s in s_k]
    out = {"model": model_id, "text": text, "prompts": prompts, "tokens": tokens, "headroom": HEADROOM, "layers": []}
    c = HEADROOM / (6 * 448)
    for li in range(n_layers):
        ak = akn = av = aks = akns = avs = akr = avr = akrs = 0.0
        for kv in keep:
            k, v = kv[li][0].to(device), kv[li][1].to(device)
            kr, krn = rotate(k - mu[li][:, None], 128), rotate(k, 128)
            ak, akn, av = max(ak, block_amax(kr)), max(akn, block_amax(krn)), max(av, block_amax(v))
            aks, akns = max(aks, block_amax(kr[:, SINKS:])), max(akns, block_amax(krn[:, SINKS:]))
            avs = max(avs, block_amax(v[:, SINKS:]))
            akr, avr = max(akr, k.abs().amax().item()), max(avr, v.abs().amax().item())
            akrs = max(akrs, k[:, SINKS:].abs().amax().item())
        out["layers"].append({"mu_k": mu[li].cpu(), "ts_k": ak * c, "ts_k_nomean": akn * c, "ts_v": av * c,
                              "ts_k_s": aks * c, "ts_k_nomean_s": akns * c, "ts_v_s": avs * c,
                              "amax_k_raw": akr, "amax_v_raw": avr, "amax_k_raw_s": akrs})
        log(f"layer {li:2d}: |mu| {mu[li].norm(dim=-1).mean():8.3f}  amax K {ak:8.2f} (no mean {akn:8.2f})  V {av:8.2f}")
    return out


def main(argv=None):
    p = argparse.ArgumentParser(prog="kv4-calibrate", description=__doc__.split("\n\n")[0])
    p.add_argument("--model", required=True, help="Hugging Face model id or local directory (the one you serve)")
    p.add_argument("--out", required=True)
    p.add_argument("--text", default="wikitext", choices=["wikitext", "wikitext_train"])
    p.add_argument("--prompts", type=int, default=8)
    p.add_argument("--tokens", type=int, default=2048)
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    a = p.parse_args(argv)
    import torch
    out = calibrate(a.model, a.text, a.prompts, a.tokens, a.device, a.dtype)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, a.out)
    print(f"kv4-calibrate: saved {a.out} ({len(out['layers'])} layers). Serve with KV4_CALIB={os.path.abspath(a.out)}",
          flush=True)


if __name__ == "__main__":
    main()

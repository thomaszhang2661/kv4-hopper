"""GSM8K (test, 1319 problems) through SGLang's offline Engine, one KV config per call (12-16).

  python bench/sglang_gsm8k.py --config kv4|fp8|bf16 --model meta-llama/Llama-3.1-8B --out results/sglang_kv4/x.json

8-shot chain of thought (the first 8 train problems, "Question: ... Answer: <solution> #### <n>"), greedy, 384 new
tokens, stop at the next "Question:". Score: the number after "####", else the last number in the answer. Same engine
settings for every config (page 64, CUDA graphs to bs 128); only the KV cache and attention backend differ:
kv4 = --kv-cache-dtype kv4_nvfp4 --attention-backend kv4 (integrations/sglang_plugin), fp8 = fp8_e4m3 on FA3,
bf16 = FA3. Writes per-problem correctness so configs can be compared paired (bench/sglang_gsm8k_compare.py).
"""
import argparse
import glob
import json
import os
import re
import time

NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def load_split(split):
    try:
        from datasets import load_dataset
        return list(load_dataset("openai/gsm8k", "main", split=split))
    except Exception:
        import pyarrow.parquet as pq
        root = os.path.join(os.environ.get("HF_HOME", ""), "hub", "datasets--openai--gsm8k", "snapshots")
        files = sorted(glob.glob(os.path.join(root, "*", "main", f"{split}-*.parquet")))
        assert files, f"gsm8k {split} parquet not found under {root}"
        return [r for f in files for r in pq.read_table(f).to_pylist()]


def number(s):
    marked = "####" in s
    if marked:
        s = s.split("####", 1)[1]
    m = NUM.findall(s)
    if not m:
        return None
    try:  # the first number after "####", else the last number of the answer
        return float(m[0 if marked else -1].replace(",", "").rstrip("."))
    except ValueError:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", choices=["kv4", "kv4a", "kv4b", "kv4m", "kv4c", "kv4rc", "nvfp4", "nvfp4rot", "fp8", "bf16"], required=True)
    ap.add_argument("--model", default="meta-llama/Llama-3.1-8B")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--mem", type=float, default=0.80)
    a = ap.parse_args()

    train, test = load_split("train"), load_split("test")
    if a.limit:
        test = test[: a.limit]
    shots = "".join(f"Question: {r['question']}\nAnswer: {r['answer']}\n\n" for r in train[:8])
    prompts = [shots + f"Question: {r['question']}\nAnswer:" for r in test]
    gold = [number(r["answer"]) for r in test]

    # 12-17 upstream versions, no calibration file, global scale 1.0 as in-tree nvfp4 without checkpoint scales:
    # kv4a = plain NVFP4 K (version A), kv4b = Hadamard-rotated K (version B). Set before the engine spawns its workers.
    if a.config in ("kv4a", "kv4b"):
        os.environ.update(KV4_ROT="1" if a.config == "kv4b" else "0", KV4_TS=os.environ.get("KV4_TS_AB", "1.0"),
                          KV4_KMEAN="0")
    # 12-17 ablation with calibration (KV4_CALIB): kv4m = K mean only, kv4c = calibrated scale only, kv4rc = rotation +
    # calibrated scale (kv4 = rotation + calibrated scale + K mean)
    abl = {"kv4m": ("0", "1"), "kv4c": ("0", "0"), "kv4rc": ("1", "0")}
    if a.config in abl:
        os.environ.update(KV4_ROT=abl[a.config][0], KV4_KMEAN=abl[a.config][1])
        os.environ.pop("KV4_TS", None)
    # 12-17 in-tree SGLang port (branch sm90-nvfp4-kv): nvfp4 = version A, nvfp4rot = version B (rotated K).
    if a.config == "nvfp4rot":
        os.environ["SGLANG_SM90_NVFP4_ROTATE_K"] = "1"
    import sglang as sgl
    kw = dict(model_path=a.model, page_size=64, mem_fraction_static=a.mem, cuda_graph_max_bs_decode=128,
              disable_prefill_cuda_graph=True, log_level="warning", random_seed=0)
    if a.config.startswith("kv4"):
        kw.update(kv_cache_dtype="kv4_nvfp4", attention_backend="kv4")
    elif a.config.startswith("nvfp4"):
        kw.update(kv_cache_dtype="nvfp4")
    elif a.config == "fp8":
        kw.update(kv_cache_dtype="fp8_e4m3", attention_backend="fa3")
    else:
        kw.update(attention_backend="fa3")
    eng = sgl.Engine(**kw)
    t = time.time()
    outs = eng.generate(prompts, {"temperature": 0.0, "max_new_tokens": 384, "stop": ["\nQuestion:", "\n\nQuestion"]})
    secs = time.time() - t
    eng.shutdown()
    preds = [number(o["text"]) for o in outs]
    ok = [p is not None and g is not None and abs(p - g) < 1e-6 for p, g in zip(preds, gold)]
    acc = sum(ok) / len(ok)
    print(f"RESULT gsm8k {a.config} acc {acc:.4f} ({sum(ok)}/{len(ok)}) {secs:.0f} s", flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump({"config": a.config, "model": a.model, "engine_kwargs": kw, "acc": acc, "n": len(ok), "secs": secs,
                   "env": {k: v for k, v in os.environ.items() if k.startswith("KV4_")}, "correct": ok,
                   "texts": [o["text"] for o in outs]}, f)


if __name__ == "__main__":
    main()

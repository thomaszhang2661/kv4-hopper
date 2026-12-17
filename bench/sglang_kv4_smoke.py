"""SGLang kv4 plugin smoke test (12-16): one config per call, offline sglang.Engine.

  python bench/sglang_kv4_smoke.py --config kv4|bf16 --model meta-llama/Llama-3.1-8B --out results/sglang_kv4/x.json

kv4:  --kv-cache-dtype kv4_nvfp4 --attention-backend kv4 --page-size 64 (integrations/sglang_plugin; KV4_CALIB set)
bf16: --attention-backend fa3 --page-size 64 (same chunked prefill, CUDA-graph and memory settings)

T1 8 short prompts, greedy 48 tokens. T2 a ~6K-token needle prompt with --chunked-prefill-size 2048 (chunked prefill:
the later chunks read the cached prefix). T3 the same prompt again (radix-cache prefix hit). T4 32 prompts x 128 tokens
in one batch (decode through CUDA graphs). Writes texts, cached-token counts, timings and max_total_num_tokens.
"""
import argparse
import json
import os
import time

SHORT = [
    "The capital of France is",
    "The chemical symbol for gold is",
    "Water boils at a temperature of",
    "The largest planet in our solar system is",
    "In 1969, the first person to walk on the Moon was",
    "The square root of 144 is",
    "Photosynthesis converts sunlight, water and carbon dioxide into",
    "The author of the play Romeo and Juliet is",
]
FILLER = ("The committee met on a quiet Tuesday to review the quarterly maintenance schedule for the river "
          "locks, the pumping stations and the old warehouse district. ")
NEEDLE = "Remember this: the secret number is 7481. "


def needle_prompt(n_filler=110):
    body = FILLER * 5 + NEEDLE + FILLER * n_filler
    return body + "\nQuestion: What is the secret number mentioned above?\nAnswer: The secret number is"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", choices=["kv4", "bf16"], required=True)
    ap.add_argument("--model", default="meta-llama/Llama-3.1-8B")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mem", type=float, default=0.80)
    a = ap.parse_args()

    import sglang as sgl
    kw = dict(model_path=a.model, page_size=64, chunked_prefill_size=2048, mem_fraction_static=a.mem,
              cuda_graph_max_bs_decode=32, disable_prefill_cuda_graph=True, log_level="info", random_seed=0)
    if a.config == "kv4":
        kw.update(kv_cache_dtype="kv4_nvfp4", attention_backend="kv4")
    else:
        kw.update(attention_backend="fa3")
    res = {"config": a.config, "model": a.model, "engine_kwargs": kw,
           "env": {k: v for k, v in os.environ.items() if k.startswith("KV4_")}}
    t = time.time()
    eng = sgl.Engine(**kw)
    res["startup_s"] = round(time.time() - t, 1)
    info = eng.get_server_info()
    res["max_total_num_tokens"] = info.get("max_total_num_tokens")
    print("RESULT max_total_num_tokens", a.config, res["max_total_num_tokens"], flush=True)

    greedy = {"temperature": 0.0, "max_new_tokens": 48}
    out = eng.generate(SHORT, greedy)
    res["T1"] = [o["text"] for o in out]

    p = needle_prompt()
    for tag in ("T2", "T3"):
        t = time.time()
        o = eng.generate(p, {"temperature": 0.0, "max_new_tokens": 8})
        mi = o["meta_info"]
        res[tag] = {"text": o["text"], "prompt_tokens": mi.get("prompt_tokens"),
                    "cached_tokens": mi.get("cached_tokens"), "s": round(time.time() - t, 2),
                    "found": "7481" in o["text"]}
        print("RESULT", tag, a.config, json.dumps(res[tag]), flush=True)

    batch = [SHORT[i % len(SHORT)] + " " + "Explain in detail." * (1 + i % 3) for i in range(32)]
    t = time.time()
    out = eng.generate(batch, {"temperature": 0.0, "max_new_tokens": 128, "ignore_eos": True})
    res["T4_s"] = round(time.time() - t, 2)
    res["T4"] = [o["text"] for o in out]
    res["T4_distinct_ratio"] = [round(len(set(x.split())) / max(1, len(x.split())), 3) for x in res["T4"]]
    print("RESULT T4", a.config, res["T4_s"], "s; min distinct-word ratio", min(res["T4_distinct_ratio"]), flush=True)
    eng.shutdown()

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print("RESULT done", a.out, flush=True)


if __name__ == "__main__":
    main()

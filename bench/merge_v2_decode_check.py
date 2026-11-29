"""11-22: does KV4_MERGE=v2 change what the model generates? (docs/smallbatch_merge_log.md, default switch)

The wikitext perplexity of bench/vllm_prompt_ppl.py comes from prompt logprobs, i.e. prefill only: the decode kernel and
the sink merge never run there. This check runs the decode path: the recipe (real BF16 sinks captured in prefill, no
timing mode), greedy, 128 new tokens with the chosen token's logprob, on wikitext windows:
  B = 1: 8 windows of 16K tokens, one request at a time (the B = 1 split rule: 16 or 33 splits)
  B = 8: 16 windows of 4K tokens in two batches of 8 (4 splits with 8 kv heads, 8 with 4)
Configs (one engine each, in a child process):
  old16     KV4_MERGE=v1, 16 splits at B = 1 (the plugin before this change)
  oldsplit  control: KV4_MERGE=v1 with other split counts (KV4_MAX_SPLITS=64 KV4_SPLIT_CTAS=528: 64 splits at B = 1,
            8 at B = 8 with 8 kv heads, 16 with 4), i.e. an equally valid fp32 summation order in the decode kernel;
            what any such numerical perturbation does to greedy outputs and logprobs in bf16
  v2_16     KV4_MERGE=v2, 16 splits at B = 1 (only the merge differs from old16)
  v2_33     KV4_MERGE=v2, KV4_MAX_SPLITS_B1=33 (the proposed default)
(11-22, first run 12073148: the control there was KV4_MERGE=v1 KV4_MAX_SPLITS_B1=33, which the B = 1 cap ignores under
v1, so it equalled old16 exactly and was no control.)
Per pair: tokens identical up to the first divergence, and on that common prefix the mean and max |logprob difference|
of the chosen tokens. v2_16 and v2_33 pass if, against old16, their mean |dlogprob| is <= max(2 x the control's
(oldsplit vs old16), 0.005) in both parts.

    KV4_CALIB=results/calib/<model>.pt python bench/merge_v2_decode_check.py --model meta-llama/Llama-3.1-8B
"""
import argparse
import json
import os
import statistics
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
RECIPE = {"KV4_VLLM": "1", "KV4_FORMAT": "nvfp4", "KV4_KMEAN": "1", "KV4_SINKS": "1", "KV4_BOUNDARY": "0"}
CONFIGS = {"old16": {"KV4_MERGE": "v1", "KV4_MAX_SPLITS_B1": "16"},
           "oldsplit": {"KV4_MERGE": "v1", "KV4_MAX_SPLITS": "64", "KV4_SPLIT_CTAS": "528"},
           "v2_16": {"KV4_MERGE": "v2", "KV4_MAX_SPLITS_B1": "16"},
           "v2_33": {"KV4_MERGE": "v2", "KV4_MAX_SPLITS_B1": "33"}}
NEW = 128


def child(a):
    from vllm import LLM, SamplingParams
    import vllm_prompt_ppl as vp
    llm = LLM(a.model, kv_cache_dtype="ultraquant_4bit", block_size=64, max_model_len=16384 + NEW + 16,
              gpu_memory_utilization=0.85, enable_prefix_caching=False)
    ids = llm.get_tokenizer()(vp.wikitext()).input_ids
    sp = SamplingParams(max_tokens=NEW, temperature=0.0, logprobs=0, ignore_eos=True)
    res = {}
    long_w = [ids[i * 16384: (i + 1) * 16384] for i in range(8)]
    res["b1"] = []
    for w in long_w:  # one request at a time: every decode step at B = 1
        o = llm.generate([{"prompt_token_ids": w}], sp, use_tqdm=False)[0].outputs[0]
        res["b1"].append([o.token_ids, [lp[t].logprob for t, lp in zip(o.token_ids, o.logprobs)]])
    off = 8 * 16384
    res["b8"] = []
    for k in range(2):  # two batches of 8
        short_w = [ids[off + (8 * k + i) * 4096: off + (8 * k + i + 1) * 4096] for i in range(8)]
        assert len(short_w[-1]) == 4096, "not enough text"
        outs = llm.generate([{"prompt_token_ids": w} for w in short_w], sp, use_tqdm=False)
        res["b8"] += [[o.outputs[0].token_ids,
                       [lp[t].logprob for t, lp in zip(o.outputs[0].token_ids, o.outputs[0].logprobs)]] for o in outs]
    with open(a.child_out, "w") as f:
        json.dump(res, f)
    print(f"CHILD {a.child} done", flush=True)


def compare(x, y):
    """per sequence: first divergence, mean / max |dlogprob| on the common prefix"""
    firsts, means, maxs = [], [], []
    for (tx, lx), (ty, ly) in zip(x, y):
        n = next((i for i, (u, v) in enumerate(zip(tx, ty)) if u != v), len(tx))
        d = [abs(u - v) for u, v in zip(lx[:n + 1], ly[:n + 1])]  # the divergence step's own logprobs still compare
        firsts.append(n)
        means.append(statistics.mean(d) if d else 0.0)
        maxs.append(max(d) if d else 0.0)
    return firsts, statistics.mean(means), max(maxs)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="meta-llama/Llama-3.1-8B")
    p.add_argument("--configs", default="old16,oldsplit,v2_16,v2_33")
    p.add_argument("--out", default="results/merge_v2")
    p.add_argument("--child", default="")
    p.add_argument("--child-out", default="")
    a = p.parse_args()
    if a.child:
        return child(a)
    os.makedirs(a.out, exist_ok=True)
    tag = os.environ.get("SLURM_JOB_ID", "local")
    name = os.path.basename(a.model)
    res = {}
    for c in a.configs.split(","):
        env = {k: v for k, v in os.environ.items() if not k.startswith("KV4_") or k in ("KV4_COMMIT", "KV4_CALIB")}
        env.update(RECIPE)
        env.update(CONFIGS[c])
        path = os.path.join(a.out, f"decode_{name}_{c}_{tag}.json")
        r = subprocess.run([sys.executable, __file__, "--model", a.model, "--child", c, "--child-out", path], env=env)
        if r.returncode != 0 or not os.path.exists(path):
            print(f"FAIL decode {name} {c}: child exit {r.returncode}", flush=True)
            sys.exit(1)
        with open(path) as f:
            res[c] = json.load(f)
    rows, ok = [], True
    for part in ("b1", "b8"):
        ctl = compare(res["oldsplit"][part], res["old16"][part])
        for x, y in (("oldsplit", "old16"), ("v2_16", "old16"), ("v2_33", "old16"), ("v2_33", "oldsplit")):
            if x not in res or y not in res:
                continue
            firsts, mean_d, max_d = compare(res[x][part], res[y][part])
            same = sum(f == NEW for f in firsts)
            rows.append(dict(model=name, part=part, a=x, b=y, identical_seqs=f"{same}/{len(firsts)}",
                             first_divergence=" ".join(map(str, firsts)), mean_abs_dlogprob=f"{mean_d:.5f}",
                             max_abs_dlogprob=f"{max_d:.5f}"))
            print(f"DECODE {name} {part} {x} vs {y}: {same}/{len(firsts)} identical, first divergence {firsts}; "
                  f"|dlogprob| on common prefix mean {mean_d:.5f} max {max_d:.5f}", flush=True)
        for c in res:  # greedy self-NLL over all generated tokens (report only)
            lps = [x for _, lp in res[c][part] for x in lp]
            print(f"NLL {name} {part} {c}: mean -logprob of the generated tokens {-statistics.mean(lps):.5f}", flush=True)
        lim = max(2 * ctl[1], 0.005)
        for v in ("v2_16", "v2_33"):
            if v not in res:
                continue
            _, v_mean, _ = compare(res[v][part], res["old16"][part])
            good = v_mean <= lim
            ok &= good
            print(f"{'PASS' if good else 'FAIL'} decode {name} {part}: {v} vs old16 mean |dlogprob| {v_mean:.5f} "
                  f"(limit {lim:.5f} = max(2 x control {ctl[1]:.5f}, 0.005))", flush=True)
    import csv
    with open(os.path.join(a.out, f"decode_compare_{name}_{tag}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

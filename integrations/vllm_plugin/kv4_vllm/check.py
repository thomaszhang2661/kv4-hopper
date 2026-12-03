"""`python -m kv4_vllm.check --model <id>` (pkg-0.1): does the plugin work on this setup?

The user-facing form of bench/plugin_cached_kv_check.py. Four needle prompts (a secret code early in a 1000-token
prompt, greedy, 8 new tokens) through the paths where 4-bit KV backends have lost cached KV (vLLM #46460 / #46461):

  prefix   prefix-cache hit: a cached 576-token prefix, then the full prompt batched with a longer fresh prompt
  chunked  chunked prefill (2048-token steps, no prefix caching): the prompt's continuation shares a step with a
           fresh, longer prompt
  control  the same prompt alone (in each mode)

Decode runs in vLLM's default CUDA-graph mode. Each mode runs once with a BF16 KV cache (`--kv-cache-dtype auto`)
and once with `ultraquant_4bit` (the plugin, with the configuration in your environment: the recipe by default).
Pass: every needle BF16 finds, the plugin also finds, in the control and the trigger. Exit status 0 on pass, 1 on a
failure (the failing case is printed). Needs one Hopper GPU with about 0.6 of its memory free; a few minutes for 8B.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

CHILD = r'''
import os, sys
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt
mode, model, dtype = sys.argv[1], sys.argv[2], sys.argv[3]
M, LF, LA, LB = 2048, 1500, 1000, 1300
CODES = ["4721", "8306", "5194", "2687"]


def build(tok, code):
    bos = [tok.bos_token_id] if tok.bos_token_id is not None else []
    head = tok.encode(f"Remember this: the secret code is {code}.", add_special_tokens=True)
    q = tok.encode(" Question: what is the secret code? Answer: the secret code is", add_special_tokens=False)
    fill = tok.encode(" ".join(f"Line {i}: the weather was mild and nothing else happened that day."
                               for i in range(200)), add_special_tokens=False)
    a = head + fill[:LA - len(head) - len(q)] + q
    other = tok.encode(" ".join(f"Entry {i}: an unrelated note about gardening, soil and rain." for i in range(400)),
                       add_special_tokens=False)
    f = bos + other[:LF - len(bos)]
    b = bos + other[LF:LF + LB - len(bos)]
    assert len(a) == LA and len(f) == LF and len(b) == LB, (len(a), len(f), len(b))
    return a, f, b


sp, one = SamplingParams(max_tokens=8, temperature=0), SamplingParams(max_tokens=1, temperature=0)
kw = dict(max_model_len=4096, gpu_memory_utilization=0.6, kv_cache_dtype=dtype, block_size=64)
if mode == "prefix":
    llm = LLM(model, enable_prefix_caching=True, **kw)
else:
    llm = LLM(model, enable_prefix_caching=False, enable_chunked_prefill=True, max_num_batched_tokens=M, **kw)
tok = llm.get_tokenizer()
res = []
for code in CODES:
    a, f, b = build(tok, code)
    llm.reset_prefix_cache()
    ctl = llm.generate([TokensPrompt(prompt_token_ids=a)], sp)[0].outputs[0].text
    llm.reset_prefix_cache()
    if mode == "prefix":
        llm.generate([TokensPrompt(prompt_token_ids=a[:576])], one)  # 9 blocks of 64: cached, A then hits them
        got = llm.generate([TokensPrompt(prompt_token_ids=a), TokensPrompt(prompt_token_ids=b)], sp)[0].outputs[0].text
    else:
        got = llm.generate([TokensPrompt(prompt_token_ids=x) for x in (f, a, b)], [one, sp, sp])[1].outputs[0].text
    res.append((code in ctl, code in got, got))
print("KV4CHECK " + repr(res), flush=True)
'''


def run(mode: str, model: str, dtype: str):
    """One engine per process. -> (list of (control found, trigger found, trigger text)) or None, log tail."""
    env = dict(os.environ)
    if dtype == "auto":
        env["KV4_VLLM"] = "0"  # the BF16 reference runs without the plugin
    p = subprocess.run([sys.executable, "-c", CHILD, mode, model, dtype], env=env, capture_output=True, text=True)
    out = p.stdout + p.stderr
    plugin = [x[x.index("kv4"):] for x in out.splitlines() if "kv4-hopper: ultraquant_4bit slots" in x
              or "kv4-hopper: calibration" in x or "kv4_vllm:" in x]
    line = [x for x in p.stdout.splitlines() if x.startswith("KV4CHECK ")]
    if p.returncode or not line:
        return None, plugin, "\n".join(out.splitlines()[-40:])
    import ast
    return ast.literal_eval(line[0][len("KV4CHECK "):]), plugin, ""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m kv4_vllm.check", description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--modes", nargs="+", default=["prefix", "chunked"], choices=["prefix", "chunked"])
    a = ap.parse_args(argv)
    ok = True
    for mode in a.modes:
        ref, _, tail = run(mode, a.model, "auto")
        if ref is None:
            print(f"[{mode}] BF16 reference run failed (not a plugin problem):\n{tail}", flush=True)
            return 1
        got, plugin, tail = run(mode, a.model, "ultraquant_4bit")
        for x in dict.fromkeys(plugin):
            print(f"[{mode}] {x}", flush=True)
        if got is None:
            print(f"[{mode}] FAIL: the ultraquant_4bit run did not finish:\n{tail}", flush=True)
            ok = False
            continue
        if not any("kv4-hopper: ultraquant_4bit slots" in x for x in plugin):
            print(f"[{mode}] FAIL: the kv4-hopper backend did not run (is the GPU sm_90 and KV4_VLLM unset?)",
                  flush=True)
            ok = False
        for i, ((rc, rt, _), (pc, pt, text)) in enumerate(zip(ref, got)):
            for what, r, g in (("control", rc, pc), ("trigger", rt, pt)):
                if r and not g:
                    ok = False
                    print(f"[{mode}] FAIL needle {i} {what}: BF16 found it, kv4-hopper did not (output {text!r})",
                          flush=True)
        n = len(got)
        print(f"[{mode}] BF16 control {sum(r[0] for r in ref)}/{n}, trigger {sum(r[1] for r in ref)}/{n}; "
              f"kv4-hopper control {sum(g[0] for g in got)}/{n}, trigger {sum(g[1] for g in got)}/{n}", flush=True)
    print("kv4_vllm.check:", "PASS" if ok else "FAIL", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

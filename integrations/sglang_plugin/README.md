# kv4-sglang: SGLang plugin for the kv4-hopper kernels (prototype, 12-16)

Runs SGLang with our NVFP4 KV cache on Hopper, where SGLang's own `--kv-cache-dtype nvfp4` is rejected
("requires Blackwell SM100 or SM120"):

```
pip install -e integrations/sglang_plugin     # or put a dist-info on PYTHONPATH, as slurm/sglang_kv4_smoke.sbatch does
KV4_CALIB=results/calib/Llama-3.1-8B.pt KV4_KMEAN=1 \
  sglang serve --model-path meta-llama/Llama-3.1-8B --kv-cache-dtype kv4_nvfp4 --attention-backend kv4 --page-size 64
```

A general plugin (`sglang.srt.plugins` entry point) on the stock CUDA platform: a registered KV-cache dtype, our MHA
pool (64-token pages in the write-time layout, 144 bytes per token and KV head), and an attention backend registered by
name (store, paged NVFP4 decode, FA3 prefill with dequantized prefixes). Design and the SGLang code each hook relies
on: `docs/sglang_plugin_design_12-16.md`. Written against SGLang d1598dfe2419 (12-15).

| Seam | Stock SGLang on Hopper | This plugin |
|---|---|---|
| store | (nvfp4 rejected) | `kv4_hopper/cuda/store_fp4.cu` into our pages |
| decode | (nvfp4 rejected) | `decode_fp4_paged` (wgmma, TMA) + merge, CUDA graphs |
| first-chunk prefill | | FA3 varlen on fresh BF16 K/V |
| prefill with a cached prefix | | CUDA dequant of our pages + FA3 varlen |

Limits: SM90, head_dim 128, 1-8 query heads per KV head, `--page-size 64`, tensor parallel 1, no sliding window,
no speculative decoding, no PD disaggregation / hierarchical cache / LMCache. Format: NVFP4 + Hadamard K (+ K mean
with `KV4_KMEAN=1`); the BF16 sinks and BF16 layer 0 of the vLLM plugin's recipe are not wired yet.
`KV4_SGLANG=0` disables the plugin.

# kv4-hopper

**Fast 4-bit KV-cache decoding for vLLM on Hopper GPUs (sm_90a; tested on H200).** Experimental (alpha).

Hopper has no FP4 tensor cores, so 4-bit KV caches on Hopper are decoded in software. The kernels currently used for
this are slow. On an H200, the FlashInfer kernel behind vLLM's NVFP4 KV cache reaches only 10-19% of memory bandwidth.
`kv4-hopper` is a vLLM plugin with a Hopper-native decode kernel. It works as follows:

- a TMA producer warp feeds two wgmma warpgroups;
- the cache is laid out at write time, so decoded values go from registers straight to the tensor cores;
- the matrix operands are swapped, so small query groups are not padded to 64 rows.

The method and all measurements are in the paper:
[arXiv:2611.30027](https://arxiv.org/abs/2611.30027).

## What was measured

All numbers below are on one H200 SXM with vLLM 0.33.0. Details, error bars and the exact jobs are in the paper and
the repository.

- **Kernel.** Measured at 11 batch / context shapes. At every one of them, decode attention is 1.10-1.48x faster than
  the faster of TensorRT-LLM's XQA and FlashAttention-4's native FP8 kernels.
- **Inside vLLM.** The comparison is against vLLM's FlashInfer FP8 KV path. On Llama-3.1-8B, a full decode step is
  1.12-1.64x faster at batch 8 and above, and on par at batch 1. The KV cache holds 1.63x as many tokens as FP8.
- **Task accuracy.** MATH-500 with repeated runs, against a BF16 KV cache, on five models: Qwen2.5-7B-Instruct,
  DeepSeek-R1-Distill-Qwen-7B, DeepSeek-R1-Distill-Llama-8B, Phi-4 and Qwen3-32B (thinking on). The 95% intervals
  exclude accuracy losses larger than about 3.5 points.
- **Perplexity only.** Llama-3.1-8B (the base model) and Qwen2.5-72B-Instruct (FP8-dynamic weights) were measured
  in vLLM for perplexity (within 0.15% of BF16 KV), not for task accuracy.
- **Where it does not help.** Batch-1 latency, and prefill-heavy request streams (long inputs, short outputs), which
  are level with FP8 or slightly worse.

Other models are untested. Run the check below before relying on the results.

<!-- serving-capacity numbers added after the paper's v2 Table 6 is final -->

## Requirements

- An NVIDIA Hopper GPU (sm_90a). The plugin has been tested on H200; H100 has the same architecture but has not been
  tested with the plugin yet. Other GPUs are not supported, and the plugin does not register on them.
- vLLM `>=0.33.0,<0.34` and its torch 2.14 (CUDA 13); Python 3.11-3.14 (prebuilt wheels for Linux x86_64, glibc 2.34
  or newer). Other versions are untested.
  The plugin builds on vLLM's UltraQuant backend, so other vLLM versions may break.
- An NVIDIA driver for CUDA 13 (580 or newer, or an older data-center driver with the CUDA 13 forward-compatibility
  package), as vLLM 0.33 itself needs.
- Tested on one GPU. Tensor parallelism > 1 is not tested.
- Model limits:
  - head dimension 128;
  - 1 to 8 query heads per KV head (measured: 4, 7 and 8; 7 is padded to 8);
  - no sliding-window attention;
  - no attention sinks in the model.

## Install

```bash
pip install vllm==0.33.0
pip install kv4-hopper
```

The plugin registers itself through vLLM's plugin entry point. Nothing needs to be imported.

The plugin itself is a wheel of about 3 MB. In an environment that already has vLLM 0.33.x, `pip install kv4-hopper`
adds only that. With any other vLLM version, pip replaces vLLM and its torch with the 0.33 versions (several GB),
so install it in a new virtual environment then.

The wheel contains prebuilt sm_90a kernels. You can also build from source instead; this needs nvcc 13.x (the CUDA version of vLLM 0.33's torch), and
the first use compiles the kernels in about 1-3 minutes per module:

```bash
pip install --no-binary kv4-hopper kv4-hopper
```

## Use

```bash
vllm serve meta-llama/Llama-3.1-8B --kv-cache-dtype ultraquant_4bit --block-size 64
```

**Why `ultraquant_4bit`.** vLLM has no option for this format, so the plugin takes over vLLM's existing 4-bit option,
`ultraquant_4bit`. It reuses that option's cache handling in vLLM but stores NVFP4 in its own page layout (144 bytes
per token and KV head for K and V together at head dimension 128). The log shows a line from `kv4_vllm` when the plugin is active. `KV4_VLLM=0` turns the
plugin off and gives vLLM's own `ultraquant_4bit` path.

**The default is the configuration measured in the paper:**

- NVFP4 values with a per-layer FP32 scale;
- Hadamard rotation and static mean removal for K;
- the first 4 tokens of each sequence kept in BF16;
- layer 0 kept in BF16.

**Calibration.** The recipe needs a small per-layer calibration file for each model. Files are bundled for the seven
models listed under "What was measured". The plugin picks the bundled file from the served model's name. Files for
all ten models of the paper are also on Hugging Face:
[ThomasZhangNEU/kv4-hopper-calib](https://huggingface.co/datasets/ThomasZhangNEU/kv4-hopper-calib) (pass one with
`KV4_CALIB=<path>`). For any other model, including the Instruct version of a bundled base model, create one first:

```bash
pip install "kv4-hopper[calib]"
kv4-calibrate --model <hf model id> --out my_model.pt     # one GPU, a few minutes for an 8B model
KV4_CALIB=my_model.pt vllm serve <hf model id> --kv-cache-dtype ultraquant_4bit --block-size 64
```

If no calibration file is found for the model, or the file does not match the model (layer count, KV-head count,
head dimension or model name), the plugin stops with an error. It never falls back to an untested setting.

## Check that it works on your setup

```bash
python -m kv4_vllm.check --model meta-llama/Llama-3.1-8B
```

This runs needle prompts through prefix-cache hits, chunked prefill and CUDA-graph decode, and compares the results
with a BF16 KV cache. A failure prints the case that failed.

## Compare against FP8 on your GPU

```bash
kv4-compare --model meta-llama/Llama-3.1-8B
```

This times one decode step with `vllm bench forward` (exact batches, CUDA graphs, dummy weights, no prefill mixed in)
for vLLM's FP8 KV cache on FlashInfer and for the plugin, at batch x context 1 x 16K, 8 x 16K, 32 x 16K and
16 x 64K (`--cases` takes others), and prints the median step times and the speed-ups. It also prints which decode
kernel FlashInfer used for FP8: vLLM uses TensorRT-LLM's XQA only if its network check to NVIDIA's artifact server
succeeds and otherwise falls back silently to a slower kernel; behind a proxy, set `VLLM_HAS_FLASHINFER_CUBIN=1`
for the XQA path. A few minutes on one Hopper GPU; on any other GPU it says so and exits.

What to expect: the gain is at batch 8 and above and grows with context (1.12-1.64x per step on Llama-3.1-8B in the
paper); at batch 1 the plugin is on par with FP8 (1.01-1.05x per step), because there the step is mostly the weight
read, so a 1 x 16K row near 1.0x is the expected result, not a failure.

## Reproduce the kernel table

```bash
kv4-bench                                   # the paper's timer (default)
kv4-bench --timing back-to-back             # calls replayed back to back
```

This times decode attention alone, at the paper's 11 batch x context shapes with Llama-3.1-8B heads (32 query, 8 KV,
head dimension 128), on random data:

- **kv4 nvfp4**: the plugin's paged NVFP4 decode plus the split merge, called as the plugin calls it inside vLLM
  (pages written by the plugin's own store). It reports the best split count per shape, as the paper does, and the
  split count the plugin's default rule picks.
- **XQA FP8**: TensorRT-LLM's XQA kernel through FlashInfer, the kernel vLLM uses for an FP8 KV cache on Hopper.
  It is shown twice: with FlashInfer's default `enable_pdl` and with `enable_pdl=False`.
- **FA2 FP8 and FA2 NVFP4**: FlashInfer's FA2 decode. FA2 NVFP4 is vLLM's NVFP4 KV path on Hopper.
- **FA4 FP8**: FlashAttention-4's native FP8, only if your vLLM build includes it. It comes from an unmerged
  pull request, so a stock vLLM 0.33 skips this column with a note.

Before timing, every kernel's output is compared with an FP32 reference. If the plugin's kernel is wrong on your
setup, the run stops with exit status 1. The table gives milliseconds per call, the fraction of peak memory
bandwidth, and the fastest FP8 kernel's time divided by ours. A CSV (`--out`) records the results together with the
GPU, driver, CUDA, torch, FlashInfer, vLLM and kv4-hopper versions, the timing mode and the command line.

**The two timing modes.**

- `paper` (the default) captures one call in a CUDA graph and flushes L2 before every replay. These are the
  conditions of the paper's table. Under them, XQA's `enable_pdl` setting makes no difference.
- `back-to-back` replays 10 copies of the same call without flushing, as FlashInfer's own benchmarks do. Here XQA's
  default PDL lets consecutive XQA calls overlap, and that made XQA 9-20% slower at 8 x 64K, 16 x 32K, 16 x 128K,
  32 x 4K and 32 x 16K in our H200 runs (3-4% at batch 1-4). Shapes whose cache fits in L2 (1 x 16K) also look faster than they would in a real decode step, for
  every kernel.

The two modes measure different things, so compare kernels within one mode. Inside vLLM a decode step runs other
kernels between attention calls, so neither mode is the step time; `kv4-compare` measures that. Options: `--shapes`,
`--reps`, `--out`, `--no-xqa`, `--no-fa2`, `--no-fa4`. It needs one Hopper GPU; on any other GPU it says so and
exits.

## Status and support

- This is research code released as an alpha. Expect rough edges.
- Maintained on a best-effort basis. Please report bugs as GitHub issues, with the output of `kv4_vllm.check`, the GPU,
  the driver and the vLLM version.
- Work is under way to contribute the decode kernel upstream, to FlashInfer and vLLM. If that work lands, this
  package will point to the upstream path.

## Citation

<!-- title = the title arXiv shows (v2 since 11-30: "... Without FP4 Hardware"; v1 was "...: Why Existing Kernels Are Slow and How to Fix Them").
     Re-check on the day of each upload. -->

```bibtex
@misc{zhang2026kv4hopper,
  title         = {Fast 4-bit {KV}-Cache Decoding on Hopper {GPUs} Without {FP4} Hardware},
  author        = {Zhang, Jian},
  year          = {2026},
  eprint        = {2611.30027},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  doi           = {10.48550/arXiv.2611.30027},
  url           = {https://arxiv.org/abs/2611.30027}
}
```

## License

Apache-2.0.

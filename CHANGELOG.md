# Changelog

All numbers in the package README are from one H200 SXM with vLLM 0.33.0; see the report
([arXiv:2611.30027](https://arxiv.org/abs/2611.30027)) for the jobs behind them.

## 0.2.1 (2026-12-04)

Fixed
- `kv4-calibrate` failed at once after `pip install "kv4-hopper[calib]"`: it loads the model with `device_map`, which
  needs `accelerate`, and the `calib` extra did not list it. The extra now includes `accelerate`, and without it
  `kv4-calibrate` loads the model on the CPU and moves it to the device. (Found by a clean-install test, 12-04.)

Changed
- README: the plugin is tested on H200; H100 has the same architecture (sm_90a) but has not been tested with the
  plugin. A note on install size (about 3 MB on top of an existing vLLM 0.33.x).
- `kv4-bench`: timing closures bind their tensors as default arguments (lint fix; no behavior change).

Unchanged
- Kernel sources, the prebuilt kernel modules, the plugin's decode path, the default recipe and the 7 bundled
  calibration files: same bytes as 0.2.0 (the 0.2.1 files are the tested 0.2.0 files with only the changed Python
  files, the metadata and the README replaced).

## 0.2.0 (2026-12-03)

Added
- `kv4-bench`: times decode attention alone at the report's 11 batch x context shapes (Llama-3.1-8B heads) for the
  plugin's paged NVFP4 decode, TensorRT-LLM's XQA FP8 (with FlashInfer's default `enable_pdl` and with it off),
  FlashInfer FA2 FP8 and FA2 NVFP4, and FlashAttention-4 native FP8 when the vLLM build has it. Every kernel is
  checked against an FP32 reference first; a wrong kv4 result stops the run with exit status 1. Two timers:
  `--timing paper` (the report's: one call per CUDA graph, L2 flushed) and `--timing back-to-back`. The CSV records
  GPU, driver, CUDA, torch, FlashInfer, vLLM and kv4-hopper versions. It reports both the best split count per shape
  (as the report does) and the split count the plugin's default rule picks.
- README: "Reproduce the kernel table" section; DOI in the BibTeX entry.

Changed
- README: the XQA PDL note now gives the shapes and range measured with `kv4-bench --timing back-to-back`
  (9-20% slower with PDL at 8 x 64K, 16 x 32K, 16 x 128K, 32 x 4K and 32 x 16K; 3-4% at batch 1-4).

Unchanged
- Kernel sources, the plugin's decode path, the default recipe and the 7 bundled calibration files (same bytes as
  0.1.0). The prebuilt modules are the same code rebuilt.

Measured with this release (H200 SXM, vLLM 0.33.0, FlashInfer 0.7.2.post1)
- `kv4-bench --timing paper`: the kv4 column is within -2.3% to +1.0% of the report's kernel table at all 11 shapes;
  XQA FP8 within 3% at 10 of 11 (1 x 128K: -3.3%; the report used FlashInfer 0.7.3).
- Default split rule vs best split (the report's own benchmark, bench/fa4_fp8_bench.py, against the faster of XQA
  and FlashAttention-4 FP8, not `kv4-bench`): with the rule the plugin's kernel is level at 1 x 16K (1.00x) and
  1.26-1.47x faster at the other 10 shapes.

## 0.1.0 (2026-12-01)

First release.
- vLLM 0.33 plugin behind `--kv-cache-dtype ultraquant_4bit`: Hopper-native (sm_90a) NVFP4 decode kernel, with the
  report's recipe as the default (per-layer FP32 scale, K Hadamard rotation and static mean removal, 4 BF16 sink
  tokens, layer 0 in BF16).
- Prebuilt wheels for CPython 3.11-3.14 (Linux x86_64, manylinux_2_34) and an sdist that JIT-builds the kernels.
- Bundled calibration files for 7 models; `kv4-calibrate` (extra `[calib]`) for other models; the plugin refuses a
  missing or mismatched calibration instead of falling back.
- `python -m kv4_vllm.check`: needle check through prefix-cache hits, chunked prefill and CUDA-graph decode against
  a BF16 KV cache.
- `kv4-compare`: one decode step with `vllm bench forward`, vLLM's FlashInfer FP8 KV cache vs the plugin, and the
  FP8 decode kernel FlashInfer resolved to.

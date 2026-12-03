"""12-02: does a FlashInfer 0.7.3 JIT module load under the H100 node's driver 545 (slurm/h100_budget.sbatch step 0)?

One FA2 CUDA-core FP8 decode call at B = 1, S = 256 (Llama-3.1-8B heads), built in the FlashInfer workspace given by
FLASHINFER_WORKSPACE_BASE with the nvcc given by FLASHINFER_NVCC (unset: FlashInfer's default flags). Prints one line
"PROBE <label>: ..." with OK or the error. Run each variant in its own process: a failed launch can leave a sticky
CUDA error. Also reports whether the FA3 wheel (flash_attn_interface) imports.
"""
import argparse
import os

import torch

p = argparse.ArgumentParser()
p.add_argument("--label", required=True)
a = p.parse_args()
print(f"PROBE {a.label}: {torch.cuda.get_device_name()} torch {torch.__version__} cuda {torch.version.cuda} "
      f"FLASHINFER_NVCC={os.environ.get('FLASHINFER_NVCC', '(default)')} "
      f"workspace={os.environ.get('FLASHINFER_WORKSPACE_BASE', '(default)')}", flush=True)
try:
    import flashinfer

    from bench.bench_flashinfer import make_wrapper, page_table
    indptr, indices, last = page_table([256], 16)
    npages = int(indptr[-1])
    torch.manual_seed(0)
    q = torch.randn(1, 32, 128, device="cuda", dtype=torch.bfloat16)
    shape = (npages, 8, 16, 128)
    cache = (torch.randn(shape, device="cuda").to(torch.float8_e4m3fn),
             torch.randn(shape, device="cuda").to(torch.float8_e4m3fn))
    w, resolved = make_wrapper("fa2", False, indptr, indices, last, 32, 8, 128, 16, torch.float8_e4m3fn)
    o = w.run(q, cache, k_scale=1.0, v_scale=1.0)
    torch.cuda.synchronize()
    print(f"PROBE {a.label}: flashinfer {flashinfer.__version__} fa2 FP8 decode OK (resolved {resolved}), "
          f"max|o| {o.abs().max().item():.3f}", flush=True)
except Exception as e:  # noqa: BLE001
    print(f"PROBE {a.label}: flashinfer FAILED {type(e).__name__}: {str(e)[:300]}", flush=True)
try:
    import flash_attn_interface as fai
    print(f"PROBE {a.label}: flash_attn_interface imports from {fai.__file__}", flush=True)
except Exception as e:  # noqa: BLE001
    print(f"PROBE {a.label}: flash_attn_interface import FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)

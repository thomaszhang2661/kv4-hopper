"""Build settings of the CUDA extensions, shared by the JIT loaders (kv4_hopper/cuda/<m>.py) and setup.py (pkg-0.1).

One place for the flags, so a prebuilt wheel module and a JIT build of the same source are compiled identically.
No torch import here: setup.py reads this file before torch's build helpers run.
"""
from __future__ import annotations

import importlib
import os

SM90A = "-gencode=arch=compute_90a,code=sm_90a"
CFLAGS = ["-O3", "-std=c++20"]
_HALF = ["-U__CUDA_NO_HALF_OPERATORS__", "-U__CUDA_NO_HALF_CONVERSIONS__", "-U__CUDA_NO_HALF2_OPERATORS__"]

# module -> (needs its own directory on the include path, nvcc flags)
MODULES = {
    "decode_fp4": (True, ["-O3", "-std=c++20", SM90A, "--use_fast_math", "-lineinfo", *_HALF]),
    # no --use_fast_math: log2f / exp2f must match torch's so the codes agree with formats.quantize
    "store_fp4": (False, ["-O3", "-std=c++20", SM90A, "-U__CUDA_NO_BFLOAT16_CONVERSIONS__"]),
    "merge": (False, ["-O3", "-std=c++20", SM90A, "--use_fast_math", "-U__CUDA_NO_BFLOAT16_CONVERSIONS__"]),
    "decode_fp4_k8": (True, ["-O3", "-std=c++20", SM90A, "--use_fast_math", "-lineinfo", *_HALF]),
}
# the modules the vLLM plugin uses; only these are prebuilt into the wheel (decode_int4 and kside stay JIT-only)
PREBUILT = tuple(MODULES)


def prebuilt(name: str):
    """The wheel's ahead-of-time module `kv4_hopper._C_<name>`, or None when it is absent (source checkout, sdist,
    or KV4_JIT=1): the caller then JIT-builds the same source with the same flags.

    A module that is present but fails to load (typically a wheel built against another torch) raises instead of
    silently falling back to a JIT build that would need nvcc."""
    if os.environ.get("KV4_JIT") == "1":
        return None
    mod = f"kv4_hopper._C_{name}"
    # 11-29: torch first. The module links against libc10 / libtorch from the torch wheel by soname only (no rpath
    # into site-packages/torch/lib), so it loads only once torch has loaded those libraries; the wheel test
    # 12183542 imported it before torch and failed with "libc10.so: cannot open shared object file".
    import torch  # noqa: F401
    try:
        return importlib.import_module(mod)
    except ModuleNotFoundError as e:
        if e.name != mod:
            raise
        return None
    except ImportError as e:
        raise ImportError(f"kv4-hopper: the prebuilt kernel module {mod} does not load with torch {torch.__version__} "
                          f"({e}). The wheel is built for torch 2.14 (CUDA 13); reinstall with "
                          f"`pip install --no-binary kv4-hopper kv4-hopper` to build from source, or set KV4_JIT=1."
                          ) from e

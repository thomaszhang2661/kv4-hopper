"""pkg-0.1 build script (metadata in pyproject.toml).

    KV4_BUILD_EXT=1 python -m build --wheel --no-isolation    # wheel with the prebuilt sm_90a modules (needs torch, nvcc)
    python -m build --sdist                                   # sources only: kernels JIT-built at first use

The prebuilt modules are kv4_hopper._C_<m> for the modules the plugin uses (kv4_hopper/cuda/_build.py PREBUILT),
compiled with exactly the flags of the JIT loaders (same file). decode_int4 and kside are research-only and are not
shipped (neither the .py nor the .cu).
"""
import os
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py

HERE = Path(__file__).resolve().parent
NOT_SHIPPED = {("kv4_hopper.cuda", "decode_int4"), ("kv4_hopper.cuda", "kside")}


class BuildPy(build_py):
    def find_package_modules(self, package, package_dir):
        return [m for m in super().find_package_modules(package, package_dir) if (m[0], m[1]) not in NOT_SHIPPED]


cmdclass = {"build_py": BuildPy}
ext_modules = []
if os.environ.get("KV4_BUILD_EXT") == "1":
    from torch.utils.cpp_extension import BuildExtension, CUDAExtension
    ns = {}
    exec(compile((HERE / "kv4_hopper/cuda/_build.py").read_text(), "_build.py", "exec"), ns)  # no package import
    # KV4_PREFIX_MAP="old=new;old2=new2": rewrite build paths (the checkout, the env's torch headers, seen through
    # __FILE__ in TORCH_CHECK) in the shipped binaries, so no private paths are published. Strings only: the
    # generated code is unchanged.
    pm = [x for x in os.environ.get("KV4_PREFIX_MAP", "").split(";") if "=" in x]
    cxx_pm = [f"-ffile-prefix-map={x}" for x in pm]
    nvcc_pm = [f"-Xcompiler=-ffile-prefix-map={x}" for x in pm]
    for m in ns["PREBUILT"]:
        own_include, nvcc = ns["MODULES"][m]
        ext_modules.append(CUDAExtension(
            f"kv4_hopper._C_{m}", [f"kv4_hopper/cuda/{m}.cu"],
            include_dirs=[str(HERE / "kv4_hopper/cuda")] if own_include else [],
            extra_compile_args={"cxx": list(ns["CFLAGS"]) + cxx_pm, "nvcc": list(nvcc) + nvcc_pm}))
    cmdclass["build_ext"] = BuildExtension

setup(ext_modules=ext_modules, cmdclass=cmdclass)

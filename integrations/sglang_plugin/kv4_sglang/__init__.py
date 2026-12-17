"""SGLang general plugin (12-16, prototype): `--kv-cache-dtype kv4_nvfp4 --attention-backend kv4` on Hopper.

Registers, from the `sglang.srt.plugins` entry point (runs in every SGLang process before arguments are parsed):
1. the KV-cache dtype `kv4_nvfp4` (storage uint8; register_kv_cache_dtype),
2. the attention backend `kv4` (backend.py: our store, paged NVFP4 decode, FA3 prefill over dequantized pages),
3. a resolution-hook override that lets `kv4_nvfp4` run on the stock CUDA platform (core otherwise accepts a
   registered dtype only on an out-of-tree platform) and checks our limits,
4. hooks that build our pool (pool.py) for MHA models and size it at 144 bytes per token, KV head and layer.

Design and the SGLang lines each hook relies on: docs/sglang_plugin_design_12-16.md. Written against SGLang
d1598dfe2419 (12-15). KV4_SGLANG=0 leaves SGLang untouched.

Format (phase 1): NVFP4 + Hadamard-rotated K (+ static K mean with KV4_KMEAN=1), calibrated per-layer tensor scales
from KV4_CALIB (bench/calib_kv.py). Not yet: BF16 sink tokens, BF16 layers, C1/C2, tensor parallel > 1.
"""
import logging
import os

logger = logging.getLogger(__name__)

DTYPE = "kv4_nvfp4"
BACKEND = "kv4"
PAGE = 64
CELL_NUM, CELL_DEN = 144, 256  # our bytes per token and KV head / core's uint8 estimate (128 K + 128 V dims)


def _on_hopper():
    try:
        import torch
        return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9
    except Exception:  # no GPU visible in this process (e.g. the HTTP front end): register anyway
        return True


def _check_args(server_args):
    from sglang.srt.arg_groups.model_override_base import resolving_view
    cfg = resolving_view(server_args)
    bad = []
    if cfg.attention_backend != BACKEND:
        bad.append(f"--attention-backend {BACKEND} (got {cfg.attention_backend!r})")
    for name in ("prefill_attention_backend", "decode_attention_backend"):
        val = getattr(cfg, name, None)
        if val not in (None, BACKEND):
            bad.append(f"no --{name.replace('_', '-')} or {BACKEND} (got {val!r})")
    if cfg.page_size != PAGE:
        bad.append(f"--page-size {PAGE} (got {cfg.page_size})")
    if getattr(cfg, "speculative_algorithm", None):
        bad.append("no speculative decoding")
    for flag, on in (("--disaggregation-mode", getattr(cfg, "disaggregation_mode", "null") != "null"),
                     ("--enable-hierarchical-cache", getattr(cfg, "enable_hierarchical_cache", False)),
                     ("--enable-lmcache", getattr(cfg, "enable_lmcache", False))):
        if on:
            bad.append(f"no {flag}")
    if bad:
        raise ValueError(f"--kv-cache-dtype {DTYPE} needs: " + "; ".join(bad))


def register():
    if os.environ.get("KV4_SGLANG", "1") == "0":
        return
    if not _on_hopper():
        logger.warning("kv4-hopper: not an SM90 GPU; the kv4 SGLang plugin does not register")
        return
    import torch
    from sglang.srt.arg_groups.choices import add_attention_backend_choices
    from sglang.srt.arg_groups.resolution_hooks import register_resolution_hook
    from sglang.srt.layers.attention.attention_registry import register_attention_backend
    from sglang.srt.mem_cache.platform_kv_cache_dtype import register_kv_cache_dtype
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    register_kv_cache_dtype(DTYPE, storage_dtype=torch.uint8)
    add_attention_backend_choices([BACKEND])

    @register_attention_backend(BACKEND)
    def _create(runner):
        if runner.use_mla_backend:
            raise ValueError("kv4 backend: MHA models only")
        from kv4_sglang.backend import KV4AttnBackend
        return KV4AttnBackend(runner)

    @register_resolution_hook("handle_platform_kv_cache_dtype_compatibility")
    def _compat(server_args, previous):
        from sglang.srt.arg_groups.model_override_base import resolving_view
        if resolving_view(server_args).kv_cache_dtype != DTYPE:
            return previous(server_args)
        _check_args(server_args)  # replaces core's "registered dtype needs an out-of-tree platform" check

    def _pool_cls(original, self, *, kind, default):
        if self.kv_cache_dtype_str == DTYPE:
            if kind != "mha":  # a model whose layout builds an MLA / DSA pool: refuse at construction
                return original(self, kind=kind, default=default)
            from kv4_sglang.pool import KV4Pool
            return KV4Pool
        return original(self, kind=kind, default=default)

    HookRegistry.register("sglang.srt.mem_cache.kv_cache_configurator.KVCacheConfigurator._resolve_kv_pool_class",
                          _pool_cls, HookType.AROUND)

    def _cell(original, self, kvc, num_layers, *args, **kwargs):
        r = original(self, kvc, num_layers, *args, **kwargs)
        if getattr(kvc, "kv_cache_dtype_str", None) == DTYPE:
            mc = kvc.model_config
            if mc.head_dim != 128 or (mc.v_head_dim or 128) != 128:
                raise ValueError(f"kv4: head_dim 128 only (got {mc.head_dim} / {mc.v_head_dim})")
            r = r * CELL_NUM // CELL_DEN
        return r

    HookRegistry.register("sglang.srt.model_executor.pool_configurator.DefaultPoolConfigurator._compute_cell_size",
                          _cell, HookType.AROUND)
    logger.info("kv4-hopper: registered --kv-cache-dtype %s and --attention-backend %s", DTYPE, BACKEND)

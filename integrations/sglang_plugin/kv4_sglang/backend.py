"""KV4AttnBackend: SGLang attention backend for KV4Pool (12-16, prototype).

Seams, as in the vLLM plugin (integrations/vllm_plugin/kv4_vllm/backend.py):
- store: KV4Pool.set_kv_buffer -> store() below -> kv4_hopper StoreNVFP4 (quantize on write into our page layout);
- decode: prep_q_rot (Hadamard-rotated q, padded to 4 or 8 heads per KV head) -> decode_fp4_paged -> merge;
- prefill, first chunks only: FA3 varlen on the fresh BF16 K/V;
- prefill with a cached prefix (chunked prefill, radix-cache hit): dequantize the prefix pages into BF16 (CUDA,
  dequant_fp4_into), append the fresh chunk, FA3 varlen per request.
Page table and CUDA-graph metadata follow SGLang's hpc_ops backend (same limits: SM90, page 64, head_dim 128,
4 or 8 query heads per KV head after padding, no sliding window).
"""
from __future__ import annotations

import math
import os
from typing import Optional

import torch

from sglang.kernels.ops.attention.trtllm_mha_graph_metadata import update_trtllm_mha_graph_metadata
from sglang.kernels.ops.attention.trtllm_mha_page_table import build_trtllm_mha_page_table
from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from sglang.srt.mem_cache.memory_pool import KVWriteLoc

PAGE = 64
NUM_SMS = 132
_SPLIT_CTAS = int(os.environ.get("KV4_SPLIT_CTAS", str(2 * NUM_SMS)))
_MAX_SPLITS = int(os.environ.get("KV4_MAX_SPLITS", "16"))

# Per-layer state shared by the pool (store) and the backend (decode, prefill): {layer_id: (StoreNVFP4, mu, args)}.
_STATE = {"cal": None, "layers": {}, "scale": None, "hk": None}
# Format switches (12-17, the two upstream versions): KV4_ROT=0 stores plain NVFP4 K (version A, same numbers as
# SGLang's in-tree nvfp4, layout aside); KV4_ROT=1 (default) Hadamard-rotates K (version B). KV4_TS=<float> uses that
# fixed per-tensor (global) scale for K and V in every layer, as in-tree nvfp4 does without checkpoint scales (1.0), and
# needs no calibration file (not with KV4_KMEAN=1).
_ROT = os.environ.get("KV4_ROT", "1") == "1"
_TS = os.environ.get("KV4_TS")


def _calibration(model_path: str, n_layers: int, n_kv_heads: int):
    if _TS is not None:
        if os.environ.get("KV4_KMEAN") == "1":
            raise RuntimeError("kv4: KV4_TS (no calibration) cannot be combined with KV4_KMEAN=1")
        return None
    if _STATE["cal"] is None:
        path = os.environ.get("KV4_CALIB")
        if not path:
            raise RuntimeError("kv4: set KV4_CALIB to the calibration file for the served model (bench/calib_kv.py)")
        cal = torch.load(path, map_location="cpu", weights_only=True)
        if len(cal["layers"]) != n_layers:
            raise RuntimeError(f"kv4: calibration {path} has {len(cal['layers'])} layers, the model {n_layers}")
        try:  # the vLLM plugin's checks (model name, heads, head size) when its package is importable
            from kv4_vllm import calib as C
            C.check(cal, path, model_path, n_layers, n_kv_heads, 128)
        except ImportError:
            pass
        _STATE["cal"] = cal
    return _STATE["cal"]


def _layer(layer_id: int, device):
    st = _STATE["layers"].get(layer_id)
    if st is None:
        from kv4_hopper.cuda.store_fp4 import StoreNVFP4
        mean = os.environ.get("KV4_KMEAN") == "1"
        mu = None
        if _TS is not None:
            ts_k = ts_v = float(_TS)
        else:
            cal = _STATE["cal"]["layers"][layer_id]
            if mean:
                mu = cal["mu_k"].float()
                assert mu.shape[0] == _STATE["hk"], "kv4: K mean per KV head; tensor parallel > 1 is not wired yet"
                mu = mu.to(device).contiguous()
            ts_k, ts_v = (cal["ts_k"] if mean else cal["ts_k_nomean"]), cal["ts_v"]
        store = StoreNVFP4(device, ts_k, ts_v, rot_k=_ROT)
        st = (store, mu, store.decode_args(_STATE["scale"]))
        _STATE["layers"][layer_id] = st
    return st


def store(layer_id, k, v, loc, pages, hk):
    """Called by KV4Pool.set_kv_buffer: quantize k, v (tokens, H_kv * 128 or H_kv, 128) into pages at slots loc."""
    st, mu, _ = _layer(layer_id, k.device)
    k = k.view(-1, hk, 128).to(torch.bfloat16)
    v = v.view(-1, hk, 128).to(torch.bfloat16)
    st(k, v, loc.long(), pages, mu)


class _Meta:
    __slots__ = ("seq_lens", "page_table", "cu_q", "cu_k", "max_q")

    def __init__(self):
        self.seq_lens = self.page_table = self.cu_q = self.cu_k = None
        self.max_q = 1


class KV4AttnBackend(AttentionBackend):
    needs_cpu_seq_lens: bool = False

    def __init__(self, model_runner):
        super().__init__()
        from sglang.srt.runtime_context import get_parallel
        major, minor = torch.cuda.get_device_capability()
        if major != 9:
            raise ValueError(f"kv4 backend: SM90 only (got sm{major}{minor})")
        if model_runner.spec_algorithm.is_speculative():
            raise ValueError("kv4 backend: speculative decoding is not supported")
        self.page_size = model_runner.page_size
        if self.page_size != PAGE:
            raise ValueError(f"kv4 backend: --page-size {PAGE} required (got {self.page_size})")
        cfg = model_runner.model_config
        tp = get_parallel().attn_tp_size
        if tp != 1:
            raise ValueError("kv4 backend (prototype): tensor parallel 1 only")
        self.hq = cfg.num_attention_heads // tp
        self.hk = cfg.get_num_kv_heads(tp)
        self.g = self.hq // self.hk
        if cfg.head_dim != 128 or self.hq % self.hk or not 1 <= self.g <= 8:
            raise ValueError(f"kv4 backend: head_dim 128 and 1..8 query heads per KV head (got {cfg.head_dim}, "
                             f"{self.hq} / {self.hk})")
        self.gk = 4 if self.g <= 4 else 8
        self.scale = cfg.head_dim ** -0.5
        _STATE["scale"], _STATE["hk"] = self.scale, self.hk
        _calibration(cfg.model_path, cfg.num_hidden_layers, cfg.get_total_num_kv_heads())
        self.device = model_runner.device
        self.req_to_token = model_runner.req_to_token_pool.req_to_token
        self.max_kv_len = model_runner.req_to_token_pool.row_width
        self.max_num_pages = (self.max_kv_len + PAGE - 1) // PAGE
        self.token_to_kv_pool = model_runner.token_to_kv_pool
        self.graph_meta = {}
        self.forward_metadata: Optional[_Meta] = None

    # ---- metadata -------------------------------------------------------------------------------------------------
    def init_forward_metadata(self, forward_batch):
        bs = forward_batch.batch_size
        m = _Meta()
        m.seq_lens = forward_batch.seq_lens.to(torch.int32)
        m.page_table = torch.empty((bs, self.max_num_pages), dtype=torch.int32, device=forward_batch.seq_lens.device)
        build_trtllm_mha_page_table(req_to_token=self.req_to_token, req_pool_indices=forward_batch.req_pool_indices,
                                    cache_seqlens=m.seq_lens, page_table=m.page_table, page_size=PAGE)
        if not forward_batch.forward_mode.is_decode_or_idle():
            assert forward_batch.forward_mode.is_extend(), f"kv4 backend: forward mode {forward_batch.forward_mode}"
            m.max_q = int(max(forward_batch.extend_seq_lens_cpu))
        self.forward_metadata = m

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int):
        self.graph_meta = {
            "seq_lens": torch.zeros(max_bs, dtype=torch.int32, device=self.device),
            "cu_k": torch.zeros(max_bs + 1, dtype=torch.int32, device=self.device),
            "page_table": torch.zeros(max_bs, self.max_num_pages, dtype=torch.int32, device=self.device),
        }

    def init_forward_metadata_out_graph(self, forward_batch, in_capture: bool = False):
        bs = forward_batch.batch_size
        assert forward_batch.forward_mode.is_decode_or_idle(), "kv4 backend: CUDA graphs for decode only"
        if in_capture:
            m = _Meta()
            m.seq_lens = self.graph_meta["seq_lens"][:bs]
            m.cu_k = self.graph_meta["cu_k"][: bs + 1]
            m.page_table = self.graph_meta["page_table"][:bs, :]
            self.graph_meta[bs] = m
        self.forward_metadata = self.graph_meta[bs]

    def init_forward_metadata_in_graph(self, forward_batch):
        bs = forward_batch.batch_size
        m = self.graph_meta[bs]
        update_trtllm_mha_graph_metadata(req_pool_indices=forward_batch.req_pool_indices[:bs],
                                         seq_lens=forward_batch.seq_lens[:bs], req_to_token=self.req_to_token,
                                         cache_seqlens=m.seq_lens, cu_seqlens_k=m.cu_k, page_table=m.page_table,
                                         bs=bs, seqlen_offset=0, max_seq_pages=self.max_num_pages, page_size=PAGE)
        self.forward_metadata = m

    def get_cuda_graph_seq_len_fill_value(self) -> int:
        return 1

    # ---- forward --------------------------------------------------------------------------------------------------
    def _check(self, layer):
        if layer.sliding_window_size is not None and layer.sliding_window_size > -1:
            raise ValueError("kv4 backend: sliding window is not supported")
        if layer.logit_cap > 0:
            raise ValueError("kv4 backend: logit cap is not supported")
        if abs(layer.scaling - self.scale) > 1e-8:
            raise ValueError(f"kv4 backend: softmax scale head_dim ** -0.5 only (got {layer.scaling})")

    def _store(self, layer, forward_batch, k, v, save_kv_cache):
        if save_kv_cache and k is not None:
            self.kv_layers.layer(layer.layer_id).store(layer, KVWriteLoc(forward_batch.out_cache_loc), k, v,
                                                       layer.k_scale, layer.v_scale)

    def forward_decode(self, q, k, v, layer, forward_batch, save_kv_cache=True, **kwargs):
        from kv4_hopper.cuda import decode_fp4 as df
        from kv4_hopper.cuda import merge as mg
        self._check(layer)
        self._store(layer, forward_batch, k, v, save_kv_cache)
        m = self.forward_metadata
        _, _, args = _layer(layer.layer_id, q.device)
        pages = self.token_to_kv_pool.pages(layer.layer_id)
        q = q.view(-1, self.hq, 128)
        b = q.shape[0]
        splits = max(1, min(_MAX_SPLITS, _SPLIT_CTAS // max(1, b * self.hk)))
        qh = mg.prep_q_rot(q, self.hk, _ROT)
        o, ml = df.ext().decode_fp4_paged(pages, m.page_table, m.seq_lens, qh, *args, splits, False, 0, self.gk)
        out = mg.ext().merge(o, ml)
        if self.gk != self.g:
            out = out.view(b, self.hk, self.gk, -1)[:, :, : self.g].reshape(b, self.hq, -1)
        return out.to(q.dtype).reshape(b, self.hq * 128)

    def forward_extend(self, q, k, v, layer, forward_batch, save_kv_cache=True, **kwargs):
        from sglang.kernels.ops.attention.flash_attention_v3 import flash_attn_varlen_func
        self._check(layer)
        assert k is not None and v is not None, "kv4 backend: extend without fresh K/V is not supported"
        self._store(layer, forward_batch, k, v, save_kv_cache)
        q = q.view(-1, self.hq, 128)
        k = k.view(-1, self.hk, 128)
        v = v.view(-1, self.hk, 128)
        ql = list(forward_batch.extend_seq_lens_cpu)
        pre = list(forward_batch.extend_prefix_lens_cpu)
        dev = q.device
        kw = dict(softmax_scale=self.scale, causal=True)
        if not any(pre):  # first chunks only: attention over the fresh BF16 K/V, all requests in one call
            cu = torch.tensor([0] + list(_cumsum(ql)), dtype=torch.int32, device=dev)
            out = flash_attn_varlen_func(q=q, k=k, v=v, cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=max(ql),
                                         max_seqlen_k=max(ql), **kw)
            return out.reshape(q.shape[0], self.hq * 128)
        from kv4_hopper.cuda.store_fp4 import ext as store_ext
        st, mu, _ = _layer(layer.layer_id, dev)
        pages = self.token_to_kv_pool.pages(layer.layer_id)
        out = torch.empty_like(q)
        if sum(ql) < q.shape[0]:
            out[sum(ql):].zero_()  # padding rows
        rows = forward_batch.req_pool_indices.tolist()
        t0 = 0
        for i, (n, p) in enumerate(zip(ql, pre)):
            if n <= 0:
                continue
            t1 = t0 + n
            kn, vn = k[t0:t1], v[t0:t1]
            if p > 0:  # cached prefix from our pages, the chunk itself fresh
                ids = (self.req_to_token[rows[i], : p : PAGE] // PAGE).to(torch.int32).contiguous()
                kf = torch.empty(p + n, self.hk, 128, device=dev, dtype=torch.bfloat16)
                vf = torch.empty_like(kf)
                store_ext().dequant_fp4_into(pages, ids, p, *st.tabs, st.rot_k, True, st.ts_k, st.ts_v, kf, vf)
                if mu is not None:  # cached keys are k - mu: shift the fresh ones too (exact for softmax)
                    torch.sub(kn, mu, out=kf[p:])
                else:
                    kf[p:].copy_(kn)
                vf[p:].copy_(vn)
                kn, vn = kf.to(k.dtype), vf.to(v.dtype)
            cq = torch.tensor([0, n], dtype=torch.int32, device=dev)
            ck = torch.tensor([0, p + n], dtype=torch.int32, device=dev)
            out[t0:t1] = flash_attn_varlen_func(q=q[t0:t1], k=kn, v=vn, cu_seqlens_q=cq, cu_seqlens_k=ck,
                                                max_seqlen_q=n, max_seqlen_k=p + n, **kw)
            t0 = t1
        return out.reshape(q.shape[0], self.hq * 128)


def _cumsum(xs):
    s = 0
    for x in xs:
        s += x
        yield s

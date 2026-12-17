"""KV4Pool: SGLang's MHA pool with our 64-token NVFP4 pages (12-16, prototype).

Per layer one uint8 tensor (num_pages, H_kv, 9216): per page and KV head K codes 4096 | K scales 512 | V codes 4096 |
V scales 512 bytes, in the write-time (wgmma fragment) order of kv4_hopper/cuda/store_fp4.cu. Token slot s is page
s // 64, row s % 64, as SGLang's paged allocator hands them out; page 0 is the padding page.

k_buffer / v_buffer are the two halves of each page tensor (views), so core's byte accounting, descriptors and data
pointers see the real allocation; with a page-leading layout (kv_cache_layout != "nhd") core's descriptors count rows
as whole pages. Slot moves and CPU copies assume token rows and are refused.
"""
import torch

from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, unwrap_write_loc

PAGE = 64
PAGE_BYTES = 9216
HALF = PAGE_BYTES // 2


class KV4Pool(MHATokenToKVPool):
    def _create_buffers(self):
        if self.page_size != PAGE or self.head_dim != 128 or self.v_head_dim != 128:
            raise ValueError(f"kv4 pool: page size {PAGE} and head_dim 128 (got {self.page_size}, {self.head_dim}, "
                             f"{self.v_head_dim})")
        if self.store_dtype != torch.uint8:
            raise ValueError(f"kv4 pool: uint8 storage expected, got {self.store_dtype}")
        if getattr(self, "post_capture_active", False):
            raise NotImplementedError("kv4 pool: post-capture KV backing is not supported")
        total = self.size + self.page_size
        if total % PAGE:
            raise ValueError(f"kv4 pool: size {self.size} + page {PAGE} is not a whole number of pages")
        self.kv_cache_layout = "kv4_pages"  # page-leading rows for core's descriptors (_kv_tokens_per_row)
        self.num_pages = total // PAGE
        self.k_scale_buffer = self.v_scale_buffer = None
        self.native_k_scale_buffer = self.native_v_scale_buffer = None
        self.dq_k_buffer = self.dq_v_buffer = None
        with self.memory_saver_adapter.region(_kv_mem_type()):
            self.kv4_pages = [torch.zeros((self.num_pages, self.head_num, PAGE_BYTES), dtype=torch.uint8,
                                          device=self.device) for _ in range(self.layer_num)]
        self.k_buffer = [p[:, :, :HALF] for p in self.kv4_pages]
        self.v_buffer = [p[:, :, HALF:] for p in self.kv4_pages]
        self._kv_buffer_descs = self._build_kv_buffer_descs()
        self._init_data_ptrs_and_strides()

    def _mha_buffers(self):
        """Core reads this for its host pools / PD transfer (both refused for kv4_nvfp4, see _check_args) and to ask
        whether the pool keeps per-token scales (has_per_token_kv_scales: no). The base class maps kv_cache_layout to
        KVBufferLayout, which has no value for our pages; report HND (page-leading, head second), the closest."""
        from sglang.srt.mem_cache.device_pool_info import KVBufferLayout, KVBuffers
        return KVBuffers(k=tuple(self.k_buffer), v=tuple(self.v_buffer), k_data_ptrs=self.k_data_ptrs,
                         v_data_ptrs=self.v_data_ptrs, layout=KVBufferLayout.HND)

    def pages(self, layer_id: int) -> torch.Tensor:
        return self.kv4_pages[layer_id - self.start_layer]

    def set_kv_buffer(self, layer, loc_info, cache_k, cache_v, k_scale=None, v_scale=None, layer_id_override=None,
                      dcp_kv_mask=None):
        if dcp_kv_mask is not None:
            raise NotImplementedError("kv4 pool: decode context parallelism is not supported")
        loc, window_locs, _ = unwrap_write_loc(loc_info)
        if window_locs is not None:
            raise NotImplementedError("kv4 pool: sliding-window sub-pools are not supported")
        layer_id = layer_id_override if layer_id_override is not None else layer.layer_id
        from kv4_sglang import backend
        backend.store(layer_id, cache_k, cache_v, loc, self.pages(layer_id), self.head_num)

    def move_kv_cache(self, tgt_loc, src_loc):
        raise NotImplementedError("kv4 pool: KV slot moves (speculative decoding) are not supported")

    def get_cpu_copy(self, *args, **kwargs):
        raise NotImplementedError("kv4 pool: CPU KV offload is not supported")

    def load_cpu_copy(self, *args, **kwargs):
        raise NotImplementedError("kv4 pool: CPU KV offload is not supported")

    def _clear_buffers(self):
        super()._clear_buffers()
        self.kv4_pages = None


def _kv_mem_type():
    from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE
    return GPU_MEMORY_TYPE_KV_CACHE

"""CPU checks for `~b` (per-position bias centering) in decode mode (11-28): FakeQuantCache.update with cache.cur."""
import pytest
import torch

pytest.importorskip("transformers")  # 11-29: FakeQuantCache subclasses transformers.DynamicCache; the CPU CI job has no transformers

from bench.accuracy_kl import make_cache_cls
from kv4_hopper.formats import dequantize, quantize


def _cache(B, Hk, S, D, seed=0):
    torch.manual_seed(seed)
    C = make_cache_cls()("nvfp4_h~b", "nvfp4", 0)
    C.pb[0] = 50.0 * torch.randn(1, Hk, S, D)            # large, position-dependent offset (the rotating bias)
    C.kmu[0] = torch.randn(B, Hk, 1, D)
    C.cur = torch.tensor([[5], [17]])                    # rows sit at different positions
    return C


def test_decode_branch_matches_manual():
    B, Hk, S, D = 2, 2, 32, 128
    C = _cache(B, Hk, S, D)
    k = torch.randn(B, Hk, 1, D).to(torch.bfloat16)
    v = torch.randn(B, Hk, 1, D).to(torch.bfloat16)
    kq, _ = C.update(k, v, 0)
    # NVFP4 has one global scale per quantized tensor, so the reference quantizes the whole batch at once, as the
    # decode path (and the existing `~s` decode path) does
    pbs = torch.stack([C.pb[0][0, :, 5], C.pb[0][0, :, 17]])[:, :, None, :]   # rows at positions 5 and 17
    mu = C.kmu[0]
    ref = (dequantize(quantize(k.float() - pbs - mu, "nvfp4_h")) + mu + pbs).to(torch.bfloat16)
    assert torch.equal(kq[:, :, -1:], ref)


def test_bias_is_removed_before_quantizing():
    B, Hk, S, D = 2, 2, 32, 128
    C = _cache(B, Hk, S, D, seed=1)
    small = 0.1 * torch.randn(B, Hk, 1, D)
    pbs = torch.stack([C.pb[0][0, :, 5], C.pb[0][0, :, 17]])[:, :, None, :]
    k = (pbs + C.kmu[0] + small).to(torch.bfloat16)
    kq, _ = C.update(k, torch.zeros_like(k), 0)
    err = (kq[:, :, -1:].float() - k.float()).norm() / small.norm()
    assert err < 0.5                                      # error scales with the small part, not with |pb| ~ 50

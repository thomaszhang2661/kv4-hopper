"""CPU checks for bench/reasoning_baselines.py helpers (11-28)."""
import torch

from bench.reasoning_baselines import GROUP, kivi_k, kivi_v, q_asym, smooth_lambda


def test_q_asym_error_bound():
    torch.manual_seed(0)
    x = torch.randn(2, 4, 8, 128)
    y = q_asym(x, -1)
    step = (x.amax(-1, keepdim=True) - x.amin(-1, keepdim=True)) / 15
    assert ((y - x).abs() <= step / 2 + 1e-2).all()


def test_kivi_absorbs_a_channel_offset():
    torch.manual_seed(1)
    k = torch.randn(1, 2, GROUP, 128) + 300.0 * torch.randn(1, 2, 1, 128)   # large per-channel constant
    rel_kivi = (kivi_k(k) - k).norm() / (k - k.mean(2, keepdim=True)).norm()
    rel_tok = (q_asym(k, -1) - k).norm() / (k - k.mean(2, keepdim=True)).norm()
    assert rel_kivi < 0.2 < rel_tok
    assert kivi_v(k).shape == k.shape


def test_smooth_lambda_tied_pairs():
    k = torch.randn(1, 2, 16, 128)
    lam = smooth_lambda(k)
    assert lam.shape == (1, 2, 1, 128)
    assert torch.equal(lam[..., :64], lam[..., 64:])

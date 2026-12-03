"""Per-dimension weight of K in BitDecoding's hopper decode (branch hopper, 584d0d3).
Build: TORCH_CUDA_ARCH_LIST=9.0a, BITDECODING=<path to a hopper checkout>, CUTLASS=<path to its cutlass submodule>.
"""
import math, os
import torch
from torch.utils.cpp_extension import load

BD, CT = os.environ["BITDECODING"], os.environ["CUTLASS"]
src = f"{BD}/hopper/src"
ext = load(
    name="bitdecoding_hopper",
    sources=["binding.cu", f"{src}/genfile/flash_fwd_hdim128_fp16_split_sm90.cu",
             f"{src}/genfile/flash_fwd_combine.cu", f"{src}/genfile/flash_qpack_hdim128_fp16_sm80_4bit.cu"],
    extra_include_paths=[src, f"{CT}/include", f"{CT}/tools/util/include"],
    extra_cflags=["-O3", "-std=c++20"],
    extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a", "-maxrregcount=255",
                       "-DCUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED", "-DNDEBUG", "-U__CUDA_NO_HALF_OPERATORS__",
                       "-U__CUDA_NO_HALF_CONVERSIONS__", "-U__CUDA_NO_HALF2_OPERATORS__",
                       "-U__CUDA_NO_BFLOAT16_CONVERSIONS__", "--expt-relaxed-constexpr",
                       "--expt-extended-lambda", "--use_fast_math", "-w"])

D, S, B = 128, 128, 128
SM = 1 / math.sqrt(D)
ALPHA = 0.5
c = (torch.arange(S, dtype=torch.float32) - 64) / 32      # exact in fp16

# sequence b: K[t, :] = c_t * e_b (one nonzero dim); V[t] = e_t, so the output is the probability vector p
k = torch.zeros(B, S, 1, D)
for b in range(B):
    k[b, :, 0, b] = c
k = k.half().cuda()
v = torch.eye(D)[None, :, None, :].expand(B, S, 1, D).contiguous().half().cuda()

# packed tensors as in test_single_decode.cu ("k-tensor", group 128)
k_pack = torch.empty(B, S, 1, D // 4, dtype=torch.uint16, device="cuda")
v_pack = torch.empty_like(k_pack)
k_params = torch.empty(B, D // 128, 1, S, dtype=torch.float32, device="cuda")
v_params = torch.empty_like(k_params)
cu = torch.arange(0, (B + 1) * S, S, dtype=torch.int32, device="cuda")
ext.pack(k.reshape(B * S, 1, D), k_pack, k_params, v.reshape(B * S, 1, D), v_pack, v_params, cu, S)


def weights(q):
    """Slope of log p against c, over alpha * softmax_scale: the weight of the stored dim in the score."""
    p = ext.fwd(q.half().cuda(), k, k_pack, k_params, v, v_pack, v_params, SM, 0).float()[:, 0, 0]   # (B, D) = p
    lp = torch.log(p.clamp_min(1e-30)).cpu()
    cc = c - c.mean()
    return ((lp - lp.mean(1, keepdim=True)) * cc).sum(1) / (cc * cc).sum() / (ALPHA * SM)


w = weights(torch.full((B, 1, 1, D), ALPHA))          # q = alpha * ones
print("weight of each stored dim:", " ".join(f"{x:.2f}" for x in w.tolist()))
M = torch.zeros(D, D)
for j in range(D):                                     # q = alpha * e_j
    q = torch.zeros(B, 1, 1, D)
    q[..., j] = ALPHA
    M[:, j] = weights(q)
best = M.abs().argmax(1)
print("stored dim -> query dim:", " ".join(f"{b}->{int(best[b])}:{float(M[b, best[b]]):.2f}"
                                           for b in range(D) if M[b].abs().max() > 0.05))

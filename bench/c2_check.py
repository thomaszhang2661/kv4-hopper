"""11-22: C2 = P V on Hopper FP8 tensor cores (docs/c2_log.md). One GPU process, three modes.

check  (correctness; prints "all checks ok" or FAIL)
  1. Format: decode_fp4_k8.quantize_v_c2 (given tensor scale) equals formats.quantize("nvfp4_t32") at its own scale.
  2. Store (StoreC2, store_fp4.cu C2 variant) into pages pre-filled with garbage, on the block table of the reference
     pages (decode_fp4_k8.pack_pages_c2), live bytes only (K rows / K scales of written tokens, V words and V scales
     of groups that hold a written token):
       prefill  every sequence in one call: V bytes equal quantize_v_c2 exactly; K as the K8 check (unrotated exact;
                Hadamard: a few codes at rounding boundaries may differ)
       decode   a prefix in one call, then one token per sequence per call (interleaved), as vLLM decodes
       chunked  random chunk sizes 1..100 per sequence, calls interleaved
     decode / chunked are compared with a torch emulation of the store's running-maximum rule (bit-exact), and their
     V error against the true V is printed next to the prefill one (Gaussian V, and V whose magnitude grows along
     the tokens, the case that re-encodes old codes most often).
  3. Dequant (continuation prefill): StoreC2.dequant against the reference values.
  4. Paged C2 decode on shuffled, poisoned pages with ragged lengths (partial groups, a group past the end), G = 4
     and 8, splits 1 and 4, against an FP32 emulation of the kernel's arithmetic order: per (split, warpgroup) online
     softmax over 128-token halves of 256-token stages, P = exp2(s - m_running + 8) rounded to E4M3, l from the
     unrounded P, q = the E4M3 q the kernel used. Tolerance 5e-3 of the output max (bench/k8_paged_check.py). Also
     printed: the same against a reference with unrounded P (the E4M3-P effect on random data).
     With sinks: the kernel masks the first 4 tokens of sequences with a valid sink slot and merge_sink_pool_c2 adds
     BF16 sinks (one valid, one with a stale owner = invalid, one unmapped; and timing mode without owners).
  5. Store -> decode end to end (StoreC2 pages written in one call, no sinks).
time  (speed, one process; the 11 shapes of the kernel tables, Llama-3.1-8B heads, G = 4): paged NVFP4
  (decode_fp4_paged), paged K8 (C1), paged C2, all with the best split, decode + merge; XQA FP8 (TRT-LLM via
  FlashInfer, as bench/xqa_compare.py) at pages 16 / 32 / 64 / 128. G = 8 rows for NVFP4 / K8 / C2 where
  B x S <= 32 x 16K. Writes results/c2_speed_<gpu>_<tag>.csv.
one   one decode call (no merge) between the NVBit markers (bench/nvbit_summary.py), --impl paged_{nvfp4,k8,c2}g{4,8}.

    python bench/c2_check.py check
    python bench/c2_check.py time --tag v1
    python bench/c2_check.py one --impl paged_c2g4 --batch 32 --ctx 16384
"""
import argparse
import csv
import math
import os
from pathlib import Path

import torch

from bench.bench_decode import PEAK_GBS, quantize_chunked, timeit
from kv4_hopper.cuda import decode_fp4 as df
from kv4_hopper.cuda import decode_fp4_k8 as k8
from kv4_hopper.cuda import merge as mg
from kv4_hopper.cuda.store_fp4 import StoreC2, tables_c2
from kv4_hopper.formats import dequantize, e2m1_decode, e2m1_encode, quantize, unpack_nibbles

HKV, D = 8, 128
SM = 1 / math.sqrt(D)
LOG2E = 1.4426950408889634
SHAPES = "1x16384,1x65536,1x131072,4x32768,8x65536,16x32768,16x131072,32x4096,32x16384,64x16384,128x16384"
F8 = torch.float8_e4m3fn
TINY = torch.finfo(torch.float32).tiny


def rel(a, b):
    return ((a - b).abs().max() / b.abs().max()).item()


# ---- references ---------------------------------------------------------------------------------------------------

def store_ref_c2(v, ts, cuts):
    """Torch emulation of the C2 V store for one sequence: v (HKV, L, D) bf16 written in calls that start at the
    token indices in `cuts` (0 and L included). Returns codes (HKV, L, D) uint8 and scales (HKV, D, ceil(L / 32))
    uint8, with the store's float operations in its order."""
    H, L, _ = v.shape
    ng = (L + 31) // 32
    codes = torch.zeros(H, L, D, dtype=torch.uint8, device=v.device)
    scales = torch.zeros(H, D, ng, dtype=torch.uint8, device=v.device)
    cuts = sorted(set(int(c) for c in cuts) | {0, L})
    for gi in range(ng):
        g0, g1 = 32 * gi, min(32 * gi + 32, L)
        pts = sorted({g0, g1} | {c for c in cuts if g0 < c < g1})
        s = None
        for a, b in zip(pts[:-1], pts[1:]):
            x = v[:, a:b].float()
            st = k8.e4m3_scale(x.abs().amax(1), ts).view(torch.uint8)                         # (H, D)
            sn = st if s is None else torch.maximum(s, st)
            snf = (sn.view(F8).float() * ts).clamp(min=TINY)
            if s is not None:
                so = s.view(F8).float() * ts
                old = codes[:, g0:a]
                rec = e2m1_encode((e2m1_decode(old) * so[:, None, :]) / snf[:, None, :]).to(torch.uint8)
                codes[:, g0:a] = torch.where((sn != s)[:, None, :], rec, old)
            codes[:, a:b] = e2m1_encode(x / snf[:, None, :]).to(torch.uint8)
            s = sn
        scales[:, :, gi] = s
    return codes, scales


def c2_ref(qd, kd, vd, lens, G, splits, nskip=None, round_p=True):
    """FP32 emulation of the C2 kernel's arithmetic order. qd (B, HKV, 8, D) (rows >= G unused), kd / vd
    (B, HKV, S, D) fp32 as the kernel sees them. Per sequence: stages of 256 tokens split as the paged kernel does,
    per (split, warpgroup) an online softmax over the warpgroup's 128 tokens of each stage with P rounded to E4M3 at
    exp2(s - m_running + 8), l from the unrounded P; partials merged. Tokens < nskip[b] are masked. Returns (num, den,
    M) per sequence (num (HKV, G, D), den / M (HKV, G); out = num / den; unshifted units, i.e. without the 2^8)."""
    res = []
    for b, L in enumerate(lens):
        ns = nskip[b] if nskip else 0
        s_all = torch.einsum("hgd,hsd->hgs", qd[b, :, :G], kd[b, :, :L]) * (SM * LOG2E)
        if ns:
            s_all[..., :ns] = -math.inf
        nstb = (L + 255) // 256
        per = (nstb + splits - 1) // splits
        parts = []
        for sp in range(splits):
            stages = range(sp * per, min(nstb, (sp + 1) * per))
            if len(stages) == 0:
                continue
            for wg in range(2):
                m = torch.full((HKV, G), -math.inf, device=qd.device)
                acc = torch.zeros(HKV, G, D, device=qd.device)
                l = torch.zeros(HKV, G, device=qd.device)
                for st in stages:
                    t0 = st * 256 + wg * 128
                    t1 = min(t0 + 128, L)
                    if t0 >= L:
                        continue
                    s = s_all[..., t0:t1]
                    mn = torch.maximum(m, s.amax(-1))
                    fin = mn > -math.inf
                    alpha = torch.where(fin, torch.exp2(m - torch.where(fin, mn, 0)), torch.ones_like(m))
                    p = torch.where(fin[..., None], torch.exp2(s - torch.where(fin, mn, 0)[..., None] + 8.0),
                                    torch.zeros_like(s))
                    p8 = p.to(F8).float() if round_p else p
                    acc = acc * alpha[..., None] + torch.einsum("hgs,hsd->hgd", p8, vd[b, :, t0:t1])
                    l = l * alpha + p.sum(-1)
                    m = mn
                parts.append((m, l, acc))
        M = torch.stack([x[0] for x in parts]).amax(0)
        num = sum(torch.exp2(torch.where(x[0] > -math.inf, x[0] - M, -math.inf))[..., None] * x[2] for x in parts)
        den = sum(torch.exp2(torch.where(x[0] > -math.inf, x[0] - M, -math.inf)) * x[1] for x in parts)
        res.append((num / 256.0, den / 256.0, M))
    return res


def c2_ref_hw(q8v, qs, kcv, ksv, ts_k, vcv, vsv, lens, G, splits, F=None, nskip=None):
    """11-22: the emulation of c2_ref with the kernel's own operands and a model of the FP8 wgmma's accumulation.
    q8v (B, HKV, 8, D): E4M3 values of q / qs; qs (B, HKV); kcv (B, HKV, S, D): E2M1 values of K, ksv (B, HKV, S, 4): K's
    E4M3 scales per 32 dims, ts_k; vcv (B, HKV, S, D): E2M1 values of V, vsv (B, HKV, S // 32, D): V's E4M3 scales x
    ts_v. Every wgmma sums 32 exact products (QK: 32 dims, PV: 32 tokens) from a zeroed accumulator; F = the fraction
    bits it keeps, modelled as aligning the 32 products to the largest one's exponent and truncating each below
    2^(e_max - F) (Khattak & Mikaitis 2512.07004 report ~13 bits, truncating, for H100/H200 FP8; F=None: exact). The
    per-block scales are applied in FP32 after the MMA, as in the kernel. Float64 otherwise. Returns as c2_ref."""
    def tsum(x, dim):
        if F is None:
            return x.sum(dim)
        ulp = torch.exp2(torch.floor(torch.log2(x.abs().amax(dim, keepdim=True).clamp(min=1e-300))) - F)
        return (torch.trunc(x / ulp) * ulp).sum(dim)
    res = []
    for b, L in enumerate(lens):
        ns = nskip[b] if nskip else 0
        qv = q8v[b, :, :G].double().reshape(HKV, G, 4, 32)
        kv = kcv[b, :, :L].double().reshape(HKV, L, 4, 32)
        blk = tsum(qv[:, :, None] * kv[:, None], -1)                                     # (HKV, G, L, 4)
        s_all = (blk * ksv[b, :, :L].double()[:, None]).sum(-1) * (qs[b].double()[:, None, None] * ts_k * SM * LOG2E)
        if ns:
            s_all[..., :ns] = -math.inf
        nstb = (L + 255) // 256
        per = (nstb + splits - 1) // splits
        parts = []
        for sp in range(splits):
            stages = range(sp * per, min(nstb, (sp + 1) * per))
            if len(stages) == 0:
                continue
            for wg in range(2):
                m = torch.full((HKV, G), -math.inf, device=q8v.device, dtype=torch.float64)
                acc = torch.zeros(HKV, G, D, device=q8v.device, dtype=torch.float64)
                l = torch.zeros(HKV, G, device=q8v.device, dtype=torch.float64)
                for st in stages:
                    t0 = st * 256 + wg * 128
                    t1 = min(t0 + 128, L)
                    if t0 >= L:
                        continue
                    s = s_all[..., t0:t1]
                    mn = torch.maximum(m, s.amax(-1))
                    fin = mn > -math.inf
                    alpha = torch.where(fin, torch.exp2(m - torch.where(fin, mn, 0)), torch.ones_like(m))
                    p = torch.where(fin[..., None], torch.exp2(s - torch.where(fin, mn, 0)[..., None] + 8.0),
                                    torch.zeros_like(s))
                    p8 = p.float().to(F8).double()
                    nb = (t1 - t0 + 31) // 32
                    pad = nb * 32 - (t1 - t0)
                    pp = torch.nn.functional.pad(p8, (0, pad)).reshape(HKV, G, nb, 32)
                    vc = torch.nn.functional.pad(vcv[b, :, t0:t1].double(), (0, 0, 0, pad)).reshape(HKV, nb, 32, D)
                    blkv = tsum(pp[..., None] * vc[:, None], 3)                             # (HKV, G, nb, D)
                    contrib = (blkv * vsv[b, :, t0 // 32: t0 // 32 + nb].double()[:, None]).sum(2)
                    acc = acc * alpha[..., None] + contrib
                    l = l * alpha + p.sum(-1)
                    m = mn
                parts.append((m, l, acc))
        M = torch.stack([x[0] for x in parts]).amax(0)
        num = sum(torch.exp2(torch.where(x[0] > -math.inf, x[0] - M, -math.inf))[..., None] * x[2] for x in parts)
        den = sum(torch.exp2(torch.where(x[0] > -math.inf, x[0] - M, -math.inf)) * x[1] for x in parts)
        res.append(((num / 256.0).float(), (den / 256.0).float(), M.float()))
    return res


def hw_operands(kq, cq, sq, ts_v, q8, qs):
    """The kernel's operands for c2_ref_hw: from K (nvfp4_g32 QTensor), V (quantize_v_c2 codes / scales), q8 / qs
    (prep_q8)."""
    B, H = cq.shape[:2]
    kcv = e2m1_decode(unpack_nibbles(kq.data)).float()
    ksv = kq.scales.view(F8).float()
    vcv = e2m1_decode(cq).float()
    vsv = sq.view(F8).float().transpose(2, 3) * ts_v
    return (q8.view(F8).float(), qs.reshape(B, H), kcv, ksv, kq.tensor_scale, vcv, vsv)


def finish(res, sinks=None):
    """res of c2_ref -> (B, HKV, G, D); sinks: per sequence None or (q (HKV, G, D) fp32, sk (HKV, 4, D), sv) added as
    the merge does (scores from q, weights exp2(sb - M))."""
    outs = []
    for b, (num, den, M) in enumerate(res):
        if sinks and sinks[b] is not None:
            q, sk, sv = sinks[b]
            sb = torch.einsum("hgd,hjd->hgj", q, sk) * (SM * LOG2E)
            M2 = torch.maximum(M, sb.amax(-1))
            w = torch.exp2(M - M2)
            ws = torch.exp2(sb - M2[..., None])
            num = num * w[..., None] + torch.einsum("hgj,hjd->hgd", ws, sv)
            den = den * w + ws.sum(-1)
        outs.append(num / den[..., None])
    return torch.stack(outs)


# ---- check --------------------------------------------------------------------------------------------------------

def diag_vscale(pages, ref, bt, lens, v, ts_v, nmax=4):
    """11-22: where a C2 V scale byte written by the store differs from the reference. Prints the first few with the
    group's input amax, so a rounding difference (one E4M3 step) is told apart from a layout or ownership bug."""
    inv = {p: (i // D, i % D) for i, p in enumerate(k8.c2_vscale_pos().tolist())}   # byte -> (group, channel)

    def f8(x):
        return float(torch.tensor([x], dtype=torch.uint8).view(torch.float8_e4m3fn).float())
    out = []
    for b, L in enumerate(lens):
        n = (L + 63) // 64
        ids = bt[b, :n].long()
        idx = (pages[ids][..., 8704:] != ref[ids][..., 8704:]).nonzero()
        for row in idx[:nmax]:
            pi, h, byte = (int(x) for x in row)
            if byte not in inv:
                out.append(f"  b{b} page{pi} h{h} byte{byte}: unused scale byte")
                continue
            gi, ch = inv[byte]
            t0, t1 = pi * 64 + 32 * gi, min(pi * 64 + 32 * gi + 32, L)
            x = v[b, h, t0:t1, ch].float()
            am = x.abs().amax().item() if t1 > t0 else 0.0
            sg, sr = int(pages[ids[pi], h, 8704 + byte]), int(ref[ids[pi], h, 8704 + byte])
            out.append(f"  b{b} pg{pi} h{h} tok{t0}..{t1} ch{ch} g{gi}: store 0x{sg:02x} ({f8(sg):g}) ref 0x{sr:02x} "
                       f"({f8(sr):g}) amax {am:.6g} amax/6/ts {am / 6 / ts_v:.6g}")
        if len(idx):
            break
    return out


_POS = []


def live_mask(L, n):
    """(n, 9216) bool: the bytes of a sequence's n pages that the C2 store defines once L tokens are written."""
    if not _POS:
        _POS.extend([tables_c2()[4], k8.c2_vscale_pos()])
    kspos, vpos = _POS
    m = torch.zeros(n, k8.PAGE_BYTES, dtype=torch.bool)
    for pi in range(n):
        lp = min(64, L - 64 * pi)
        m[pi, : lp * 64] = True
        for o in range(lp):
            for gq in range(4):
                m[pi, 4096 + int(kspos[o * 4 + gq])] = True
        for gi in range(2):
            if 32 * gi < lp:
                w = torch.arange(1024)
                ws = w[(w % 4) // 2 == gi]
                for byte in range(4):
                    m[pi, 4608 + 4 * ws + byte] = True
                m[pi, 8704 + vpos[gi * 128: gi * 128 + 128]] = True
    return m.cuda()


def store_checks():
    ok = True
    torch.manual_seed(0)
    lens = [320, 1000, 64, 37, 513]
    B, S = len(lens), 1024
    off = torch.randn(1, HKV, 1, D, device="cuda") * 2
    off[..., 7] = 30.0
    k = (torch.randn(B, HKV, S, D, device="cuda") + off).to(torch.bfloat16)
    vg = (torch.randn(B, HKV, S, D, device="cuda") * 0.5).to(torch.bfloat16)
    ramp = torch.linspace(0.2, 3.0, S, device="cuda")[None, None, :, None] ** 2           # magnitude grows along tokens
    vr = (torch.randn(B, HKV, S, D, device="cuda") * ramp).to(torch.bfloat16)
    # 1. format
    for name, v in (("gauss", vg), ("ramp", vr)):
        fq = quantize(v.float(), "nvfp4_t32")
        c, s = k8.quantize_v_c2(v, fq.tensor_scale)
        # formats.py divides by Python scalars (PyTorch: multiply by the reciprocal), quantize_v_c2 as the store does
        # (IEEE): they may differ at exact E4M3 ties only, by one step; codes must agree wherever the scales agree
        ds = (s.int() - fq.scales.int()).abs()
        same = (ds == 0).permute(0, 1, 3, 2).repeat_interleave(32, dim=2)                  # (B, HKV, S, D)
        fc = unpack_nibbles(fq.data).transpose(-1, -2)
        good = int(ds.max()) <= 1 and (ds > 0).float().mean().item() < 1e-2 and torch.equal(c[same], fc[same])
        ok &= good
        print(f"C2 format {name}: quantize_v_c2 vs formats nvfp4_t32: {int((ds > 0).sum())} of {ds.numel()} scales "
              f"differ (max {int(ds.max())} step: ties), codes equal elsewhere -> {'ok' if good else 'FAIL'}", flush=True)
    # 2. store
    gen = torch.Generator().manual_seed(1)
    for vname, v in (("gauss", vg), ("ramp", vr)):
        ts_v = v.float().abs().amax().item() / (6 * 448)
        cq_full, sq_full = k8.quantize_v_c2(v, ts_v, lens)                             # prefill reference
        errs = {}
        for rot, smooth in ((False, False), (True, False), (True, True)):
            if vname == "ramp" and (rot or smooth):
                continue
            kf = "nvfp4_g32_h" if rot else "nvfp4_g32"
            mu = k[:, :, :512].float().mean((0, 2)) if smooth else None
            kin = k.float() - mu[None, :, None] if smooth else k.float()
            kq = quantize(kin, kf)
            kc, _, _ = k8.args_for_c2(kq, ts_v, SM)
            st = StoreC2("cuda", kq.tensor_scale, ts_v, rot_k=rot)
            for mode in ("prefill", "decode", "chunked"):
                if (rot or smooth) and mode != "prefill":
                    continue
                cuts = []
                for b, L in enumerate(lens):
                    if mode == "prefill":
                        cuts.append([0, L])
                    elif mode == "decode":
                        p0 = max(1, L - 70 - 13 * b)
                        cuts.append([0, p0] + list(range(p0 + 1, L + 1)))
                    else:
                        c, x = [0], 0
                        while x < L:
                            x = min(L, x + int(torch.randint(1, 101, (1,), generator=gen)))
                            c.append(x)
                        cuts.append(c)
                if mode == "prefill":
                    cq, sq = cq_full, sq_full
                else:
                    cq, sq = torch.zeros_like(cq_full), torch.zeros_like(sq_full)
                    for b, L in enumerate(lens):
                        c, s = store_ref_c2(v[b, :, :L], ts_v, cuts[b])
                        cq[b, :, :L], sq[b, :, :, : s.shape[-1]] = c, s
                ref, bt, sl = k8.pack_pages_c2(kc, cq, sq, lens, poison=False, shuffle=True)
                pages = torch.full_like(ref, 0xAB)
                # calls: round r writes, for every sequence, its r-th chunk (sequences interleaved in one batch)
                rounds = max(len(c) - 1 for c in cuts)
                for r in range(rounds):
                    bi, ti = [], []
                    for b in range(B):
                        if r + 1 < len(cuts[b]):
                            for t in range(cuts[b][r], cuts[b][r + 1]):
                                bi.append(b), ti.append(t)
                    bi = torch.tensor(bi, device="cuda")
                    ti = torch.tensor(ti, device="cuda")
                    st(k[bi, :, ti], v[bi, :, ti], bt[bi, ti // 64].long() * 64 + ti % 64, pages, mu)
                diff = torch.zeros(4, dtype=torch.long)
                nb = 0
                for b, L in enumerate(lens):
                    n = (L + 63) // 64
                    ids = bt[b, :n].long()
                    lm = live_mask(L, n)
                    d = (pages[ids] != ref[ids]) & lm[:, None, :]
                    nb += int(lm.sum()) * HKV
                    for i, (a, e) in enumerate(((0, 4096), (4096, 4608), (4608, 8704), (8704, 9216))):
                        diff[i] += int(d[..., a:e].sum())
                kfrac = (diff[0] + diff[1]).item() / nb
                vgood = diff[2] == 0 and diff[3] == 0
                kgood = (diff[0] + diff[1]) == 0 if not rot else kfrac < 1e-3
                # V error against the true V (dequantized reference = what the store wrote, since bit-exact)
                vd = k8.dequant_v_c2(cq, sq, ts_v)
                e2 = sum(((vd[b, :, :L] - v[b, :, :L].float()) ** 2).sum().item() for b, L in enumerate(lens))
                n2 = sum((v[b, :, :L].float() ** 2).sum().item() for b, L in enumerate(lens))
                errs[mode] = math.sqrt(e2 / n2)
                # dequant (continuation prefill) of sequence 1
                kd_c, vd_c = st.dequant(pages, bt[1, : (lens[1] + 63) // 64], lens[1])
                kr = dequantize(kq).float()[1].transpose(0, 1)[: lens[1]]
                dk, dv = rel(kd_c.float(), kr), rel(vd_c.float(), vd[1].transpose(0, 1)[: lens[1]])
                good = bool(vgood) and bool(kgood) and dk < 1e-2 and dv < 1e-2
                ok &= good
                if diff[3]:
                    print("\n".join(diag_vscale(pages, ref, bt, lens, v, ts_v)), flush=True)
                print(f"C2 store V={vname} rot={rot} mean={smooth} {mode:8s}: differing live bytes K codes/K sc/V codes/"
                      f"V sc {diff.tolist()} (K frac {kfrac:.1e}); V rel rms err {errs[mode]:.4e}; dequant K {dk:.1e} "
                      f"V {dv:.1e} -> {'ok' if good else 'FAIL'}", flush=True)
        print(f"C2 store V={vname}: V rel rms err decode / prefill {errs['decode'] / errs['prefill']:.3f}, "
              f"chunked / prefill {errs['chunked'] / errs['prefill']:.3f} (running-max re-encoding cost)", flush=True)
    # emulation sanity: one call == quantize_v_c2
    c, s = store_ref_c2(vg[1, :, : lens[1]], 0.01, [0, lens[1]])
    c2_, s2_ = k8.quantize_v_c2(vg[1:2, :, :1024], 0.01, [lens[1]])
    good = torch.equal(c, c2_[0, :, : lens[1]]) and torch.equal(s, s2_[0, :, :, : s.shape[-1]])
    ok &= good
    print(f"C2 store emulation, one call == quantize_v_c2: {'ok' if good else 'FAIL'}", flush=True)
    return ok


def make_case(lens, G, seed=1, S=None, vmean=0.0, kstrong=True):
    """Random q / K / V, quantized: K nvfp4_g32 (unrotated), V C2 (per-sequence lengths), q bf16. vmean shifts V off
    zero: the attention output is then O(vmean) instead of an average of zero-mean values that nearly cancels.
    kstrong (C1's check data): one K channel +8 and one sequence's q x 6, i.e. large, spread scores. The QK step runs on
    FP8 wgmma whose 32-term sums keep ~13 fraction bits (FP22, SageAttention2); the FP32 emulation does not model
    that, and with large scores the ~1e-3 score errors flip E4M3 roundings of P (one step = 1/16). kstrong=False keeps
    scores O(1), the case where the emulation must match closely."""
    B = len(lens)
    S = S or (max(lens) + 255) // 256 * 256
    torch.manual_seed(seed)
    k = torch.randn(B, HKV, S, D, device="cuda")
    v = torch.randn(B, HKV, S, D, device="cuda") * 0.5 + vmean
    q = torch.randn(B, HKV * G, D, device="cuda", dtype=torch.bfloat16)
    if kstrong:
        k[..., 5] += 8.0
        q[1 % B] *= 6.0
    kq = quantize(k, "nvfp4_g32")
    ts_v = v.abs().amax().item() / (6 * 448)
    cq, sq = k8.quantize_v_c2(v, ts_v, lens)
    kd = dequantize(kq, rotate_back=False).float()
    vd = k8.dequant_v_c2(cq, sq, ts_v)
    return k, v, q, kq, ts_v, cq, sq, kd, vd


FBITS = [None]  # the fraction-bit model of the FP8 wgmma accumulation fitted in decode_checks (used by e2e_check)


def ulps(out, ref, floor=0.05):
    """Max |out - ref| in units of one BF16 ulp of ref (8 significant bits), over elements with |ref| > floor x
    max|ref| (near-zero outputs have meaningless ulps). The kernel's output passes through a bf16 merge, so a kernel
    that matches its FP32 emulation exactly shows <= 0.5 ulp, and a rounding near a bf16 tie <= 1."""
    m = ref.abs() > floor * ref.abs().max()
    u = torch.exp2(torch.floor(torch.log2(ref.abs().clamp(min=1e-30))) - 7)
    return ((out - ref).abs() / u)[m].max().item()


def decode_checks():
    """Returns (structural, precise). structural: every case within 1.2e-2 (max abs err / max |ref|) of the emulation
    with the kernel's operands (c2_ref_hw, exact accumulation), no NaN: a layout / scale / masking bug gives errors far
    above that. precise: the benign-K cases (scores O(1), flat rows; incl. sinks and store -> decode in their
    functions) within 1 BF16 ulp of that emulation (the output passes a bf16 merge). Strong-K cases (C1's data: peaked
    rows) only structural: there a near-tie E4M3 rounding of P that flips between the kernel's fp32 and the
    emulation's float64 scores moves a large weight by 1/16, which no emulation reproduces bit for bit.
    History (docs/c2_log.md): 5-7e-3 against the old emulation was its fp16 q (half of it) plus bf16 output rounding;
    a truncating-accumulation model (fit printed below) explains nothing (F >= 13 == exact)."""
    ok_s = ok_p = True
    lens = [300, 1000, 64, 2304, 257, 33]
    B = len(lens)
    # fit F on one case
    k, v, q, kq, ts_v, cq, sq, kd, vd = make_case(lens, 4, vmean=2.0, kstrong=False)
    kc, smul, omul = k8.args_for_c2(kq, ts_v, SM)
    pages, bt, sl = k8.pack_pages_c2(kc, cq, sq, lens, poison=True, shuffle=True)
    q8, qs, qd = k8.ext().prep_q8(mg.prep_q_rot(q, HKV, False))
    out = mg.ext().merge(*k8.decode_paged_c2(pages, bt, sl, q8, qs, smul, omul, 1, 4)).float().reshape(B, HKV, 4, D)
    hw = hw_operands(kq, cq, sq, ts_v, q8, qs)
    sweep = {F: rel(out, finish(c2_ref_hw(*hw, lens, 4, 1, F=F))) for F in (None, 16, 14, 13, 12, 11, 10, 9)}
    FBITS[0] = min(sweep, key=sweep.get)
    print("C2 FP8-accumulation model fit (G=4, benign K, V+2, splits 1), max rel err kernel vs emulation per kept "
          "fraction bits F: " + ", ".join(f"F={F} {e:.2e}" for F, e in sweep.items()) + f" -> F* = {FBITS[0]}",
          flush=True)
    for G in (4, 8):
        for vmean, kstrong in ((0.0, True), (2.0, True), (2.0, False)):
            k, v, q, kq, ts_v, cq, sq, kd, vd = make_case(lens, G, vmean=vmean, kstrong=kstrong)
            kc, smul, omul = k8.args_for_c2(kq, ts_v, SM)
            pages, bt, sl = k8.pack_pages_c2(kc, cq, sq, lens, poison=True, shuffle=True)
            q8, qs, qd = k8.ext().prep_q8(mg.prep_q_rot(q, HKV, False))
            hw = hw_operands(kq, cq, sq, ts_v, q8, qs)
            for sp in (1, 4):
                out = mg.ext().merge(*k8.decode_paged_c2(pages, bt, sl, q8, qs, smul, omul, sp, G)).float().reshape(
                    B, HKV, G, D)
                ref = finish(c2_ref_hw(*hw, lens, G, sp, F=None))
                e0, u0 = rel(out, ref), ulps(out, ref)
                ex = rel(out, finish(c2_ref(qd.float(), kd, vd, lens, G, sp, round_p=False)))
                nan = bool(torch.isnan(out).any())
                good = e0 < 1.2e-2 and not nan and (kstrong or u0 <= 1.0)
                ok_s &= e0 < 1.2e-2 and not nan
                ok_p &= kstrong or u0 <= 1.0
                print(f"C2 paged decode G={G} vmean={vmean} kstrong={kstrong} splits={sp}: vs emulation max rel err "
                      f"{e0:.2e} (bar 1.2e-2), {u0:.2f} bf16 ulp (bar 1{' n/a: strong K' if kstrong else ''}); vs "
                      f"unrounded-P ref {ex:.2e}; NaN {nan} -> {'ok' if good else 'FAIL'}", flush=True)
        k, v, q, kq, ts_v, cq, sq, kd, vd = make_case(lens, G, vmean=2.0, kstrong=False)
        kc, smul, omul = k8.args_for_c2(kq, ts_v, SM)
        pages, bt, sl = k8.pack_pages_c2(kc, cq, sq, lens, poison=True, shuffle=True)
        qh = mg.prep_q_rot(q, HKV, False)
        q8, qs, qd = k8.ext().prep_q8(qh)
        hw = hw_operands(kq, cq, sq, ts_v, q8, qs)
        # sinks: seq 0, 3, 5 valid (5: one stage, the head stage is also the tail); seq 1 stale owner (invalid);
        # others unmapped; then timing mode (no owner array: seq 1 valid too)
        P = 8
        slots = {0: 2, 3: 5, 1: 6, 5: 7}
        smap = torch.full((pages.shape[0] + 8,), -1, dtype=torch.int32, device="cuda")
        owner = torch.full((P,), -1, dtype=torch.int32, device="cuda")
        sk = torch.zeros(P, HKV, 4, D, dtype=torch.bfloat16, device="cuda")
        sv = torch.zeros_like(sk)
        for b, slot in slots.items():
            smap[bt[b, 0]] = slot
            owner[slot] = bt[b, 0] if b != 1 else bt[b, 0] + 1000
            sk[slot] = k[b, :, :4].to(torch.bfloat16)
            sv[slot] = v[b, :, :4].to(torch.bfloat16)
        qf = q.float().reshape(B, HKV, G, D)
        for timing in (False, True):
            own = torch.empty(0, dtype=torch.int32, device="cuda") if timing else owner
            valid = [b in (0, 3, 5) or (timing and b == 1) for b in range(B)]
            for sp in (1, 4):
                o, ml = k8.decode_paged_c2(pages, bt, sl, q8, qs, smul, omul, sp, G, smap, own, 4)
                out = k8.ext().merge_sink_pool_c2(o, ml, q, bt, smap, own, sk, sv, G, SM * LOG2E,
                                                  k8.P_SHIFT_C2).float().reshape(B, HKV, G, D)
                ns = [4 if valid[b] else 0 for b in range(B)]
                sinks = [(qf[b], sk[slots[b]].float(), sv[slots[b]].float()) if valid[b] else None for b in range(B)]
                ref = finish(c2_ref_hw(*hw, lens, G, sp, F=None, nskip=ns), sinks)
                e0, u0 = rel(out, ref), ulps(out, ref)
                nan = bool(torch.isnan(out).any())
                good = e0 < 1.2e-2 and u0 <= 1.0 and not nan
                ok_s &= e0 < 1.2e-2 and not nan
                ok_p &= u0 <= 1.0
                print(f"C2 paged decode + BF16 sinks G={G} splits={sp} timing={timing}: max rel err {e0:.2e}, "
                      f"{u0:.2f} bf16 ulp, NaN {nan} -> {'ok' if good else 'FAIL'}", flush=True)
    return ok_s, ok_p


def e2e_check():
    lens = [320, 1000, 64, 37]
    B = len(lens)
    k, v, q, _, ts_v, _, _, _, _ = make_case(lens, 4, seed=3, S=1024, vmean=2.0, kstrong=False)
    kb, vb = k.to(torch.bfloat16), v.to(torch.bfloat16)
    # the reference from the bf16 inputs the store sees
    kq = quantize(kb.float(), "nvfp4_g32")
    cq, sq = k8.quantize_v_c2(vb, ts_v, lens)
    kd, vd = dequantize(kq, rotate_back=False).float(), k8.dequant_v_c2(cq, sq, ts_v)
    kc, _, _ = k8.args_for_c2(kq, ts_v, SM)
    _, bt, sl = k8.pack_pages_c2(kc, cq, sq, lens, poison=False, shuffle=True)
    pages = torch.full((bt.max().item() + 8, HKV, k8.PAGE_BYTES), 0xAB, dtype=torch.uint8, device="cuda")
    st = StoreC2("cuda", kq.tensor_scale, ts_v, rot_k=False)
    for b in range(B):
        t = torch.arange(lens[b], device="cuda")
        st(kb[b].transpose(0, 1)[: lens[b]].contiguous(), vb[b].transpose(0, 1)[: lens[b]].contiguous(),
           bt[b, t // 64].long() * 64 + t % 64, pages)
    qh = mg.prep_q_rot(q, HKV, False)
    q8, qs, qd = k8.ext().prep_q8(qh)
    o, ml = k8.decode_paged_c2(pages, bt, sl, q8, qs, *st.decode_args(SM), 4, 4)
    out = mg.ext().merge(o, ml).float().reshape(B, HKV, 4, D)
    hw = hw_operands(kq, cq, sq, ts_v, q8, qs)
    ref = finish(c2_ref_hw(*hw, lens, 4, 4, F=None))
    e0, u0 = rel(out, ref), ulps(out, ref)
    good = e0 < 1.2e-2 and u0 <= 1.0 and not bool(torch.isnan(out).any())
    print(f"C2 store -> paged decode: max rel err {e0:.2e}, {u0:.2f} bf16 ulp -> {'ok' if good else 'FAIL'}",
          flush=True)
    return good


# ---- speed --------------------------------------------------------------------------------------------------------

def make_impls(b, s, G, impls=("paged_nvfp4", "paged_k8", "paged_c2"), seed=0):
    """Closures fn(splits, merge=True) for paged NVFP4 / K8 / C2 on the same random q / K / V (shuffled pages)."""
    torch.manual_seed(seed)
    q = torch.randn(b, HKV * G, D, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(b, HKV, s, D, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    lens = [s] * b
    qh = mg.prep_q_rot(q, HKV, False)
    ef, ek, em = df.ext(), k8.ext(), mg.ext()
    q8, qs, _ = ek.prep_q8(qh)
    fns = {}
    if "paged_nvfp4" in impls:
        kq, vq = quantize_chunked(k, "nvfp4", chunk=1), quantize_chunked(v, "nvfp4", chunk=1)
        c, smul, omul, nbk, nbv, _ = df.args_for(kq, vq, SM)
        pg, bt, sl = df.pack_pages(c, lens, poison=False, shuffle=True)
        del c, kq, vq

        def nv(sp, merge=True, pg=pg, bt=bt, sl=sl, smul=smul, omul=omul, nbk=nbk, nbv=nbv):
            r = ef.decode_fp4_paged(pg, bt, sl, qh, smul, omul, nbk, nbv, sp, False, 0, G)
            return em.merge(*r) if merge else r
        fns["paged_nvfp4"] = nv
    kq8 = quantize_chunked(k, "nvfp4_g32", chunk=1)
    if "paged_k8" in impls:
        vq = quantize_chunked(v, "nvfp4", chunk=1)
        c8, smul8, omul8 = k8.args_for(kq8, vq, SM)
        pg8, bt8, sl8 = k8.pack_pages_k8(c8, lens, poison=False, shuffle=True)
        del c8, vq

        def kk(sp, merge=True, pg8=pg8, bt8=bt8, sl8=sl8, smul8=smul8, omul8=omul8):
            r = ek.decode_k8_paged(pg8, bt8, sl8, q8, qs, smul8, omul8, sp, G)
            return em.merge(*r) if merge else r
        fns["paged_k8"] = kk
    if "paged_c2" in impls:
        ts_v = v.abs().amax().float().item() / (6 * 448)
        cq, sq = k8.quantize_v_c2(v, ts_v)
        kc, smulc, omulc = k8.args_for_c2(kq8, ts_v, SM)
        pgc, btc, slc = k8.pack_pages_c2(kc, cq, sq, lens, poison=False, shuffle=True)
        del cq, sq, kc

        def c2(sp, merge=True, pgc=pgc, btc=btc, slc=slc, smulc=smulc, omulc=omulc):
            r = k8.decode_paged_c2(pgc, btc, slc, q8, qs, smulc, omulc, sp, G)
            return em.merge(*r) if merge else r
        fns["paged_c2"] = c2
    del kq8, k, v
    torch.cuda.empty_cache()
    return fns, q


def xqa_times(q, b, s, pages=(16, 32, 64, 128)):
    """XQA FP8 (TRT-LLM via FlashInfer) as bench/xqa_compare.py calls it; {page: ms}."""
    from flashinfer.decode import xqa_batch_decode_with_kv_cache
    torch.manual_seed(0)
    k8_ = torch.randn(b, HKV, s, D, device="cuda", dtype=torch.bfloat16).to(F8)
    v8_ = torch.randn(b, HKV, s, D, device="cuda", dtype=torch.bfloat16).to(F8)
    ws = torch.zeros(512 * 2**20, dtype=torch.uint8, device="cuda")
    out, res = torch.empty(b, HKV * 4, D, dtype=torch.bfloat16, device="cuda"), {}
    for page in pages:
        if s % page:
            continue
        kp = k8_.reshape(b, HKV, s // page, page, D).permute(0, 2, 1, 3, 4).reshape(-1, HKV, page, D).contiguous()
        vp = v8_.reshape(b, HKV, s // page, page, D).permute(0, 2, 1, 3, 4).reshape(-1, HKV, page, D).contiguous()
        bt = torch.arange(b * (s // page), dtype=torch.int32, device="cuda").reshape(b, s // page)
        sl = torch.full((b,), s, dtype=torch.uint32, device="cuda")

        def run():
            return xqa_batch_decode_with_kv_cache(q, (kp, vp), ws, bt, sl, s, bmm1_scale=SM, bmm2_scale=1.0, out=out,
                                                  kv_layout="HND")
        try:
            run()
            torch.cuda.synchronize()
            res[page] = timeit(run)
        except Exception as ex:  # noqa: BLE001
            print(f"xqa page {page} failed: {str(ex).splitlines()[0][:160]}", flush=True)
        del kp, vp
    del k8_, v8_, ws
    torch.cuda.empty_cache()
    return res


def time_mode(args):
    gpu = torch.cuda.get_device_name()
    peak = next((v for kk, v in PEAK_GBS.items() if kk in gpu), float("nan"))
    commit = os.environ.get("KV4_COMMIT", "unset")
    print(gpu, "commit", commit, flush=True)
    rows, table = [], []
    for G in (4, 8):
        for shape in args.shapes.split(","):
            b, s = map(int, shape.split("x"))
            if G == 8 and b * s > 32 * 16384:
                continue
            splits = [sp for sp in (1, 2, 4, 8, 16, 32, 64) if s % (sp * 256) == 0 and sp * HKV * b <= 32768]
            fns, q = make_impls(b, s, G)
            best = {}
            for impl, fn in fns.items():
                best[impl] = min((timeit(lambda: fn(sp)), sp) for sp in splits)
            del fns
            torch.cuda.empty_cache()
            xq = xqa_times(q, b, s) if G == 4 else {}
            nb = b * HKV * s * 144  # page bytes per token and head (all three paged formats use 9216-byte pages)
            for impl, (t, sp) in best.items():
                rows.append(dict(gpu=gpu, commit=commit, tag=args.tag, G=G, impl=impl, config=f"splits={sp}", batch=b,
                                 ctx=s, ms=f"{t:.4f}", gbs=f"{nb / t / 1e6:.0f}", peak_frac=f"{nb / t / 1e6 / peak:.3f}"))
            for page, t in xq.items():
                nx = b * HKV * s * 256
                rows.append(dict(gpu=gpu, commit=commit, tag=args.tag, G=G, impl=f"xqa_fp8_p{page}", config="",
                                 batch=b, ctx=s, ms=f"{t:.4f}", gbs=f"{nx / t / 1e6:.0f}",
                                 peak_frac=f"{nx / t / 1e6 / peak:.3f}"))
            tn, tk, tc = best["paged_nvfp4"][0], best["paged_k8"][0], best["paged_c2"][0]
            xb = min(xq.values()) if xq else float("nan")
            xp = min(xq, key=xq.get) if xq else 0
            table.append((G, b, s, tn, tk, tc, xb, xp))
            print(f"RESULT G={G} B={b} S={s} nvfp4 {tn:.4f} (sp {best['paged_nvfp4'][1]}) k8 {tk:.4f} "
                  f"(sp {best['paged_k8'][1]}) c2 {tc:.4f} (sp {best['paged_c2'][1]}) xqa {xb:.4f} (p{xp})  "
                  f"k8/c2 {tk / tc:.3f} nvfp4/c2 {tn / tc:.3f} xqa/c2 {xb / tc:.3f}", flush=True)
    gtag = next((kk for kk in PEAK_GBS if kk in gpu), gpu.replace(" ", "_"))
    out = Path(__file__).resolve().parent.parent / "results" / f"c2_speed_{gtag}_{args.tag}.csv"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", out, flush=True)
    print("\n G  shape        nvfp4      k8      c2     xqa   k8/c2  nvfp4/c2  xqa/c2  xqa/k8")
    for G, b, s, tn, tk, tc, xb, xp in table:
        print(f" {G}  {b:3d}x{s:<7d} {tn:7.4f} {tk:7.4f} {tc:7.4f} {xb:7.4f}  {tk / tc:6.3f}  {tn / tc:7.3f}  "
              f"{xb / tc:6.3f}  {xb / tk:6.3f}", flush=True)


def small_mode(args):
    """11-22: where C2 loses at small batch in `vllm bench forward` (job 12063778: k8 / c2 0.93 at B = 1, 1.01-1.02 at
    B >= 32). Same process, same node, K8 vs C2, Llama heads (G = 4), S = 16K, the plugin's split rule. Times each
    piece of the plugin's decode step separately (us): the decode kernel + plain merge; the decode kernel with the
    sink lookup (timing mode: every sequence mapped) + the sink merge (merge.cu merge_sink_pool for K8,
    merge_sink_pool_c2 for C2); the store of one new token per sequence at group offset 31 and 0 (pages prefilled)."""
    from kv4_hopper.cuda.store_fp4 import StoreK8
    print(torch.cuda.get_device_name(), "commit", os.environ.get("KV4_COMMIT", "unset"), flush=True)
    s, G = 16384, 4
    em = mg.ext()
    for b in (1, 8, 32):
        sp = max(1, min(16, (2 * 132) // (b * HKV)))
        fns, q = make_impls(b, s, G, impls=("paged_k8", "paged_c2"))
        r = {}
        r["k8 decode+merge"] = timeit(lambda: fns["paged_k8"](sp))
        r["c2 decode+merge"] = timeit(lambda: fns["paged_c2"](sp))
        # sink path in timing mode, as KV4_SINK_TIMING in vllm bench forward
        pg8, bt8, sl8, smul8, omul8 = fns["paged_k8"].__defaults__[1:6]  # (defaults: merge, then the bound tensors)
        pgc, btc, slc, smulc, omulc = fns["paged_c2"].__defaults__[1:6]
        qh = mg.prep_q_rot(q, HKV, False)
        q8, qs, _ = k8.ext().prep_q8(qh)
        P = b
        e = torch.empty(0, dtype=torch.int32, device="cuda")
        sk = torch.zeros(P, HKV, 4, D, dtype=torch.bfloat16, device="cuda")
        smap8 = torch.full((pg8.shape[0] + 8,), -1, dtype=torch.int32, device="cuda")
        smap8[bt8[:, 0].long()] = torch.arange(b, dtype=torch.int32, device="cuda")
        smapc = torch.full((pgc.shape[0] + 8,), -1, dtype=torch.int32, device="cuda")
        smapc[btc[:, 0].long()] = torch.arange(b, dtype=torch.int32, device="cuda")
        r["k8 decode+sink merge"] = timeit(lambda: em.merge_sink_pool(
            *k8.ext().decode_k8_paged(pg8, bt8, sl8, q8, qs, smul8, omul8, sp, G), q, qh, bt8, smap8, e, sk, sk, sk, sk,
            G, SM * LOG2E, 1.0, 1.0, mg.P_SHIFT))
        r["c2 decode(sink mask)+sink merge"] = timeit(lambda: k8.ext().merge_sink_pool_c2(
            *k8.decode_paged_c2(pgc, btc, slc, q8, qs, smulc, omulc, sp, G, smapc, e, 4), q, btc, smapc, e, sk, sk, G,
            SM * LOG2E, k8.P_SHIFT_C2))
        r["c2 decode(sink mask) only"] = timeit(lambda: k8.decode_paged_c2(pgc, btc, slc, q8, qs, smulc, omulc, sp, G,
                                                                           smapc, e, 4))
        r["c2 decode only"] = timeit(lambda: k8.decode_paged_c2(pgc, btc, slc, q8, qs, smulc, omulc, sp, G))
        r["k8 decode only"] = timeit(lambda: k8.ext().decode_k8_paged(pg8, bt8, sl8, q8, qs, smul8, omul8, sp, G))
        # store: one token per sequence, the step after a prefill of 64 x n + off tokens (group offset off % 32)
        kk = torch.randn(b, HKV, D, device="cuda", dtype=torch.bfloat16)
        vv = torch.randn_like(kk)
        for name, st, pgs in (("k8", StoreK8("cuda", 0.01, 0.01), pg8), ("c2", StoreC2("cuda", 0.01, 0.01), pgc)):
            for off in (31, 0):
                slots = (bt8 if name == "k8" else btc)[:, 2].long() * 64 + off
                r[f"{name} store 1 tok/seq, offset {off}"] = timeit(lambda: st(kk, vv, slots, pgs), warmup=5, reps=200)
        del fns
        torch.cuda.empty_cache()
        print(f"SMALL B={b} S={s} splits={sp}: " + "; ".join(f"{k_} {v_ * 1000:.1f} us" for k_, v_ in r.items()),
              flush=True)


def mark(text):
    """As bench/ncu_target.py: flush C stdio, then write to fd 1, so the marker sits between NVBit's lines."""
    import ctypes
    ctypes.CDLL(None).fflush(None)
    os.write(1, (text + "\n").encode())


def one_mode(args):
    impl, G = args.impl[:-2], int(args.impl[-1])  # paged_c2g4 ...
    fns, _ = make_impls(args.batch, args.ctx, G, impls=(impl,))
    fn = fns[impl]
    for _ in range(3):
        fn(args.splits, False)
    torch.cuda.synchronize()
    nbytes = args.batch * HKV * args.ctx * 144
    mark(f"==KV4 BEGIN impl={args.impl} B={args.batch} S={args.ctx} HKV={HKV} D={D} bytes={nbytes}")
    torch.cuda.profiler.start()
    fn(args.splits, False)
    torch.cuda.synchronize()
    torch.cuda.profiler.stop()
    mark("==KV4 END")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["check", "time", "one", "small"])
    p.add_argument("--tag", default="v1")
    p.add_argument("--shapes", default=SHAPES)
    p.add_argument("--impl", default="paged_c2g4")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--ctx", type=int, default=16384)
    p.add_argument("--splits", type=int, default=1)
    args = p.parse_args()
    if args.mode == "time":
        return time_mode(args)
    if args.mode == "one":
        return one_mode(args)
    if args.mode == "small":
        return small_mode(args)
    print(torch.cuda.get_device_name(), "commit", os.environ.get("KV4_COMMIT", "unset"), flush=True)
    ok_s = store_checks()
    ok_d, ok_p = decode_checks()
    ok_e = e2e_check()
    # the speed / NVBit part of slurm/c2_check.sbatch needs a structurally correct decode kernel (no layout, scale or
    # masking bug); its pages come from pack_pages_c2, not the store. "decode checks ok" = structural.
    print("decode checks", "ok" if ok_d else "FAIL", flush=True)
    print("decode precision vs the FP8-accumulation model", "ok" if ok_p else "FAIL", flush=True)
    print("all checks", "ok" if (ok_s and ok_d and ok_p and ok_e) else
          f"FAIL (store {'ok' if ok_s else 'FAIL'}, decode structural {'ok' if ok_d else 'FAIL'}, decode precise "
          f"{'ok' if ok_p else 'FAIL'}, store->decode {'ok' if ok_e else 'FAIL'})", flush=True)


if __name__ == "__main__":
    main()

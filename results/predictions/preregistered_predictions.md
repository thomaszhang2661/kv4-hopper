# Predictions written before the runs (cited in the paper)

Each section reproduces, verbatim, the lines that one commit of the development log added; the commit id and
time are those of the development repository (its history is not part of this supplement). The jobs that test
a prediction were submitted after its commit (job ids in each section and in repro/README.md).
One change from the log: quoted approvals by the author, not in English, are replaced by [approval].

## H100 SXM test (Section 3; predictions h1-h11)

Commit d734e28, 2026-12-02 11:15 -0800. Lines added to the log:

```
- 12-02 (11:20 PST; outside reviews of v3, items "independent prediction test of the issue budget" and "FServe on
  common footing"): **H100 budget test, pre-registered.** One GPU job on the H100 SXM node d4041 (sharing; H100 80GB
  HBM3, driver 545.23.08 = CUDA 12.3; budget 132 SMs x 4 x 32 x 1.98 GHz / 3.35 TB/s = 10.0 thread instructions per
  byte), slurm/h100_budget.sbatch, after a CPU prep job slurm/h100_prep.sbatch. Run from a separate copy `~/kv4-h100`
  on kk (own TORCH_EXTENSIONS_DIR /scratch/$USER/torch_ext_h100, own FlashInfer workspaces), so nothing queued from
  ~/kv4-hopper is touched.
  - **Driver 545 (inspected on kk, no probe run yet).** vLLM's CUDA 13 wheels (vllm, vllm0230, vllm0260: all
    nvidia-cuda-runtime 13.0.96) cannot run there (error 803 even with cuda13compat; 545 is a feature branch), so
    vLLM's own FA3 (vllm_flash_attn) is out. Our torch-extension kernels (nvcc 12.8, sm_90a) did run there (11-11/12).
    FlashInfer's JIT modules failed ("device kernel image is invalid", 11-10 and 12112921 on 11-24). Difference found in
    the build files: FlashInfer 0.7.3 adds `-Xfatbin=-compress-all --compress-mode=size` to every JIT nvcc call
    (flashinfer/jit/core.py, visible in each build.ninja); our torch-extension builds have neither flag. Hypothesis:
    the size-mode compressed fatbin is what driver 545 cannot load. Workaround: `FLASHINFER_NVCC=tools/nvcc_nocompress.sh`
    (drops exactly those two arguments). FA3: upstream FlashAttention-3 3.0.1 from PyTorch's cu126 wheel index (abi3,
    CUDA 12.6 build, uploaded 2026-10-20), installed by the prep job into /scratch/$USER/pylibs/fa3_cu126 (kv4base not
    changed), called with vLLM 0.33's FP8-KV arguments (bench/fa4_fp8_bench.py --part fa3; E4M3 query, NHD pages,
    cu_seqlens_q, (seq, kv head) descales). It is the upstream kernel family, not vLLM's fork build.
  - **Job content.** Step 0: FlashInfer FA2 FP8 decode (B = 1, S = 256) built with FlashInfer's default flags (control,
    fresh workspace) and without compression, each in its own process. (a) bench/bench_flashinfer.py unchanged
    (tab:crossgpu's script and timing: FlashInfer 0.7.3, BF16 / FP8 / NVFP4, page 16, every decode configuration, best
    per format) at H200's nine batch >= 8 shapes (8, 32, 64 x 4K, 16K, 64K), `--no-ours`. (b) fa4_fp8_bench.py
    `--part paged` (paged NVFP4, C1, C2, contiguous NVFP4, XQA FP8 pages 16-128; eager and CUDA graph) and `--part fa3`
    (pages 16-128 x num_splits 0-32, plus fa3_vllm = page 16, scheduler metadata, 32 splits) at the seven batch >= 8
    shapes of the kernel tables (8x64K, 16x32K, 16x128K, 32x4K, 32x16K, 64x16K, 128x16K). (c) NVBit opcode counts at
    32 x 16K for fi_nvfp4, fi_fp8, fi_bf16 (bench/ncu_target.py, timing first; NVBit 1.8.1 supports drivers <= 595).
  - **Reference numbers (H200 SXM, earlier jobs).** FlashInfer at the nine shapes (bench_flashinfer_H200_p*.csv):
    NVFP4 12.7-19.8% of 4.8 TB/s, FP8 28.9-58.5%, FP8 time / NVFP4 time 0.59-0.78 (8x4K 0.78, others 0.59-0.64).
    NVBit 32 x 16K: fi_nvfp4 14.7 instr/B (40% issue utilization), fi_fp8 5.79 (46%). Paged kernels (fa4_fp8_H200_fig2,
    graph): XQA / paged NVFP4 1.29 (32x4K), 1.37 (32x16K), 1.49 (128x16K), 1.75 (64x16K), 1.85 (8x64K), 1.86 (16x32K),
    1.89 (16x128K); paged C2 is 1.06-1.24x faster than paged NVFP4. Our contiguous NVFP4 on H100 (final_table_H100_v1):
    79-86% of 3.35 TB/s at batch >= 8.
  - **Predictions, written before any H100 run** (the main idea: H100 SXM has H200's SM count and clock, so a kernel
    that is issue- or latency-bound on H200 keeps its time on H100, and only kernels near the bandwidth limit slow
    down):
    - (h1) Step 0: the default-flags build fails to load ("invalid kernel image" or similar) and the uncompressed build
      loads and runs (70%). If both fail, (a), XQA and the FlashInfer NVBit counts cannot run on this node; the job
      still gives our kernels and FA3, and the report says so.
    - (h2) NVBit (32 x 16K): fi_nvfp4 14.4-15.0 thread instructions per byte (same sm_90a SASS from the same nvcc, same
      132 SMs, so the same plan; H200 14.7), i.e. about 1.5x H100's budget of 10; fi_fp8 5.6-6.0 (H200 5.79), within
      the budget.
    - (h3) FlashInfer NVFP4 (best configuration) at the nine shapes: 17-30% of 3.35 TB/s, point per shape = H200
      fraction x 4.8 / 3.35 (8x4K about 18%, 8x16K about 24%, B >= 32 with 16K / 64K about 27-28%), because its
      absolute time stays within 0.95-1.12x of the H200 time at each shape. Budget cap with H200's issue utilization:
      0.40 x 10 / 14.7 = 27%. Implied issue utilization at 32 x 16K (instr/B x fraction / 10): 0.33-0.45.
    - (h4) FlashInfer FP8 (same script): 38-60% at 8x4K, 62-88% at the other eight shapes (its H200 absolute rates are
      41-84% of H100's peak; where that exceeds about 85%, it becomes bandwidth-bound and slows by up to 1.15x).
    - (h5) **The test:** FP8 time / NVFP4 time < 1 at all nine batch >= 8 shapes (NVFP4 slower everywhere), within
      0.58-0.92; most shapes 0.62-0.80. Falsified if NVFP4 is at least as fast as FP8 at any of the nine shapes, or if
      the ratio exceeds 0.92 at more than one shape.
    - (h6) Paged NVFP4 (ours, best split, graph timing) at the seven shapes: 72-88% of 3.35 TB/s; C2 likewise.
    - (h7) XQA FP8 (best page): 75-92% at all seven shapes (its H200 rates of 3.1-4.2 TB/s exceed or approach H100's
      peak, so it is bandwidth-bound there).
    - (h8) XQA time / paged NVFP4 time on H100: 1.40-1.90 at each of the seven shapes, and the spread narrows toward
      1.78 x (our fraction / XQA's): higher than H200's at the three shapes where XQA was near bandwidth on H200 (32x4K
      1.29, 32x16K 1.37, 128x16K 1.49), equal or lower at the four where it was not (64x16K, 8x64K, 16x32K, 16x128K).
    - (h9) C2's speed-up over paged NVFP4: 0.97x up to its H200 value at each shape (no larger than on H200: with a
      budget of 10 the NVFP4 kernel's instructions cost less).
    - (h10) FA3 FP8: best configuration 55-88% of peak, fa3_vllm 45-85%; FA3 time / XQA time >= 0.95 at at least five
      of the seven shapes (XQA as fast or faster, as vLLM #66590 reported for FP8 KV on H100 in vLLM).
    - (h11) **FServe footing:** FA3 time (best configuration) / paged NVFP4 time = 1.4-2.3 at each of the seven shapes.
      FServe reports its INT4-to-FP8 decode on par with FA3 FP8 on H100 at head dimension 256 (EMNLP 2026 Findings,
      App. F; no public code); our shapes have head dimension 128, so the two ratios share the FA3-FP8 denominator on
      the same GPU model, not the shape.
  - **What follows.** If (h2) and (h5) hold, H100 is a fifth GPU in the Sec. 3 budget paragraph, as a prediction made
    before the run (the A100 one missed its bandwidth range); if (h5) fails, the paper says the budget did not predict
    the H100 direction. (h11) gives the FServe comparison its common denominator (ratio to FA3 FP8 on H100) with the
    head-dimension caveat. Decisions on the text are the author's.
```

## A100 and L40S cross-GPU check (Section 3; predictions xb)

Commit dc99ee3, 2026-11-28 22:29 -0800. Lines added to the log:

```
- 11-28 (22:40 PST, author: [approval] to the cross-GPU check proposed from docs/notes/v2_ada_counterexample_11-28.md): **Issue-budget check off Hopper: FlashInfer's own kernels on L40S and A100, with NVBit counts.** One job per GPU, slurm/nvbit.sbatch with NVBIT_TIME=1 (bench/ncu_target.py: time each impl, L2 flushed, median of 50, then the NVBit opcode histogram of one call), impls fi_bf16 fi_fp8 fi_nvfp4 (FlashInfer 0.7.3 fa2, page 16), B = 32, S = 16K, Llama-3.1-8B heads; new NVBIT_LOGDIR (logs/nvbit_l40s, logs/nvbit_a100; the H200 logs in logs/nvbit are not touched) and a driver >= 570 check for FlashInfer's JIT. Budgets (thread instructions per byte at full bandwidth, spec sheets): L40S 142 SM x 4 x 32 x 2.52 GHz / 0.864 TB/s ~ 53; A100 SXM 80 GB 108 x 4 x 32 x 1.41 GHz / 2.039 TB/s ~ 9.6 (PCIe 40 GB / 1.555 TB/s ~ 12.5; the job prints the model). H200 reference (Table 2): fi_nvfp4 8.3 instructions per value, 14.7 per byte, 19% of bandwidth, issue utilization 40%.
  **Predictions (xb), written before the jobs:** (xb-a) on L40S fi_nvfp4 executes 6-12 instructions per value (same source, sm89 build), i.e. 11-21 per byte, far below the budget of 53, and reaches >= 55% of bandwidth at 32 x 16K, faster than fi_fp8 (kv4-ampere B0 measured 66% and 1.57x at 32 x 8K); implied issue utilization <= 35%. (xb-b) on A100, if fa2's NVFP4 path builds for sm80 at all (no hardware FP8 conversion on sm80, so the E4M3 scales may cost more instructions), it executes >= 11 instructions per byte, at or above the budget of ~10-12.5, so its bandwidth is capped near budget / instructions and, at H200's 40-52% issue utilization, lands at 20-40%; fi_nvfp4 is then no faster than fi_fp8 (fp8 time / nvfp4 time <= 1.1). (xb-c) fi_fp8 and fi_bf16 reach >= 60% of bandwidth on both GPUs. (xb-d) if (xb-b) fails, i.e. NVFP4 is clearly faster than FP8 on A100 despite a count above the budget, the paper says the budget is only an upper bound and does not by itself decide which is faster. The result goes into Sec. 3 or Sec. 11 as one short paragraph with a three-GPU table, worded as an upper-bound relation.
```

## Per-pipe budget (Section 3, Table 3; predictions pp1-pp4)

Commit 05d82d7, 2026-12-02 17:21 -0800. Lines added to the log:

```
- 12-02 (late, autopilot; review r3 #8, author: [approval]) **Per-pipe budget, pre-registered.** bench/pipe_budget.py
  (slurm/pipe_budget.sbatch, short CPU, course account): the existing NVBit opcode histograms of Table 3's five kernels
  plus our shipped kernel (abl7) at 32 x 16K, H200 SXM, with the unrounded times of the same shape; pipes and rates
  from our microbenchmark (12090189: ALU 63.4, IMAD 63.9, FFMA 126.2, MUFU 16 per SM per clock); F2FP and HMUL2 /
  HADD2 / HFMA2 give lower / upper bounds; MOV and conversions unplaced. Budgets at full bandwidth: ALU 3.45, IMAD 3.48,
  FMA 6.87, MUFU 0.87 instr/B (issue 6.97). **Predictions (before the run):** (pp1) ours reproduces App. E within
  2 points (ALU 35 / 41%, IMAD 24 / <= 41%, MUFU 3%) -- method check; (pp2) XQA: busiest pipe <= 50% and ALU-class
  instr/B below the ALU budget (3.45); (pp3) FlashInfer NVFP4 and UltraQuant exceed the ALU budget in ALU-class
  instr/B alone (upper bound) and their per-pipe cap on bandwidth (fraction / busiest-pipe utilization) is below
  their issue cap (FlashInfer 47%, UltraQuant 16%); (pp4) no kernel's busiest pipe exceeds 70% at its measured time
  (all are below their pipe limits, i.e. latency also binds), against the alternative that FlashInfer's or UltraQuant's
  ALU pipe is >= 80% busy (pipe-bound). Text: Eq. 1 gains the per-pipe term; Table 3 a column; only if (pp1) holds.
```

## NVBit counts at a second shape (Table 3; predictions s2a-s2d)

Commit f778e83, 2026-12-02 17:26 -0800. Lines added to the log:

```
- 12-02 (late, autopilot; scope-freeze optional item "NVBit at a second shape", author: queue uncertain jobs on the
  course account): **NVBit + per-pipe at 8 x 64K, pre-registered.** slurm/nvbit.sbatch now takes NVBIT_B / NVBIT_S
  (unset = 32 x 16K, unchanged). J1 (kv4base): fi_nvfp4 fi_fp8 xqa_p16 cuda_nvfp4, NVBIT_TIME=1, logs/nvbit_8x64k;
  J2 (NVBIT_ENV=vllm): uq_stock, same shape and log dir. H200 SXM, gpu-short, course account, --exclude=d4053,d4077.
  Changes Sec. 3 "NVBit ... at one shape" / tab:evidence "one shape". **Predictions:** (s2a) per byte within 5% of
  32 x 16K: fi_nvfp4 14.0-15.5, fi_fp8 5.5-6.1, xqa 3.7-4.1, cuda_nvfp4 (dense, splits as the bench picks) 6.1-6.8;
  (s2b) uq_stock 40-45; (s2c) ALU-class per byte (pipe_budget.py) within 10% of 32 x 16K for every kernel; (s2d) every
  kernel's busiest pipe <= 70% at its measured time. If (s2a) fails for FlashInfer, the paper says the count depends on
  the shape and reports both.
```

## Clock under sustained load (Appendix E; predictions c1-c2)

Commit 3f33e39, 2026-12-02 22:52 -0800. Lines added to the log:

```
- **12-03 01:55 clock probe (prereg; slurm/clock_probe.sbatch, account2 per author, gpu-short H200 SXM).** Why: the
  issue budget (6.97 instr/B) uses the 1.98 GHz boost clock; ours executes 6.44, 8% below, so a sustained SM clock
  below about 1.83 GHz would put ours above the budget ("which sentence changes": Sec. 3 / Table 3 "within the budget").
  Also checks the ncu_target.py --time fix (events renamed; global `a` was clobbered). **Predictions:** (c1) median SM
  clock during 30 s of back-to-back calls of our dense NVFP4 kernel at 32 x 16K >= 1.90 GHz, and FlashInfer NVFP4 the
  same; (c2) cuda_nvfp4 --time runs without error, 8 x 64K 0.17-0.21 ms, 32 x 16K 0.18-0.20 ms. **Decision:** median
  >= 1.83 GHz -> the paper says the budget holds at the measured sustained clock (one clause); < 1.83 GHz -> recompute
  the budget with the measured clock and revise Table 3 / Sec. 3 wherever "within the budget" is said of ours.
  Replaces 12356919 (course account, same --time check), which is cancelled.
```

## Clock follow-up against XQA (Appendix E; predictions f1-f3; this commit also records the c1-c2 result)

Commit be90f12, 2026-12-02 23:01 -0800. Lines added to the log:

```
  - **Result (12357108, d4055, H200 SXM, driver 570.86.15, power limit 700 W).** (c1) FAILS for ours, holds for
    FlashInfer: 30 s back to back at 32 x 16K, our dense NVFP4 kernel draws a median 695 W, hits the software power cap
    (event reason 0x4) and runs at a median SM clock of 1740 MHz (p5 1695, min 1380; budget at 1740 MHz 6.12 instr/B,
    ours executes 6.44), 0.1958 ms per call; FlashInfer NVFP4 stays at 1980 MHz at 516 W (0.6645 ms). (c2) the --time
    fix works (no error): 32 x 16K 0.1829 ms (in range); 8 x 64K 0.4021 ms, out of range because ncu_target.py runs
    ours with 1 split (64 CTAs on 132 SMs), not a paper number. Implication: under sustained load our kernel is
    power-bound, about 4% slower than in the short timings (0.1958 vs 0.1829-0.1882 ms).
- **12-03 02:10 follow-up (prereg): sustained ratio against XQA.** Same script, CLK_TIME=0, CLK_IMPLS="cuda_nvfp4
  xqa_p16 cuda_nvfp4", 32 x 16K, account2 (author: < 10 min jobs there). Why: the kernel tables time short replay
  bursts; if XQA keeps its clock under sustained load and ours does not, the sustained margin is smaller than the
  table's (XQA 0.2552 / ours dense 0.1882 = 1.36). **Predictions:** (f1) XQA's median SM clock >= 1.90 GHz; (f2) ours
  again 1.65-1.80 GHz; (f3) sustained XQA / ours (loop ms per call, mean of the two ours loops) 1.25-1.35.
  **Decision:** the paper states the sustained ratio and clocks in Sec. 5 / App. E either way; if (f3) < 1.25, the
  abstract's kernel range gets a sustained-load qualifier.
```

## SM count (Section 3, Appendix E; predictions m1-m4)

Commit 7b75194, 2026-12-02 23:21 -0800. Lines added to the log:

```
- **12-03 SM scaling (prereg; slurm/sm_scale.sbatch, account2, H200 SXM gpu-short; author: [approval]).** Time per
  call (ncu_target.py --time, L2 flushed, median of 50) at 32 x 16K with the SMs restricted by torch.cuda green
  contexts to all, 128, 96, 64, 32, for a read-only reference (BF16 sum over 604 MB, ref_read), our dense NVFP4
  kernel (cuda_nvfp4, 1 split), FlashInfer NVFP4 (fa2) and XQA FP8 (page 16). S(n) = T(n) / T(all); a time set per
  SM gives 132/n (64: 2.06, 32: 4.13). **What it tests:** per-SM-limited vs device-bandwidth-limited time, i.e. that
  the over-budget kernel's time is set on the SM side; it does NOT separate issue rate from per-SM memory parallelism
  (fewer SMs also means fewer loads in flight), so it is not a pure issue-rate intervention; the clock test (12357108,
  12357283) is the issue-vs-memory evidence for ours. **Predictions:** (m1) fi_nvfp4 S(64) 1.8-2.2 and S(32) 3.5-4.5;
  (m2) ref_read S(96) <= 1.10 and S(64) <= 1.5; (m3) xqa S(96) <= 1.15 and S(64) <= 1.6; (m4) ours S(64) between
  xqa's and fi_nvfp4's, 1.3-1.9. **Decision:** (m1) and (m3) hold -> one sentence in Sec. 3 (on one H200 the
  over-budget kernel's time scales with 1/SMs while XQA and a read-only kernel follow bandwidth; with the caveat
  above) plus the numbers in App. E; (m1) fails -> reported, Sec. 3 says the SM test did not show a per-SM limit.
  (m4) goes to App. E beside the clock test; if ours scales like fi_nvfp4 (S(64) >= 1.8), the Sec. 5 inference
  ("a large part of the remaining time does not scale with the SM clock ... memory side") is rewritten to say the
  time is per-SM-limited and only partly clock-sensitive. Whole-job SM clock and power logged (fewer SMs may raise
  the clock, which would bias S(n) low).
```

## RTX A5000 direction (Section 3; prediction b0e; log of the companion Ampere repository)

Commit 8a297ac, 2026-11-27 22:34 -0800. Lines added to the log:

```
- 2026-11-28: **B0 sm86 point** queued: same bench and shapes as attempt 4 (B in {1, 8, 32}, S in {8K, 32K, 128K},
  mem cap 8 GB) on one A5000 (sm86, 768 GB/s), excluding d3194 (driver 545); the job exits at once on a driver
  below 570. Prediction (b0e): FlashInfer nvfp4 is still faster than fp8 at B >= 8 on sm86 (A5000 has ~0.8 warp
  instructions per byte, ~3.6x H200), but reaches a lower fraction of bandwidth than on L40S.
```

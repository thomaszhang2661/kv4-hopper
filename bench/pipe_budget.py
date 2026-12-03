"""Per-pipe issue budget from NVBit opcode_hist logs (review r3 #8, 12-02).

Eq. 1 of the paper bounds a call by max(M / BW, N / R_issue). Integer and logic instructions run on a pipe at half
the scheduler rate, so the tighter bound is max(M / BW, max_p N_p / R_p). R_p are OUR measured rates on H200 SXM
(bench/pipe_microbench.cu, job 12090189; thread instructions per SM per clock), not data-sheet values:

    ALU   (LOP3, PRMT, SHF, ...)  63.4      IMAD family  63.9      FFMA  126.2      MUFU.EX2  16.0
    F2FP (E4M3 -> f16x2 unpack) 56.8 measured, pipe unknown

Ambiguous placements give a lower and an upper bound (as App. E's "35%, 41% if F2FP runs on it"):
    F2FP        lo: own pipe (not added)      hi: ALU
    HMUL2/HADD2/HFMA2   lo: FMA pipe (126)    hi: IMAD pipe (64)
    MOV / CS2R / I2F / F2I / F2F conversions: not placed (their warp-instruction share is printed).

For pipe p: utilization = N_p x 32 / (R_p x 132 SMs x 1.98 GHz x T), T the measured time of the same call shape;
budget_p = R_p x 132 x 1.98 GHz / 4.8 TB/s thread instructions per byte (ALU 3.45, IMAD 3.48, FMA 6.87, MUFU 0.87).

    python bench/pipe_budget.py label=path/to/log@ms [...]
Only kernels between the ==KV4 BEGIN / END markers count (bench/ncu_target.py), as in nvbit_summary.py.
"""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nvbit_summary import parse  # noqa: E402

SMS, CLK, BW = 132, 1.98e9, 4.8e12
ISSUE = 128.0
R = {"alu": 63.4, "imad": 63.9, "fma": 126.2, "mufu": 16.0}
ALU = {"LOP3", "LOP", "SHF", "SHL", "SHR", "PRMT", "FMNMX", "IMNMX", "VIMNMX", "LEA", "IADD3", "IADD", "VIADD",
       "ISETP", "FSETP", "HSETP2", "SEL", "FSEL", "SGXT", "BMSK", "PLOP3", "IABS", "BREV", "FLO", "POPC", "P2R",
       "R2P", "VIADDMNMX"}
IMAD = {"IMAD", "IMUL", "IMNMX3"}
FMA = {"FFMA", "FADD", "FMUL", "FMNMX3", "FCHK"}
HALF = {"HMUL2", "HADD2", "HFMA2"}
MUFU = {"MUFU"}
F2FP = {"F2FP"}
UNPLACED = {"MOV", "CS2R", "I2F", "F2I", "F2F", "I2FP", "F2IP", "I2I"}


def pipes(ops, t_s, nbytes):
    cap = {p: R[p] * SMS * CLK * t_s for p in R}  # thread instructions each pipe can execute in T
    n = {k: 32 * sum(c for op, c in ops.items() if op in s)
         for k, s in (("alu", ALU), ("imad", IMAD), ("fma", FMA), ("half", HALF), ("mufu", MUFU), ("f2fp", F2FP),
                      ("unplaced", UNPLACED))}
    lo = {"alu": n["alu"], "imad": n["imad"], "fma": n["fma"] + n["half"], "mufu": n["mufu"]}
    hi = {"alu": n["alu"] + n["f2fp"], "imad": n["imad"] + n["half"], "fma": n["fma"], "mufu": n["mufu"]}
    u_lo = {p: lo[p] / cap[p] for p in R}
    u_hi = {p: hi[p] / cap[p] for p in R}
    per_b = {p: (lo[p] / nbytes, hi[p] / nbytes) for p in R}
    return u_lo, u_hi, per_b, n


def main():
    print("budget per pipe (instr/B at full bandwidth): "
          + ", ".join(f"{p} {R[p] * SMS * CLK / BW:.2f}" for p in R) + f", issue {ISSUE * SMS * CLK / BW:.2f}")
    hdr = (f"{'kernel':14s} {'ms':>7s} {'BW':>5s} {'instr/B':>7s} {'issue':>6s} | {'ALU/B':>11s} {'ALU util':>11s} | "
           f"{'IMAD util':>11s} | {'FMA util':>11s} | {'MUFU':>5s} | {'busiest pipe':>13s} | {'pipe cap BW':>11s} | "
           f"{'unplaced':>8s}")
    print(hdr)
    for arg in sys.argv[1:]:
        label, rest = arg.split("=", 1)
        path, ms = rest.rsplit("@", 1)
        kernels, meta = parse(path)
        if not meta or not kernels:
            print(f"{label:14s} (no kernels between markers in {path})")
            continue
        nbytes = int(meta[5])
        t_s = float(ms) * 1e-3
        frac = nbytes / t_s / BW
        warp = sum(k[2] for k in kernels)
        ops = sum((k[3] for k in kernels), Counter())
        u_lo, u_hi, per_b, n = pipes(ops, t_s, nbytes)
        issue = warp * 32 / (ISSUE * SMS * CLK * t_s)
        busy_lo, busy_hi = max(u_lo.values()), max(u_hi.values())
        # bandwidth fraction this call could reach if the busiest pipe ran at 100% (lo/hi): frac / busy
        print(f"{label:14s} {float(ms):7.4f} {frac:5.1%} {warp * 32 / nbytes:7.2f} {issue:6.0%} | "
              f"{per_b['alu'][0]:5.2f}-{per_b['alu'][1]:<5.2f} {u_lo['alu']:5.0%}-{u_hi['alu']:<5.0%} | "
              f"{u_lo['imad']:5.0%}-{u_hi['imad']:<5.0%} | {u_hi['fma']:5.0%}-{u_lo['fma']:<5.0%} | "
              f"{u_lo['mufu']:5.0%} | {busy_lo:5.0%}-{busy_hi:<6.0%} | {min(1, frac / busy_hi):5.0%}-{min(1, frac / busy_lo):<5.0%} | "
              f"{n['unplaced'] / (warp * 32):8.1%}")
        top = ", ".join(f"{op} {c / warp:.1%}" for op, c in ops.most_common(12))
        print(f"{'':14s} top: {top}")


if __name__ == "__main__":
    main()

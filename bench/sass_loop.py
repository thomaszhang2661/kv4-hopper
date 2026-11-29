"""Static SASS of the CUDA decode kernels (11-21, G = 8 diagnosis in docs/c1_plugin_log.md).

Reads the per-function files of slurm/sass_dump.sbatch / slurm/k8g8_sass.sbatch (cuobjdump -sass, one function per
file, index.txt = "<n> <mangled name>") and prints for every function whose demangled name matches --match:
total instructions, local-memory traffic (LDL / STL = register spills), the size of the hot loop (the largest span
closed by a backward BRA; for the paged decode kernels that is the consumer loop holding NST = 2 stage bodies) and
the loop's opcode histogram. One loop iteration = 2 stages of 256 tokens of one kv head for one warp, so

    thread instructions per byte (loop) = n_loop * 32 * 8 compute warps / (2 * 256 * 144 bytes)

(the producer warp is not counted; 144 bytes per token and head for both the NVFP4 and the K8 page).

    python bench/sass_loop.py logs/sass-<jobid> --match decode_
"""
import argparse
import re
import subprocess
from collections import Counter
from pathlib import Path

INSTR = re.compile(r"/\*([0-9a-f]{4,})\*/\s+(@!?U?P\w+\s+)?([A-Z0-9_]+)(\.[A-Z0-9_.]+)?\s*([^;]*);")
HEX = re.compile(r"\b0x([0-9a-f]+)\b")
BYTES_PER_LOOP = 2 * 256 * 144


def parse(path):
    """[(address, opcode, modifiers, operands)] of one function."""
    out = []
    for line in Path(path).read_text(errors="replace").splitlines():
        m = INSTR.search(line)
        if m:
            out.append((int(m.group(1), 16), m.group(3), m.group(4) or "", m.group(5)))
    return out


def hot_loop(ins):
    """Instructions of the largest backward-branch span."""
    pos = {a: i for i, (a, *_rest) in enumerate(ins)}
    best = (0, 0)
    for i, (a, op, mod, opnd) in enumerate(ins):
        if op != "BRA":
            continue
        hx = HEX.findall(opnd)
        if not hx:
            continue
        tgt = int(hx[-1], 16)
        if tgt <= a and tgt in pos and i + 1 - pos[tgt] > best[1] - best[0]:
            best = (pos[tgt], i + 1)
    return ins[best[0]:best[1]]


def demangle(names):
    try:
        r = subprocess.run(["cu++filt"], input="\n".join(names), capture_output=True, text=True, check=True)
        return r.stdout.splitlines()
    except (OSError, subprocess.CalledProcessError):
        return names


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dirs", nargs="+")
    p.add_argument("--match", default="decode_")
    p.add_argument("--top", type=int, default=24)
    args = p.parse_args()
    for d in args.dirs:
        d = Path(d)
        idx = [ln.split(None, 1) for ln in (d / "index.txt").read_text().splitlines() if ln.strip()]
        names = demangle([n for _, n in idx])
        for (n, _), name in zip(idx, names):
            if args.match not in name:
                continue
            ins = parse(d / f"{n}.sass")
            loop = hot_loop(ins)
            ops = Counter(op for _, op, _, _ in loop)
            ldl = sum(1 for _, op, _, _ in ins if op == "LDL")
            stl = sum(1 for _, op, _, _ in ins if op == "STL")
            print(f"== {d.name}/{n}.sass  {name[:200]}")
            print(f"   total {len(ins)}  LDL {ldl}  STL {stl}  loop {len(loop)} (per stage {len(loop) / 2:.0f}, "
                  f"{len(loop) * 32 * 8 / BYTES_PER_LOOP:.2f} thread inst/B)  loop LDL {ops['LDL']} STL {ops['STL']}")
            print("   loop ops: " + ", ".join(f"{op} {c}" for op, c in ops.most_common(args.top)))


if __name__ == "__main__":
    main()

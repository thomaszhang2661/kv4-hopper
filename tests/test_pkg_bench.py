"""0.2.0: `kv4-bench` (kv4_vllm/bench.py), the paper's kernel table from the package.

CPU: --help documents both timing modes, a bad shape exits 2, pyproject declares the entry point.
GPU (one Hopper GPU, vLLM + FlashInfer importable): two small shapes in each timing mode, then the CSV is checked
(metadata lines, columns, best / rule / ratio rows, kv4's correctness column, XQA in both PDL columns when the installed
FlashInfer has the argument), and a deliberately wrong kv4 output scale (KV4_BENCH_FAULT=scale) must stop the run
with exit status 1.

Runs under pytest, or without it (the vLLM env has no pytest): `python tests/test_pkg_bench.py` runs every test and
prints PASS / FAIL / SKIP per test; exit status 1 if any failed.
"""
import csv
import io
import os
import subprocess
import sys
import tempfile
from pathlib import Path

try:
    import pytest
except ImportError:  # run as a script (slurm/pkg_bench.sbatch, vLLM env)
    pytest = None

SHAPES = "1x16384,4x8192"
FIELDS = ["gpu", "timing", "batch", "ctx", "impl", "config", "role", "ms", "gbs", "peak_frac", "max_rel_err",
          "err_vs_bf16", "ratio", "note"]
META = ("tool", "command", "timing", "timing_detail", "reps", "gpu", "gpu_capability", "peak_gbs", "driver",
        "cuda_runtime", "torch", "flashinfer", "vllm", "kv4_hopper", "kv4_kernels", "xqa_enable_pdl_kwarg", "fa4",
        "plugin_split_rule", "status")


class Skip(Exception):
    pass


def skip(reason):
    if pytest is not None:
        pytest.skip(reason)
    raise Skip(reason)


def _env(**extra):
    """The child imports kv4_vllm / kv4_hopper from where this process does (checkout or site-packages)."""
    import kv4_hopper
    import kv4_vllm
    paths = [str(Path(m.__file__).resolve().parents[1]) for m in (kv4_hopper, kv4_vllm)]
    env = {k: v for k, v in os.environ.items() if not k.startswith("KV4_BENCH_")}
    env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(paths + [p for p in env.get("PYTHONPATH", "").split(os.pathsep)
                                                               if p]))
    env.update(extra)
    return env


def bench(*args, **env):
    p = subprocess.run([sys.executable, "-m", "kv4_vllm.bench", *args], env=_env(**env), capture_output=True,
                       text=True, timeout=3600)
    print(p.stdout[-6000:])
    print(p.stderr[-3000:], file=sys.stderr)
    return p


def read_csv(path):
    meta, body = {}, []
    for line in open(path):
        if line.startswith("# "):
            k, _, v = line[2:].rstrip("\n").partition(": ")
            meta[k] = v
        else:
            body.append(line)
    rows = list(csv.DictReader(io.StringIO("".join(body))))
    return meta, rows


def need_hopper():
    try:
        import torch
    except ImportError:
        skip("torch not importable")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (9, 0):
        skip("needs one Hopper GPU (sm_90)")
    for m in ("vllm", "flashinfer"):
        try:
            __import__(m)
        except Exception as e:  # noqa: BLE001
            skip(f"{m} not importable ({type(e).__name__})")


# ---- CPU ---------------------------------------------------------------------------------------------------------

def test_help_documents_both_timing_modes():
    p = bench("--help")
    assert p.returncode == 0, p.stderr
    out = " ".join(p.stdout.split())
    for s in ("--timing {paper,back-to-back}", "--shapes", "--out", "--reps", "--no-fa2", "--no-xqa",
              "L2 flush", "enable_pdl=False", "PDL", "FA4"):
        assert s in out, s


def test_bad_shape_exits_2():
    p = bench("--shapes", "8x1000")
    assert p.returncode == 2 and "multiple of 64" in p.stderr, (p.returncode, p.stderr[-500:])


def test_entry_point_declared():
    pp = Path(__file__).resolve().parents[1] / "pyproject.toml"
    if not pp.exists():
        skip("not in a source checkout")
    import tomllib
    scripts = tomllib.loads(pp.read_text())["project"]["scripts"]
    assert scripts.get("kv4-bench") == "kv4_vllm.bench:main", scripts


# ---- GPU ---------------------------------------------------------------------------------------------------------

def check_run(timing, tmp):
    need_hopper()
    out = os.path.join(tmp, f"bench_{timing}.csv")
    p = bench("--shapes", SHAPES, "--timing", timing, "--reps", "10", "--out", out)
    assert p.returncode == 0, p.stderr[-3000:]
    for s in ("== kv4-bench: ms per call", "== % of peak HBM bandwidth", f"timing ({timing})", "the other mode",
              "check kv4 nvfp4", f"CSV: {os.path.abspath(out)}"):
        assert s in p.stdout, s
    meta, rows = read_csv(out)
    for k in META:
        assert meta.get(k), f"metadata {k!r} missing or empty"
    assert meta["timing"] == timing and meta["status"] == "complete", meta
    assert "--timing" in meta["command"] and timing in meta["command"]
    assert list(rows[0].keys()) == FIELDS, list(rows[0].keys())
    assert {r["timing"] for r in rows} == {timing}
    pdl = meta["xqa_enable_pdl_kwarg"] == "present"
    for shape in SHAPES.split(","):
        b, s = shape.split("x")
        rs = [r for r in rows if r["batch"] == b and r["ctx"] == s]
        best = {r["impl"]: r for r in rs if r["role"] == "best"}
        assert "kv4_nvfp4" in best and "xqa_fp8" in best, (shape, sorted(best))
        if pdl:
            assert "xqa_fp8_nopdl" in best, (shape, sorted(best))
        ours = [r for r in rs if r["impl"] == "kv4_nvfp4" and r["role"] in ("config", "rule_only")]
        assert ours and all(0 < float(r["ms"]) < 1.0 for r in ours), ours
        assert all(float(r["max_rel_err"]) <= 5e-3 for r in ours), [r["max_rel_err"] for r in ours]
        assert all(r["err_vs_bf16"] for r in ours)
        assert float(best["kv4_nvfp4"]["peak_frac"]) > 0
        assert [r for r in rs if r["role"] == "rule" and r["impl"] == "kv4_nvfp4" and r["ms"] != "nan"], shape
        ratios = {r["impl"]: r["ratio"] for r in rs if r["role"] == "ratio"}
        for k in ("best_fp8/kv4", "best_fp8_xqa_pdl_off/kv4", "xqa_fp8/kv4", "xqa_pdl_default/xqa_pdl_off",
                  "fa2_nvfp4/kv4", "kv4_rule/kv4_best"):
            assert k in ratios, (shape, k)
        assert 0.2 < float(ratios["best_fp8/kv4"]) < 5, ratios  # sanity only: no claim about the margin here
        # each XQA config row carries its error against the FP32 reference on the FP8 values
        assert all(r["max_rel_err"] for r in rs if r["impl"].startswith("xqa") and r["role"] == "config")
        # FA2: some configuration of each format ran or was recorded as failed (never silently missing)
        for impl in ("fa2_fp8", "fa2_nvfp4"):
            assert [r for r in rs if r["impl"] == impl and r["role"] in ("config", "failed")], (shape, impl)


def test_bench_paper_mode():
    with tempfile.TemporaryDirectory() as d:
        check_run("paper", d)


def test_bench_back_to_back_mode():
    with tempfile.TemporaryDirectory() as d:
        check_run("back-to-back", d)


def test_wrong_kv4_output_fails_loudly():
    need_hopper()
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "fault.csv")
        p = bench("--shapes", "1x16384", "--no-xqa", "--no-fa2", "--no-fa4", "--reps", "5", "--out", out,
                  KV4_BENCH_FAULT="scale")
        assert p.returncode == 1, (p.returncode, p.stderr[-2000:])
        assert "kv4-bench: FAIL" in p.stderr and "-> FAIL" in p.stdout
        meta, rows = read_csv(out)
        assert meta["status"].startswith("FAILED"), meta["status"]
        assert [r for r in rows if r["impl"] == "kv4_nvfp4" and r["role"] == "failed"], rows


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}", flush=True)
        except Skip as e:
            print(f"SKIP {name}: {e}", flush=True)
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {name}: {type(e).__name__}: {str(e)[:2000]}", flush=True)
    print(f"test_pkg_bench: {len(tests) - failed}/{len(tests)} passed or skipped", flush=True)
    sys.exit(1 if failed else 0)

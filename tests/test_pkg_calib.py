"""pkg-0.1: calibration lookup and the fail-fast checks (kv4_vllm/calib.py), the bundled files, the prebuilt-module
fallback. CPU only; vLLM not needed (the bundled-file content test needs torch)."""
import hashlib
import json
import os
from pathlib import Path

import pytest

from kv4_vllm import calib as C
import kv4_hopper.calib
from kv4_hopper.cuda import _build

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = Path(kv4_hopper.calib.__file__).resolve().parent  # the installed package in the wheel test
# (layers, total KV heads) of each bundled model; head dimension 128 for all
SHAPES = {"Qwen/Qwen2.5-7B-Instruct": (28, 4), "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B": (28, 4),
          "deepseek-ai/DeepSeek-R1-Distill-Llama-8B": (32, 8), "microsoft/phi-4": (40, 10),
          "Qwen/Qwen3-32B": (64, 8), "meta-llama/Llama-3.1-8B": (32, 8), "Qwen/Qwen2.5-72B-Instruct": (80, 8)}


class T:  # a stand-in for a tensor: check() only reads .shape
    def __init__(self, *shape):
        self.shape = shape


def fake(model="meta-llama/Llama-3.1-8B", layers=32, heads=8, dim=128, **drop):
    lay = {"mu_k": T(heads, dim), "ts_k": 1.0, "ts_k_nomean": 1.0, "ts_v": 1.0}
    for k in drop:
        lay.pop(k)
    out = {"layers": [dict(lay) for _ in range(layers)]}
    if model is not None:
        out["model"] = model
    return out


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv(C.ENV_PATH, raising=False)
    monkeypatch.delenv(C.ENV_ANY_MODEL, raising=False)


@pytest.mark.parametrize("m,key", [
    ("meta-llama/Llama-3.1-8B", "llama-3.1-8b"),
    ("/scratch/u/models/Llama-3.1-8B/", "llama-3.1-8b"),
    ("/home/u/.cache/huggingface/hub/models--meta-llama--Llama-3.1-8B/snapshots/0e9e39f", "llama-3.1-8b"),
    ("meta-llama/Llama-3.1-8B-Instruct", "llama-3.1-8b-instruct"),
])
def test_model_key(m, key):
    assert C.model_key(m) == key


def test_resolve_bundled_by_id_dir_and_cache_path():
    for served in ("meta-llama/Llama-3.1-8B", "/scratch/u/models/Llama-3.1-8B",
                   "/x/hub/models--meta-llama--Llama-3.1-8B/snapshots/abc"):
        path, src = C.resolve(served)
        assert src == "bundled" and Path(path).name == "Llama-3.1-8B.pt"
    path, _ = C.resolve("RedHatAI/Qwen2.5-72B-Instruct-FP8-dynamic")  # the paper's 72B weights
    assert Path(path).name == "Qwen2.5-72B-Instruct.pt"


def test_resolve_instruct_of_bundled_base_is_refused():
    with pytest.raises(C.CalibrationError, match="no calibration for model 'meta-llama/Llama-3.1-8B-Instruct'"):
        C.resolve("meta-llama/Llama-3.1-8B-Instruct")


def test_resolve_unknown_model_message_says_how():
    with pytest.raises(C.CalibrationError, match="kv4-calibrate"):
        C.resolve("mistralai/Mistral-7B-v0.3")


SNAP = "/x/hub/models--mistralai--Mistral-7B-v0.3/snapshots/caa1feb"


def test_model_label_names_hf_cache_paths():
    assert C.model_label(SNAP) == "mistralai/Mistral-7B-v0.3"
    assert C.model_label(SNAP + "/") == "mistralai/Mistral-7B-v0.3"
    assert C.model_label("meta-llama/Llama-3.1-8B") == "meta-llama/Llama-3.1-8B"
    assert C.model_label("/data/models/Llama-3.1-8B") == "/data/models/Llama-3.1-8B"


def test_messages_name_the_model_not_the_snapshot_path():
    # 11-29: the wheel test 12183542 served from a local snapshot and the error showed only the path
    with pytest.raises(C.CalibrationError, match="no calibration for model 'mistralai/Mistral-7B-v0.3'"):
        C.resolve(SNAP)
    snap_instruct = "/x/hub/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/abc"
    with pytest.raises(C.CalibrationError, match="the served model is 'meta-llama/Llama-3.1-8B-Instruct'"):
        C.check(fake(), "f.pt", snap_instruct, 32, 8, 128)


def test_resolve_env_path(monkeypatch, tmp_path):
    f = tmp_path / "c.pt"
    f.write_bytes(b"x")
    monkeypatch.setenv(C.ENV_PATH, str(f))
    assert C.resolve("anything/at-all") == (str(f), "KV4_CALIB")
    monkeypatch.setenv(C.ENV_PATH, str(tmp_path / "missing.pt"))
    with pytest.raises(C.CalibrationError, match="is not a file"):
        C.resolve("meta-llama/Llama-3.1-8B")


def test_check_accepts_matching_file():
    C.check(fake(), "f.pt", "meta-llama/Llama-3.1-8B", 32, 8, 128)
    C.check(fake(), "f.pt", "/scratch/u/models/Llama-3.1-8B", 32, 8, 128)
    C.check(fake("Qwen/Qwen2.5-72B-Instruct", 80, 8), "f.pt", "RedHatAI/Qwen2.5-72B-Instruct-FP8-dynamic", 80, 8, 128)


@pytest.mark.parametrize("cal,args,msg", [
    (fake(layers=28), (32, 8, 128), "28 layers in the file, 32 in the model"),
    (fake(heads=4), (32, 8, 128), r"shape \(4, 128\), the model needs \(8, 128\)"),
    (fake(dim=64), (32, 8, 128), r"the model needs \(8, 128\)"),
    (fake(ts_v=None), (32, 8, 128), "missing ts_v"),
])
def test_check_shape_mismatch(cal, args, msg):
    with pytest.raises(C.CalibrationError, match=msg):
        C.check(cal, "f.pt", "meta-llama/Llama-3.1-8B", *args)


def test_check_model_mismatch_and_waiver(monkeypatch):
    with pytest.raises(C.CalibrationError, match="made for 'meta-llama/Llama-3.1-8B'"):
        C.check(fake(), "f.pt", "meta-llama/Llama-3.1-8B-Instruct", 32, 8, 128)
    with pytest.raises(C.CalibrationError, match="does not record its model"):
        C.check(fake(model=None), "f.pt", "meta-llama/Llama-3.1-8B", 32, 8, 128)
    monkeypatch.setenv(C.ENV_ANY_MODEL, "1")
    C.check(fake(), "f.pt", "meta-llama/Llama-3.1-8B-Instruct", 32, 8, 128)  # waived
    C.check(fake(model=None), "f.pt", "meta-llama/Llama-3.1-8B", 32, 8, 128)
    with pytest.raises(C.CalibrationError, match="28 layers"):  # the waiver never skips the shape checks
        C.check(fake(layers=28), "f.pt", "meta-llama/Llama-3.1-8B-Instruct", 32, 8, 128)


def test_check_not_a_calibration():
    with pytest.raises(C.CalibrationError, match="not a kv4 calibration file"):
        C.check({"weights": 1}, "f.pt", "meta-llama/Llama-3.1-8B", 32, 8, 128)


def test_manifest_hashes_match_bundled_and_paper_files():
    man = json.loads((BUNDLE / "manifest.json").read_text())
    assert len(man["files"]) == 7
    assert sorted(p.name for p in BUNDLE.glob("*.pt")) == sorted(man["files"])
    for name, e in man["files"].items():
        h = hashlib.sha256((BUNDLE / name).read_bytes()).hexdigest()
        assert h == e["sha256"], name
        paper = ROOT / "results" / "calib" / name
        if paper.exists():
            assert hashlib.sha256(paper.read_bytes()).hexdigest() == h, f"{name} differs from results/calib"
        assert C.model_key(e["calibrated_on"]) in {C.model_key(s) for s in e["serves"]}


def test_bundled_file_contents_fit_their_models():
    torch = pytest.importorskip("torch")
    man = json.loads((BUNDLE / "manifest.json").read_text())
    for name, e in man["files"].items():
        cal = torch.load(BUNDLE / name, map_location="cpu", weights_only=True)
        assert cal["model"] == e["calibrated_on"], name
        layers, heads = SHAPES[e["calibrated_on"]]
        for served in e["serves"]:
            C.check(cal, name, served, layers, heads, 128)


def test_prebuilt_absent_or_disabled(monkeypatch):
    pytest.importorskip("torch")  # 11-29: prebuilt() imports torch before the module (libc10 by soname)
    assert _build.prebuilt("no_such_module") is None
    monkeypatch.setenv("KV4_JIT", "1")
    assert _build.prebuilt("decode_fp4") is None
    assert set(_build.PREBUILT) == {"decode_fp4", "store_fp4", "merge", "decode_fp4_k8"}
    assert all(_build.SM90A in flags for _, flags in _build.MODULES.values())
    assert all("--use_fast_math" not in f for f in _build.MODULES["store_fp4"][1])

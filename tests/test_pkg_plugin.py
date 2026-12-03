"""pkg-0.1: kv4_vllm.register() defaults and refusals, without a GPU (vLLM installed; each case in its own process
because register() patches vLLM classes). Skipped where vLLM is not importable."""
import json
import os
import subprocess
import sys
import textwrap

import pytest

pytest.importorskip("vllm")

PRE = """
import json, os, sys
from vllm.platforms import current_platform
from vllm.platforms.interface import DeviceCapability
cap = json.loads(os.environ["T_CAP"])
type(current_platform).is_cuda = lambda self=None: cap is not None
type(current_platform).get_device_capability = classmethod(lambda cls, device_id=0: DeviceCapability(*cap) if cap else None)
import kv4_vllm
kv4_vllm.register()
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.model_executor.layers.quantization.turboquant.config import TurboQuantConfig
out = {"path": AttentionBackendEnum.ULTRAQUANT.get_path(),
       "env": {k: os.environ.get(k) for k in ("KV4_FORMAT", "KV4_KMEAN", "KV4_SINKS", "KV4_BOUNDARY")}}
"""


def run(cap, body="", **env):
    code = PRE + textwrap.dedent(body) + "\nprint('T_OUT ' + json.dumps(out))\n"
    e = {k: v for k, v in os.environ.items() if not k.startswith("KV4_")}
    e.update(T_CAP=json.dumps(cap), **env)
    p = subprocess.run([sys.executable, "-c", code], env=e, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-3000:]
    line = [x for x in p.stdout.splitlines() if x.startswith("T_OUT ")][0]
    return json.loads(line[6:]), p.stdout + p.stderr


def test_hopper_registers_with_recipe_defaults():
    out, _ = run([9, 0])
    assert out["path"].startswith("kv4_vllm.backend")
    assert out["env"] == {"KV4_FORMAT": "nvfp4", "KV4_KMEAN": "1", "KV4_SINKS": "1", "KV4_BOUNDARY": None}


def test_explicit_settings_win_and_recipe_off():
    out, _ = run([9, 0], KV4_KMEAN="0", KV4_FORMAT="mxfp4")
    assert out["env"]["KV4_KMEAN"] == "0" and out["env"]["KV4_FORMAT"] == "mxfp4" and out["env"]["KV4_SINKS"] == "1"
    out, _ = run([9, 0], KV4_RECIPE="0")
    assert out["env"] == {"KV4_FORMAT": None, "KV4_KMEAN": None, "KV4_SINKS": None, "KV4_BOUNDARY": None}


@pytest.mark.parametrize("cap", [[8, 0], [10, 0], [8, 9], None])
def test_non_hopper_does_not_register(cap):
    out, log = run(cap)
    assert not out["path"].startswith("kv4_vllm"), out
    assert out["env"]["KV4_FORMAT"] is None  # no recipe defaults either: the stock path is left alone
    assert "kv4_vllm: not registered" in log


def test_plugin_off():
    out, log = run([9, 0], KV4_VLLM="0")
    assert not out["path"].startswith("kv4_vllm") and out["env"]["KV4_FORMAT"] is None


BOUNDARY = """
import kv4_vllm as K
class MC:  # get_boundary_skip_layers reads only these for a dense model
    is_hybrid = False
    def get_num_layers_by_block_type(self, *a, **k): return 32
    def get_total_num_hidden_layers(self): return 32
K._STATE["cache_dtype"] = "ultraquant_4bit"
out["uq"] = TurboQuantConfig.get_boundary_skip_layers(MC())
K._STATE["cache_dtype"] = "turboquant_k8v4"
try:
    out["tq"] = TurboQuantConfig.get_boundary_skip_layers(MC())
except Exception as e:  # vLLM's own function on the stand-in config: anything but the recipe's ["0"]
    out["tq"] = "stock:" + type(e).__name__
"""


def test_recipe_boundary_only_for_ultraquant():
    out, _ = run([9, 0], BOUNDARY)
    assert out["uq"] == ["0"]
    assert out["tq"] != ["0"]


def test_explicit_boundary_applies_to_all_as_before():
    out, _ = run([9, 0], BOUNDARY, KV4_BOUNDARY="0+39")
    assert out["uq"] == ["0", "39"] and out["tq"] == ["0", "39"]

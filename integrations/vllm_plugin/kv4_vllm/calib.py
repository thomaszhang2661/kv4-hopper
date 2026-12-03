"""Calibration lookup and checks for the recipe (pkg-0.1, 11-24 review: no silent fallback).

The recipe needs per-layer constants (`mu_k`, NVFP4 tensor scales) made for the served model (`kv4-calibrate`,
bench/calib_kv.py). Lookup: `KV4_CALIB=<path>` if set, else the bundled file listed for the served model in
kv4_hopper/calib/manifest.json. The file is then checked against the model: number of layers, KV heads and head
dimension of every layer's `mu_k`, and the model it was made for (`model` entry of the file, compared by the last
path component, so `meta-llama/Llama-3.1-8B`, a local directory `.../Llama-3.1-8B` and a Hugging Face cache path
`.../models--meta-llama--Llama-3.1-8B/snapshots/<hash>` all match; `-Instruct` does not match the base model).
The manifest also lists other checkpoints a calibration was used with in the paper (Qwen2.5-72B-Instruct's file
with RedHatAI's FP8-dynamic weights). `KV4_CALIB_ANY_MODEL=1` waives only the model-name check (untested: e.g. a
fine-tune of the same architecture); the shape checks always apply.

Pure Python apart from reading the manifest: the checks take plain numbers, so they are unit-tested without vLLM.
"""
from __future__ import annotations

import json
import os
import re
from importlib import resources

ENV_PATH = "KV4_CALIB"
ENV_ANY_MODEL = "KV4_CALIB_ANY_MODEL"
_HOW = ("Create one with `kv4-calibrate --model <model> --out <file>` (pip install \"kv4-hopper[calib]\") and pass "
        "it as KV4_CALIB=<file>, or set KV4_VLLM=0 to use vLLM's own ultraquant_4bit path.")


class CalibrationError(RuntimeError):
    """The recipe cannot run with the calibration at hand; the message says why and how to fix it."""


def model_key(model: str) -> str:
    """The comparable name of a model id or path: its last component, lower case (see the module docstring)."""
    m = str(model).rstrip("/")
    hf = re.search(r"models--([^/]+)--([^/]+)", m)
    if hf:
        return hf.group(2).lower()
    return m.rsplit("/", 1)[-1].lower()


def model_label(model: str) -> str:
    """A readable id for messages: `org/name` for a Hugging Face cache path (`.../models--org--name/snapshots/<hash>`),
    else the string as given (11-29: the wheel test showed the bare snapshot path in the "no calibration" error)."""
    m = str(model).rstrip("/")
    hf = re.search(r"models--([^/]+)--([^/]+)", m)
    return f"{hf.group(1)}/{hf.group(2)}" if hf else m


def manifest() -> dict:
    return json.loads(resources.files("kv4_hopper.calib").joinpath("manifest.json").read_text())


def bundled_path(name: str) -> str:
    return str(resources.files("kv4_hopper.calib").joinpath(name))


def accepted_models(calibrated_on: str, man: dict | None = None) -> set[str]:
    """Model keys a calibration made on `calibrated_on` may serve: itself, plus the manifest's `serves` list of the
    entry calibrated on the same model."""
    man = manifest() if man is None else man
    keys = {model_key(calibrated_on)}
    for e in man["files"].values():
        if model_key(e["calibrated_on"]) == model_key(calibrated_on):
            keys |= {model_key(s) for s in e["serves"]}
    return keys


def resolve(served: str, man: dict | None = None) -> tuple[str, str]:
    """-> (path, source) with source "KV4_CALIB" or "bundled". Raises CalibrationError when there is none."""
    p = os.environ.get(ENV_PATH)
    if p:
        if not os.path.isfile(p):
            raise CalibrationError(f"kv4-hopper: KV4_CALIB={p!r} is not a file. {_HOW}")
        return p, ENV_PATH
    man = manifest() if man is None else man
    key = model_key(served)
    for name, e in man["files"].items():
        if key in {model_key(s) for s in e["serves"]}:
            return bundled_path(name), "bundled"
    names = ", ".join(s for e in man["files"].values() for s in e["serves"])
    raise CalibrationError(f"kv4-hopper: no calibration for model {model_label(served)!r}. Bundled calibrations: {names}. {_HOW}")


def check(cal, path: str, served: str, n_layers: int, n_kv_heads: int, head_size: int,
          man: dict | None = None) -> None:
    """Raise CalibrationError if the calibration `cal` (the loaded file) does not fit the served model.
    n_kv_heads: the model's total KV heads (before tensor-parallel sharding)."""
    if not isinstance(cal, dict) or not isinstance(cal.get("layers"), (list, tuple)):
        raise CalibrationError(f"kv4-hopper: {path} is not a kv4 calibration file (no 'layers' list). {_HOW}")
    errs = []
    if len(cal["layers"]) != n_layers:
        errs.append(f"{len(cal['layers'])} layers in the file, {n_layers} in the model")
    for i, lay in enumerate(cal["layers"]):
        mu = lay.get("mu_k") if isinstance(lay, dict) else None
        shape = tuple(getattr(mu, "shape", ()))
        if shape != (n_kv_heads, head_size):
            errs.append(f"layer {i}: K mean of shape {shape}, the model needs ({n_kv_heads}, {head_size}) "
                        f"(KV heads, head dimension)")
            break
        missing = [k for k in ("ts_k", "ts_k_nomean", "ts_v") if k not in lay]
        if missing:
            errs.append(f"layer {i}: missing {', '.join(missing)}")
            break
    made_for = cal.get("model")
    if os.environ.get(ENV_ANY_MODEL) != "1":
        if not made_for:
            errs.append("the file does not record its model (set KV4_CALIB_ANY_MODEL=1 to use it anyway)")
        elif model_key(served) not in accepted_models(made_for, man):
            errs.append(f"made for {made_for!r}, the served model is {model_label(served)!r} (a calibration is per model: an "
                        f"Instruct model needs its own; KV4_CALIB_ANY_MODEL=1 skips this check, untested)")
    if errs:
        raise CalibrationError(f"kv4-hopper: calibration {path} does not fit the model: " + "; ".join(errs)
                               + f". {_HOW}")

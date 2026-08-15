"""Smoke tests: the environment is sane, and reports itself honestly."""

from __future__ import annotations

import torch

from ttt.env import (
    describe_environment,
    hf_cache_dir,
    resolve_device,
    resolve_dtype,
    supports_bfloat16,
)


def test_torch_imports_and_computes():
    x = torch.randn(4, 4)
    assert torch.matmul(x, x).shape == (4, 4)


def test_resolve_device_explicit_wins():
    assert resolve_device("cpu").type == "cpu"


def test_resolve_device_auto_matches_availability():
    expected = "cuda" if torch.cuda.is_available() else "cpu"
    assert resolve_device("auto").type == expected


def test_cpu_never_claims_bfloat16():
    assert supports_bfloat16(torch.device("cpu")) is False


def test_auto_dtype_falls_back_to_float32_on_cpu():
    assert resolve_dtype("auto", torch.device("cpu")) is torch.float32


def test_bfloat16_on_cpu_is_refused_loudly():
    # Silently downgrading precision would corrupt a stability result, so the
    # only acceptable behaviour is an error that names the fix.
    try:
        resolve_dtype("bfloat16", torch.device("cpu"))
    except ValueError as exc:
        assert "nedc_012" in str(exc)
    else:
        raise AssertionError("expected bfloat16-on-cpu to raise")


def test_unknown_dtype_raises():
    try:
        resolve_dtype("float8", torch.device("cpu"))
    except ValueError as exc:
        assert "float8" in str(exc)
    else:
        raise AssertionError("expected unknown dtype to raise")


def test_hf_cache_is_on_shared_home():
    # /tmp is node-local: a cache resolved there would be empty on the compute
    # node even though the login node populated it.
    cache = hf_cache_dir()
    assert not cache.startswith("/tmp"), f"HF cache must live under /home, got {cache}"


def test_describe_environment_records_the_essentials():
    info = describe_environment(torch.device("cpu"))
    for key in ("host", "torch", "device", "cuda_available", "bf16", "hf_cache", "hf_offline"):
        assert key in info
    assert info["device"] == "cpu"

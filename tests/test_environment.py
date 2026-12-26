"""Smoke tests: the environment is sane, and reports itself honestly."""

from __future__ import annotations

import pytest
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


def test_bfloat16_support_is_decided_by_compute_capability(monkeypatch):
    """Regression: `torch.cuda.is_bf16_supported()` counts *emulation* as support.

    On this cluster it returns True for a GTX 980 Ti (sm_52) and a Tesla P40
    (sm_61), where bf16 runs in software. Deferring to it would let `--dtype
    auto` select bf16 on a Maxwell card and then crawl, while every log line
    reported a healthy configuration.
    """
    from ttt import env

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *a, **k: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (6, 1))
    assert env.supports_bfloat16(torch.device("cuda")) is False

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (8, 6))
    assert env.supports_bfloat16(torch.device("cuda")) is True


def test_auto_dtype_refuses_bfloat16_on_pre_ampere(monkeypatch):
    from ttt import env

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (7, 5))
    assert env.resolve_dtype("auto", torch.device("cuda")) is torch.float32
    with pytest.raises(ValueError, match="nedc_012"):
        env.resolve_dtype("bfloat16", torch.device("cuda"))

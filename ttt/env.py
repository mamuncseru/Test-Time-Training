"""Device, dtype, and cache resolution.

This is the only module that decides what hardware a run lands on. It is
deliberately permissive about *missing* hardware -- the whole test suite runs on
the login node, which has no GPU -- and strict about *silent* substitution: a
run that asked for bfloat16 and got float32 says so in its environment record,
because that difference has shown up as a stability result before.
"""

from __future__ import annotations

import os
import platform
from typing import Any

import torch


def resolve_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# bfloat16 is a hardware feature of Ampere (sm_80) and later. Everything below
# that can only emulate it.
AMPERE = 8


def supports_bfloat16(device: torch.device) -> bool:
    """True only where bf16 is *native*, not merely emulated.

    Compute capability is the authority here, **not**
    `torch.cuda.is_bf16_supported()`, which returns True on this cluster's
    GTX 980 Ti (sm_52) and Tesla P40 (sm_61) because it counts emulation as
    support. Trusting it would let `--dtype auto` pick bf16 on a Maxwell card
    and crawl, while reporting a healthy configuration.

    Of the GPU nodes here only the A40 (`nedc_012`, sm_86) qualifies.
    """
    if device.type != "cuda":
        return False
    major, _ = torch.cuda.get_device_capability(device)
    return major >= AMPERE


_NAMED_DTYPES = {
    "float32": torch.float32,
    "fp32": torch.float32,
    "float16": torch.float16,
    "fp16": torch.float16,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
}


def dtype_from_name(name: str) -> torch.dtype:
    """Name -> dtype, with no hardware opinion.

    Adapter parameters are chosen independently of the base model's dtype (fp32
    adapters over a bf16 base is the stable combination), so this deliberately
    skips the capability check that `resolve_dtype` applies.
    """
    if name not in _NAMED_DTYPES:
        raise ValueError(f"unknown dtype {name!r}; expected one of {sorted(_NAMED_DTYPES)}")
    return _NAMED_DTYPES[name]


def resolve_dtype(requested: str, device: torch.device) -> torch.dtype:
    if requested == "auto":
        return torch.bfloat16 if supports_bfloat16(device) else torch.float32
    dtype = dtype_from_name(requested)
    if dtype is torch.bfloat16 and not supports_bfloat16(device):
        raise ValueError(
            f"bfloat16 requested but {device} has no native bf16; "
            "use --dtype float32 or run on the A40 node (nedc_012)"
        )
    return dtype


def hf_cache_dir() -> str:
    """Where transformers will look for weights.

    Compute nodes have no outbound network, so this must resolve to the shared
    `/home` cache that the login node populated -- not to a node-local path.
    """
    for var in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        if os.environ.get(var):
            return os.environ[var]
    home = os.environ.get("HF_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface")
    return os.path.join(home, "hub")


def is_offline() -> bool:
    return any(
        os.environ.get(var, "").lower() in ("1", "true", "yes")
        for var in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
    )


def describe_environment(device: torch.device | None = None) -> dict[str, Any]:
    """A record of what the run actually got, saved alongside every result."""
    device = device or resolve_device()
    info: dict[str, Any] = {
        "host": platform.node(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "bf16": supports_bfloat16(device),
        "hf_cache": hf_cache_dir(),
        "hf_offline": is_offline(),
        "slurm_job": os.environ.get("SLURM_JOB_ID"),
    }
    if device.type == "cuda":
        info["gpu_name"] = torch.cuda.get_device_name(device)
        info["gpu_memory_gb"] = round(
            torch.cuda.get_device_properties(device).total_memory / 1024**3, 1
        )
        info["capability"] = ".".join(str(c) for c in torch.cuda.get_device_capability(device))
    return info

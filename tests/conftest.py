"""Shared fixtures. Everything here runs on CPU with no network access."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture
def cpu_device():
    import torch

    return torch.device("cpu")

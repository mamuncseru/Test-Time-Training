"""Proving the model came back, and the full-finetune scope that needs proving.

A TTT run makes one claim it cannot be trusted on without evidence: *the model
that answered instance 500 is the model that answered instance 1.* If any state
leaks between instances, accuracy becomes a function of evaluation order, and
the headline number is measuring cumulative drift instead of adaptation.

So there are two fingerprints:

`fingerprint` is byte-exact -- it hashes the raw bytes of every parameter and
buffer. Nothing can change without it changing. It also costs a full copy of
the model to host memory, so runs take it once at the start and once at the end.

`fast_fingerprint` reduces each tensor to `(sum, sum-of-squares, absmax)` in
float64 on-device. Cheap enough to check after *every* instance. In principle
two different tensors could collide; in practice a leaked gradient step moves
all three statistics, and the byte-exact check at the end backstops it.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import torch
from torch import nn


def _iter_state(model: nn.Module):
    yield from sorted(model.named_parameters(), key=lambda kv: kv[0])
    yield from sorted(model.named_buffers(), key=lambda kv: kv[0])


def fingerprint(model: nn.Module) -> str:
    """Byte-exact hash of every parameter and buffer."""
    digest = hashlib.sha256()
    for name, tensor in _iter_state(model):
        digest.update(name.encode())
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(str(tensor.dtype).encode())
        flat = tensor.detach().to("cpu").contiguous()
        digest.update(flat.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def fast_fingerprint(model: nn.Module) -> str:
    """Cheap per-tensor statistics hash, safe to call after every instance.

    Every reduction accumulates directly in float64 rather than casting the
    tensor first. A 151k x 896 embedding table would otherwise materialise a
    1 GB temporary on each of the ~300 tensors, several hundred times per run.
    """
    digest = hashlib.sha256()
    with torch.no_grad():
        for name, tensor in _iter_state(model):
            t = tensor.detach()
            if t.numel() == 0:
                stats = (0.0, 0.0, 0.0)
            else:
                total = float(t.sum(dtype=torch.float64))
                energy = float(torch.linalg.vector_norm(t, dtype=torch.float64) ** 2)
                # abs().max() would copy the tensor; the extremes suffice.
                extreme = max(abs(float(t.max())), abs(float(t.min())))
                stats = (total, energy, extreme)
            digest.update(name.encode())
            digest.update(repr(stats).encode())
    return digest.hexdigest()


@dataclass
class ParameterSnapshot:
    """Saved values for a set of named parameters, and the way back.

    Used by the `last-k` / `full` scopes, where adaptation writes directly into
    the model's own weights and there is no structural trick to fall back on.
    Restoring is a `copy_` per tensor, which is exact for a saved clone -- but
    note that it costs a full copy of every adapted tensor in GPU memory, which
    is why LoRA is the default and this is the comparison arm.
    """

    saved: dict[str, torch.Tensor] = field(default_factory=dict)

    @classmethod
    def capture(cls, model: nn.Module, names: list[str]) -> "ParameterSnapshot":
        table = dict(model.named_parameters())
        missing = [n for n in names if n not in table]
        if missing:
            raise KeyError(f"cannot snapshot unknown parameters: {missing}")
        return cls(saved={n: table[n].detach().clone() for n in names})

    def restore(self, model: nn.Module) -> None:
        table = dict(model.named_parameters())
        with torch.no_grad():
            for name, value in self.saved.items():
                table[name].data.copy_(value)

    def n_elements(self) -> int:
        return sum(t.numel() for t in self.saved.values())

    def n_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.saved.values())


class StateLeak(AssertionError):
    """Raised when a model failed to return to its pre-adaptation state."""


@dataclass
class RevertGuard:
    """Records a fingerprint on entry and insists on it later.

    `mode="fast"` is the every-instance check; `mode="full"` is the byte-exact
    one worth paying for at the boundaries of a run.
    """

    model: nn.Module
    mode: str = "fast"
    baseline: str = ""

    def __post_init__(self) -> None:
        self.baseline = self._take()

    def _take(self) -> str:
        return fingerprint(self.model) if self.mode == "full" else fast_fingerprint(self.model)

    def check(self, context: str = "") -> None:
        current = self._take()
        if current != self.baseline:
            where = f" after {context}" if context else ""
            raise StateLeak(
                f"base model state changed{where} ({self.mode} fingerprint "
                f"{self.baseline[:12]} -> {current[:12]}). Adaptation leaked into the "
                "frozen weights; results would depend on evaluation order."
            )

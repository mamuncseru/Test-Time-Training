"""One interface over every trainable scope, and the guarantee that it unwinds.

The inner loop should not know whether it is training a rank-8 adapter or the
top two decoder layers, so all scopes expose the same four operations:
`parameters()`, `reset()`, `remove()`, `delta_norm()`. Swapping scope becomes a
config change, which is what makes the scope ablation cheap to run.

`adapted()` is the only sanctioned entry point. It removes the adapter in a
`finally:` block, so an OOM, a NaN, or a keyboard interrupt mid-instance still
leaves the frozen model intact. Every path that adapts a model must go through
it -- a bare `inject_lora` that raises before its matching `remove` is exactly
the leak the benchmark cannot tolerate.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field

import torch
from torch import nn

from ttt.adapt.lora import LoRAHandle, inject_lora
from ttt.adapt.snapshot import ParameterSnapshot
from ttt.config import AdaptConfig
from ttt.env import dtype_from_name
from ttt.models.build import decoder_layers, freeze
from ttt.rng import torch_generator


@dataclass
class NullAdapter:
    """The `frozen` arm's adapter: nothing is trainable, nothing to undo."""

    model: nn.Module

    def parameters(self) -> list[nn.Parameter]:
        return []

    def n_trainable(self) -> int:
        return 0

    def reset(self, generator: torch.Generator | None = None) -> None:
        return None

    def remove(self) -> None:
        return None

    def delta_norm(self) -> float:
        return 0.0

    def base_norm(self) -> float:
        return 0.0

    @property
    def is_identity(self) -> bool:
        return True

    def describe(self) -> dict:
        return {"scope": "none", "n_trainable": 0}


@dataclass
class SnapshotAdapter:
    """Direct fine-tuning of real weights, made reversible by a saved clone.

    The comparison arm for LoRA. It is strictly more expressive and strictly
    more dangerous: the weights genuinely change, so reverting is an act of
    bookkeeping rather than a structural fact, and a missed `restore()` silently
    contaminates every later instance. It also holds a full copy of every
    adapted tensor for the lifetime of the instance.
    """

    model: nn.Module
    names: list[str]
    snapshot: ParameterSnapshot
    scope_name: str = "last-k"
    _removed: bool = False

    def parameters(self) -> list[nn.Parameter]:
        table = dict(self.model.named_parameters())
        return [table[n] for n in self.names]

    def n_trainable(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def reset(self, generator: torch.Generator | None = None) -> None:
        self.snapshot.restore(self.model)

    def remove(self) -> None:
        if self._removed:
            return
        self.snapshot.restore(self.model)
        for param in self.parameters():
            param.requires_grad_(False)
        self._removed = True

    def delta_norm(self) -> float:
        table = dict(self.model.named_parameters())
        with torch.no_grad():
            total = sum(
                float(torch.linalg.vector_norm((table[n].detach() - saved).float()) ** 2)
                for n, saved in self.snapshot.saved.items()
            )
        return float(total**0.5)

    def base_norm(self) -> float:
        with torch.no_grad():
            total = sum(
                float(torch.linalg.vector_norm(t.float()) ** 2)
                for t in self.snapshot.saved.values()
            )
        return float(total**0.5)

    @property
    def is_identity(self) -> bool:
        return self.delta_norm() == 0.0

    def describe(self) -> dict:
        return {
            "scope": self.scope_name,
            "n_trainable": self.n_trainable(),
            "n_tensors": len(self.names),
            "snapshot_bytes": self.snapshot.n_bytes(),
        }


def _last_k_parameter_names(model: nn.Module, k: int) -> list[str]:
    """Fully-qualified parameter names belonging to the top `k` decoder layers.

    Matched by module identity rather than by name prefix, so it does not care
    whether the stack is called `model.layers` or `transformer.h`.
    """
    layers = decoder_layers(model)
    if k < 1:
        raise ValueError(f"last_k_layers must be >= 1, got {k}")
    chosen = layers[max(0, len(layers) - k) :]
    selected = {id(m) for layer in chosen for m in layer.modules()}

    names: list[str] = []
    for name, module in model.named_modules():
        if id(module) not in selected:
            continue
        for pname, _ in module.named_parameters(recurse=False):
            names.append(f"{name}.{pname}" if name else pname)
    return names


def build_adapter(model: nn.Module, cfg: AdaptConfig, seed: int | tuple = 0):
    """The adapter implied by `cfg.scope`, freshly initialised.

    "Freshly" is deliberate: an adapter is built per instance, never reused. A
    carried-over adapter would make instance `i`'s result depend on instances
    `0..i-1`, which is the same order-dependence the revert guarantee exists to
    rule out.
    """
    if cfg.scope == "none":
        return NullAdapter(model=model)

    if cfg.scope == "lora":
        return inject_lora(
            model,
            targets=tuple(cfg.lora_targets),
            rank=cfg.lora_rank,
            alpha=float(cfg.lora_alpha),
            param_dtype=dtype_from_name(cfg.param_dtype),
            seed=seed,
            last_k_layers=cfg.lora_last_k or None,
        )

    if cfg.scope in ("last-k", "full"):
        if cfg.scope == "full":
            names = [n for n, _ in model.named_parameters()]
        else:
            names = _last_k_parameter_names(model, cfg.last_k_layers)
        if not names:
            raise ValueError(f"scope {cfg.scope!r} selected no parameters")
        table = dict(model.named_parameters())
        for name in names:
            table[name].requires_grad_(True)
        return SnapshotAdapter(
            model=model,
            names=names,
            snapshot=ParameterSnapshot.capture(model, names),
            scope_name=cfg.scope,
        )

    raise ValueError(f"unknown scope {cfg.scope!r}")


@contextmanager
def adapted(model: nn.Module, cfg: AdaptConfig, seed: int | tuple = 0):
    """Adapt inside the block; the frozen model is restored on the way out.

    The `finally:` is the whole point — an exception raised mid-adaptation must
    not leave a half-trained adapter attached to a model that later instances
    will reuse.
    """
    adapter = build_adapter(model, cfg, seed)
    try:
        yield adapter
    finally:
        adapter.remove()
        freeze(model)


def adapter_generator(seed: int | tuple, device: str = "cpu") -> torch.Generator:
    return torch_generator(seed, "adapter", device=device)


__all__ = [
    "NullAdapter",
    "SnapshotAdapter",
    "LoRAHandle",
    "build_adapter",
    "adapted",
    "adapter_generator",
]

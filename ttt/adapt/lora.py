"""Minimal LoRA: the adaptation surface, and the reason reverting is exact.

A test-time-training system lives or dies on the guarantee that instance `i+1`
sees the same model instance `i` did. LoRA gives that guarantee structurally
rather than by careful bookkeeping:

- `B` is zero-initialised, so a freshly injected adapter computes
  `base(x) + 0`. Step 0 is **bit-identical** to the frozen model, not merely
  close to it.
- The base weights are never written to. Adaptation only ever moves `A` and
  `B`, which live in modules that did not exist a moment ago.
- Reverting is deleting those modules. There is no arithmetic to undo, so no
  drift accumulates over a long run.

Written in-repo rather than pulled from `peft` because the revert guarantee is
the actual research artefact here, and it should be readable in one file.

The wrapper also carries the fp32-over-bf16 trick: adapter parameters stay
float32 while the base model runs in bfloat16. bf16 has ~3 decimal digits of
mantissa, and a LoRA update at a sensible learning rate is far smaller than
that -- kept in bf16, the updates round to zero early and then, once the
optimiser compensates by growing them, overshoot into NaN.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
from torch import nn

from ttt.rng import torch_generator


def linear_dims(module: nn.Module) -> tuple[int, int]:
    """`(in_features, out_features)` for the linear-ish layers we adapt."""
    if isinstance(module, nn.Linear):
        return module.in_features, module.out_features
    # GPT-2 stores its projections as Conv1D with a transposed (in, out) weight.
    if type(module).__name__ == "Conv1D" and hasattr(module, "weight"):
        return module.weight.shape[0], module.weight.shape[1]
    raise TypeError(f"cannot infer LoRA dimensions for {type(module).__name__}")


class LoRALinear(nn.Module):
    """`base(x) + (alpha/r) * B @ A @ x`, with `base` frozen and `B` zero at birth."""

    def __init__(
        self,
        base: nn.Module,
        rank: int,
        alpha: float,
        param_dtype: torch.dtype = torch.float32,
        generator: torch.Generator | None = None,
    ) -> None:
        super().__init__()
        if rank < 1:
            raise ValueError(f"LoRA rank must be >= 1, got {rank}")
        in_features, out_features = linear_dims(base)
        self.base = base
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        device = next(base.parameters()).device
        self.lora_A = nn.Parameter(
            torch.empty(rank, in_features, dtype=param_dtype, device=device)
        )
        self.lora_B = nn.Parameter(
            torch.zeros(out_features, rank, dtype=param_dtype, device=device)
        )
        for param in self.base.parameters():
            param.requires_grad_(False)
        self.reset_parameters(generator)

    def reset_parameters(self, generator: torch.Generator | None = None) -> None:
        """Back to the identity map: `A` re-drawn, `B` zeroed.

        The bound is Kaiming-uniform's for `a=sqrt(5)`, which reduces to
        `1/sqrt(fan_in)` -- spelled out rather than delegated to
        `nn.init.kaiming_uniform_` because that helper takes no generator, and a
        per-instance adapter has to be reproducible.
        """
        bound = 1.0 / math.sqrt(self.lora_A.shape[1])
        with torch.no_grad():
            if generator is not None and generator.device.type != self.lora_A.device.type:
                drawn = torch.empty_like(self.lora_A, device="cpu").uniform_(
                    -bound, bound, generator=generator
                )
                self.lora_A.copy_(drawn)
            else:
                self.lora_A.uniform_(-bound, bound, generator=generator)
            self.lora_B.zero_()

    @property
    def is_identity(self) -> bool:
        return bool(torch.all(self.lora_B == 0))

    def delta_norm(self) -> float:
        """Frobenius norm of the effective weight update `(alpha/r) * B @ A`."""
        with torch.no_grad():
            return float(torch.linalg.matrix_norm(self.lora_B @ self.lora_A) * self.scaling)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        h = x.to(self.lora_A.dtype)
        delta = nn.functional.linear(nn.functional.linear(h, self.lora_A), self.lora_B)
        return out + (delta * self.scaling).to(out.dtype)


@dataclass
class LoRAHandle:
    """Everything needed to train an adapter and then make it not exist."""

    model: nn.Module
    sites: list[tuple[str, nn.Module, str, nn.Module]] = field(default_factory=list)
    wrappers: list[LoRALinear] = field(default_factory=list)
    rank: int = 0
    alpha: float = 0.0
    _removed: bool = False

    def parameters(self) -> list[nn.Parameter]:
        return [p for w in self.wrappers for p in (w.lora_A, w.lora_B)]

    def n_trainable(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def reset(self, generator: torch.Generator | None = None) -> None:
        for wrapper in self.wrappers:
            wrapper.reset_parameters(generator)

    @property
    def is_identity(self) -> bool:
        return all(w.is_identity for w in self.wrappers)

    def delta_norm(self) -> float:
        """Total size of the update, summed in quadrature across sites."""
        return float(math.sqrt(sum(w.delta_norm() ** 2 for w in self.wrappers)))

    def base_norm(self) -> float:
        """Norm of the weights the update is added to — the scale to judge it against."""
        with torch.no_grad():
            total = sum(
                float(torch.linalg.matrix_norm(w.base.weight.detach().float()) ** 2)
                for w in self.wrappers
                if hasattr(w.base, "weight")
            )
        return float(math.sqrt(total))

    def remove(self) -> None:
        """Put the original modules back. Idempotent, so `finally:` is safe."""
        if self._removed:
            return
        for _, parent, attr, original in self.sites:
            setattr(parent, attr, original)
        self._removed = True
        self.wrappers.clear()

    def describe(self) -> dict:
        return {
            "scope": "lora",
            "rank": self.rank,
            "alpha": self.alpha,
            "n_sites": len(self.sites),
            "n_trainable": self.n_trainable(),
            "sites": [name for name, _, _, _ in self.sites],
        }


def find_lora_sites(model: nn.Module, targets: tuple[str, ...]) -> list[tuple[str, nn.Module, str]]:
    """`(full_name, parent, attr)` for every adaptable module matching `targets`.

    Matching is on the *last* name component, so `q_proj` selects
    `model.layers.7.self_attn.q_proj` at every depth without the caller writing
    out an index. The list is materialised before any surgery: mutating modules
    while walking `named_modules()` skips siblings.
    """
    found = []
    for name, module in list(model.named_modules()):
        if not name:
            continue
        attr = name.rsplit(".", 1)[-1]
        if attr not in targets:
            continue
        try:
            linear_dims(module)
        except TypeError:
            continue
        parent_name = name.rsplit(".", 1)[0] if "." in name else ""
        parent = model.get_submodule(parent_name) if parent_name else model
        found.append((name, parent, attr))
    return found


def inject_lora(
    model: nn.Module,
    targets: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj"),
    rank: int = 8,
    alpha: float = 16.0,
    param_dtype: torch.dtype = torch.float32,
    seed: int | tuple = 0,
    last_k_layers: int | None = None,
) -> LoRAHandle:
    """Wrap every matching projection in a fresh, zero-initialised adapter.

    `last_k_layers` restricts injection to the top of the stack; `None` adapts
    every layer.
    """
    sites = find_lora_sites(model, tuple(targets))
    if last_k_layers is not None:
        sites = _restrict_to_last_k(model, sites, last_k_layers)
    if not sites:
        raise ValueError(
            f"no adaptable modules matched {targets!r}; "
            f"check the architecture's projection names"
        )

    generator = torch_generator(seed, "lora")
    handle = LoRAHandle(model=model, rank=rank, alpha=alpha)
    for name, parent, attr in sites:
        original = getattr(parent, attr)
        wrapper = LoRALinear(original, rank, alpha, param_dtype, generator)
        setattr(parent, attr, wrapper)
        handle.sites.append((name, parent, attr, original))
        handle.wrappers.append(wrapper)
    return handle


def _restrict_to_last_k(
    model: nn.Module, sites: list[tuple[str, nn.Module, str]], k: int
) -> list[tuple[str, nn.Module, str]]:
    from ttt.models.build import decoder_layers

    n_layers = len(decoder_layers(model))
    if k >= n_layers:
        return sites
    keep = {str(i) for i in range(n_layers - k, n_layers)}
    out = []
    for name, parent, attr in sites:
        parts = name.split(".")
        index = next((p for p in parts if p.isdigit()), None)
        if index is not None and index in keep:
            out.append((name, parent, attr))
    return out

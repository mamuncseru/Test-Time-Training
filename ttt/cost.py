"""What an answer cost: FLOPs, wall-clock, and peak memory.

"Accuracy gain against compute cost" is the headline claim, so the denominator
deserves as much care as the numerator. Three things are measured, and they
disagree on purpose:

**Analytic FLOPs** are the primary metric. They are implementation- and
hardware-independent, which is what makes "TTT versus a longer prompt" a fair
question rather than a statement about how well each path happens to be
batched.

**Wall-clock** is recorded but secondary. A batch of 16 short LoRA sequences and
one long forward pass can have very different FLOP counts and near-identical
runtimes on a GPU that neither saturates.

**Peak memory** is what actually decides whether an approach is deployable.
TTT's backward pass holds activations that a frozen forward never materialises.

The FLOP model is the standard `2 * params * tokens` for a forward pass, plus
the quadratic attention term, which is not negligible here: a 16-demo prompt
runs to ~800 tokens.

Backward cost depends on the scope, and getting this wrong would flatter TTT by
roughly a third:

    full fine-tune   forward + input-grads + weight-grads   ~= 3x forward
    LoRA             forward + input-grads + tiny adapter    ~= 2x forward

LoRA still needs gradients to flow through every frozen layer to reach the
adapters below, so it saves the *weight*-gradient pass, not the input-gradient
pass. It is 2x a forward, not 1x.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field

import torch


@dataclass(frozen=True)
class ModelProfile:
    """The few numbers the FLOP model needs."""

    n_params: int
    n_layers: int
    hidden_size: int
    n_adapter_params: int = 0

    @classmethod
    def from_model(cls, model, adapter=None) -> "ModelProfile":
        config = getattr(model, "config", None)
        # Embedding and output-head parameters are excluded: they contribute a
        # lookup and one matmul, not `2 * params * tokens` of work per layer.
        n_params = sum(p.numel() for p in model.parameters())
        n_adapter = adapter.n_trainable() if adapter is not None else 0
        return cls(
            n_params=n_params - n_adapter,
            n_layers=getattr(config, "num_hidden_layers", 0) or 0,
            hidden_size=getattr(config, "hidden_size", 0) or 0,
            n_adapter_params=n_adapter,
        )


def attention_flops(profile: ModelProfile, seq_len: int, n_sequences: int = 1) -> float:
    """The quadratic term the `2 * params * tokens` approximation leaves out.

    Two batched matmuls per layer (`Q @ K^T` and `attn @ V`), each
    `seq_len^2 * hidden` multiply-accumulates, so `2 * 2 * L * s^2 * h` FLOPs.
    """
    if not profile.n_layers or not profile.hidden_size:
        return 0.0
    return 4.0 * profile.n_layers * (seq_len**2) * profile.hidden_size * n_sequences


def forward_flops(
    profile: ModelProfile, n_tokens: int, seq_len: int | None = None, n_sequences: int = 1
) -> float:
    dense = 2.0 * profile.n_params * n_tokens
    if seq_len is None:
        return dense
    return dense + attention_flops(profile, seq_len, n_sequences)


def training_flops(
    profile: ModelProfile,
    n_tokens: int,
    scope: str = "lora",
    seq_len: int | None = None,
    n_sequences: int = 1,
) -> float:
    """Forward plus backward for one pass over `n_tokens`, by trainable scope."""
    forward = forward_flops(profile, n_tokens, seq_len, n_sequences)
    if scope == "none":
        return forward
    if scope == "lora":
        # forward + input-gradients, plus the adapter's own (tiny) weight grads
        return 2.0 * forward + 2.0 * profile.n_adapter_params * n_tokens
    # last-k is charged as a full backward; it only needs gradients down to its
    # lowest trainable layer, so this is an upper bound and is labelled as one.
    return 3.0 * forward


@dataclass
class CostRecord:
    """Everything spent on one instance, split by phase."""

    adapt_seconds: float = 0.0
    answer_seconds: float = 0.0
    adapt_flops: float = 0.0
    answer_flops: float = 0.0
    adapt_forward_tokens: int = 0
    adapt_backward_tokens: int = 0
    answer_tokens: int = 0
    peak_memory_bytes: int = 0
    scope: str = "lora"

    @property
    def total_seconds(self) -> float:
        return self.adapt_seconds + self.answer_seconds

    @property
    def total_flops(self) -> float:
        return self.adapt_flops + self.answer_flops

    @property
    def overhead_ratio(self) -> float:
        """Total FLOPs as a multiple of the answer alone — TTT's price tag."""
        return self.total_flops / self.answer_flops if self.answer_flops else float("nan")

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["total_seconds"] = self.total_seconds
        payload["total_flops"] = self.total_flops
        payload["overhead_ratio"] = self.overhead_ratio
        return payload


@dataclass
class Timer:
    """Wall-clock for a phase, with CUDA synchronised so the number is real.

    Without the synchronise, a GPU timing measures how fast work was *queued*.
    """

    device: torch.device | None = None
    elapsed: float = 0.0
    _start: float = field(default=0.0, repr=False)

    def _sync(self) -> None:
        if self.device is not None and self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def __enter__(self) -> "Timer":
        self._sync()
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc) -> bool:
        self._sync()
        self.elapsed = time.perf_counter() - self._start
        return False


@contextmanager
def track_peak_memory(device: torch.device | None = None):
    """Yield a one-element list that receives peak allocated bytes on exit.

    Returns 0 on CPU rather than raising: the whole test suite runs there, and a
    missing memory number should not be able to fail a run.
    """
    holder = [0]
    cuda = device is not None and device.type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    try:
        yield holder
    finally:
        if cuda:
            torch.cuda.synchronize(device)
            holder[0] = int(torch.cuda.max_memory_allocated(device))


def adaptation_cost(
    profile: ModelProfile, result, scope: str, seq_len: int | None = None
) -> float:
    """FLOPs for an `AdaptationResult`'s recorded token counts.

    `backward_tokens` went through forward *and* backward; `forward_tokens` —
    the anchor term's frozen pass and the early-stopping probe — went through a
    forward only. Charging them at the same rate would overstate the cost of the
    stabilisers by roughly half.
    """
    train = training_flops(profile, result.backward_tokens, scope=scope, seq_len=seq_len)
    extra = forward_flops(profile, result.forward_tokens, seq_len)
    return train + extra


def summarise(records: list[CostRecord]) -> dict:
    """Means across a run, plus the totals a job report should quote."""
    if not records:
        return {}
    n = len(records)
    return {
        "n_instances": n,
        "mean_total_seconds": sum(r.total_seconds for r in records) / n,
        "mean_adapt_seconds": sum(r.adapt_seconds for r in records) / n,
        "mean_answer_seconds": sum(r.answer_seconds for r in records) / n,
        "mean_total_tflops": sum(r.total_flops for r in records) / n / 1e12,
        "mean_adapt_tflops": sum(r.adapt_flops for r in records) / n / 1e12,
        "mean_answer_tflops": sum(r.answer_flops for r in records) / n / 1e12,
        "mean_overhead_ratio": sum(r.overhead_ratio for r in records) / n,
        "total_tflops": sum(r.total_flops for r in records) / 1e12,
        "total_seconds": sum(r.total_seconds for r in records),
        "peak_memory_gb": max(r.peak_memory_bytes for r in records) / 1024**3,
    }


__all__ = [
    "ModelProfile",
    "CostRecord",
    "Timer",
    "track_peak_memory",
    "forward_flops",
    "training_flops",
    "attention_flops",
    "adaptation_cost",
    "summarise",
]

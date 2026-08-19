"""The inner loop: a few gradient steps, then hand the model back.

This runs once per test instance and is the only place weights ever move. Its
design is dominated by the fact that it is training on **k examples for a
handful of steps** — a regime where the usual defaults are wrong and the
failure modes are quiet:

*Fresh optimiser, every instance.* Carrying Adam moments across instances makes
instance `i`'s update depend on instances `0..i-1`, so the run's accuracy
becomes a function of evaluation order. That is not a performance bug, it is a
measurement bug, and it is invisible unless you go looking.

*Loss in float32 even when the model is bfloat16.* A cross-entropy reduced in
bf16 over a few hundred positions loses the low bits that a small LoRA gradient
lives in.

*Divergence falls back to frozen, loudly.* If the loss goes non-finite the
adapter is reset to the identity and the instance is answered by the unmodified
model, flagged as `diverged`. Answering from a broken adapter would put noise
into the accuracy column; silently skipping would put a hole in it.

*Per-sequence mean, then a weighted mean across sequences.* Otherwise a `ctx-lm`
sequence of 600 supervised tokens would drown the `loo` sequences it is mixed
with, and the `ctx-lm+loo` weights would not mean what they say.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import torch
import torch.nn.functional as F

from ttt.adapt.encoding import IGNORE_INDEX, collate, encode_all
from ttt.adapt.objectives import build_sequences, probe_sequences, split_demos
from ttt.config import AdaptConfig
from ttt.data.schema import Instance
from ttt.rng import seeded_rng


@dataclass
class StepRecord:
    """One optimiser step, with everything needed to diagnose it afterwards."""

    step: int
    lr: float
    loss: float
    task_loss: float
    anchor_loss: float
    grad_norm: float
    delta_norm: float
    probe_loss: float | None = None


@dataclass
class AdaptationResult:
    steps_taken: int = 0
    best_step: int = 0
    records: list[StepRecord] = field(default_factory=list)
    diverged: bool = False
    reason: str = ""
    n_sequences: int = 0
    n_supervised_tokens: int = 0
    # Cost accounting: tokens that went through a forward pass only, versus
    # tokens that went through forward *and* backward (roughly 3x the FLOPs).
    forward_tokens: int = 0
    backward_tokens: int = 0
    truncated_sequences: int = 0
    final_delta_norm: float = 0.0

    @property
    def final_loss(self) -> float:
        return self.records[-1].loss if self.records else float("nan")

    @property
    def initial_loss(self) -> float:
        return self.records[0].loss if self.records else float("nan")

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["records"] = [asdict(r) for r in self.records]
        payload["initial_loss"] = self.initial_loss
        payload["final_loss"] = self.final_loss
        return payload


# --- adapter state ----------------------------------------------------------


def capture_adapter_state(adapter) -> list[torch.Tensor]:
    return [p.detach().clone() for p in adapter.parameters()]


def restore_adapter_state(adapter, state: list[torch.Tensor]) -> None:
    with torch.no_grad():
        for param, saved in zip(adapter.parameters(), state):
            param.data.copy_(saved)


def zero_adapter(adapter) -> None:
    """Force the adapter back to the identity map (the frozen model)."""
    adapter.reset()
    if hasattr(adapter, "wrappers"):
        with torch.no_grad():
            for wrapper in adapter.wrappers:
                wrapper.lora_B.zero_()


# --- learning rate ----------------------------------------------------------


def lr_at(cfg: AdaptConfig, step: int) -> float:
    """Learning rate for `step`, honouring warmup and the chosen decay."""
    total = max(1, cfg.steps)
    if cfg.warmup_steps > 0 and step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    progress = (step - cfg.warmup_steps) / max(1, total - cfg.warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    if cfg.lr_schedule == "constant":
        return cfg.lr
    if cfg.lr_schedule == "linear":
        return cfg.lr * (1.0 - progress)
    if cfg.lr_schedule == "cosine":
        return cfg.lr * 0.5 * (1.0 + math.cos(math.pi * progress))
    raise ValueError(f"unknown schedule {cfg.lr_schedule!r}")


# --- losses -----------------------------------------------------------------


def sequence_losses(logits: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean cross-entropy per sequence, plus each sequence's supervised count.

    Reduced in float32 regardless of the model's dtype.
    """
    shifted_logits = logits[:, :-1, :].float()
    shifted_labels = labels[:, 1:]
    per_token = F.cross_entropy(
        shifted_logits.reshape(-1, shifted_logits.size(-1)),
        shifted_labels.reshape(-1),
        reduction="none",
        ignore_index=IGNORE_INDEX,
    ).view(shifted_labels.shape)
    mask = (shifted_labels != IGNORE_INDEX).float()
    counts = mask.sum(dim=1)
    totals = (per_token * mask).sum(dim=1)
    return totals / counts.clamp(min=1.0), counts


def weighted_loss(logits: torch.Tensor, labels: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    per_sequence, counts = sequence_losses(logits, labels)
    live = (counts > 0).float() * weights
    if float(live.sum()) == 0:
        raise ValueError("batch has no supervised tokens")
    return (per_sequence * live).sum() / live.sum()


def anchor_kl(
    adapted_logits: torch.Tensor, frozen_logits: torch.Tensor, attention_mask: torch.Tensor
) -> torch.Tensor:
    """`KL(frozen || adapted)`, averaged over real (non-padding) positions.

    Forward KL from the frozen model is mass-covering: it punishes the adapted
    model for withdrawing probability from anything the frozen model was
    confident about, which is the specific damage a few large steps do.
    """
    frozen_logp = F.log_softmax(frozen_logits.float(), dim=-1)
    adapted_logp = F.log_softmax(adapted_logits.float(), dim=-1)
    per_position = (frozen_logp.exp() * (frozen_logp - adapted_logp)).sum(dim=-1)
    mask = attention_mask.float()
    return (per_position * mask).sum() / mask.sum().clamp(min=1.0)


@torch.no_grad()
def evaluate_batches(model, batches: list[dict]) -> float:
    """Mean per-sequence loss over `batches`, with no gradient tracking."""
    totals, counts = 0.0, 0
    for batch in batches:
        out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
        per_sequence, supervised = sequence_losses(out.logits, batch["labels"])
        live = supervised > 0
        totals += float(per_sequence[live].sum())
        counts += int(live.sum())
    return totals / max(1, counts)


# --- the loop ---------------------------------------------------------------


def make_batches(encoded, batch_size: int, pad_token_id: int, device) -> list[dict]:
    return [
        collate(encoded[i : i + batch_size], pad_token_id, device=device)
        for i in range(0, len(encoded), max(1, batch_size))
    ]


def adapt_instance(
    model,
    tok,
    inst: Instance,
    cfg: AdaptConfig,
    adapter,
    device=None,
    max_length: int | None = None,
) -> AdaptationResult:
    """Adapt `model` to `inst` in place, through `adapter`, and report on it.

    The caller owns the adapter's lifetime — this function never removes it,
    because the model still has to *answer* before reverting. Use
    `ttt.adapt.scope.adapted()` so the revert happens even if this raises.
    """
    result = AdaptationResult()
    if cfg.steps == 0 or not adapter.parameters():
        return result

    device = device or next(model.parameters()).device
    adapt_demos, probe_demos = split_demos(inst, cfg.probe_demos)

    sequences = build_sequences(inst, cfg, demos=adapt_demos, seed=cfg.seed)
    encoded = encode_all(tok, sequences, max_length=max_length)
    result.n_sequences = len(encoded)
    result.n_supervised_tokens = sum(e.n_supervised for e in encoded)
    result.truncated_sequences = sum(1 for e in encoded if e.truncated)

    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    batches = make_batches(encoded, cfg.batch_size, pad_id, device)

    probe_batches: list[dict] = []
    if probe_demos:
        probe_encoded = encode_all(tok, probe_sequences(inst, probe_demos), max_length=max_length)
        probe_batches = make_batches(probe_encoded, cfg.batch_size, pad_id, device)

    params = adapter.parameters()
    optimiser = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)

    rng = seeded_rng(cfg.seed, "batches", inst.index)
    order = list(range(len(batches)))
    best_state = capture_adapter_state(adapter)
    best_probe = float("inf")
    result.best_step = 0
    base_norm = adapter.base_norm()

    with torch.enable_grad():
        for step in range(cfg.steps):
            if step % len(batches) == 0 and step > 0:
                rng.shuffle(order)
            batch = batches[order[step % len(batches)]]

            lr = lr_at(cfg, step)
            for group in optimiser.param_groups:
                group["lr"] = lr

            optimiser.zero_grad(set_to_none=True)
            n_tokens = int(batch["attention_mask"].sum())

            # The frozen forward must happen *before* the adapted one. It works
            # by temporarily zeroing the adapter in place, and doing that after
            # the adapted graph exists would mutate a tensor autograd still
            # needs -- torch raises a version-counter error rather than
            # silently computing the wrong gradient.
            frozen_logits = None
            if cfg.anchor_weight > 0:
                frozen_logits = _frozen_logits(model, adapter, batch)
                result.forward_tokens += n_tokens

            out = model(
                input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]
            )
            task_loss = weighted_loss(out.logits, batch["labels"], batch["weights"])
            result.backward_tokens += n_tokens

            anchor_value = 0.0
            loss = task_loss
            if frozen_logits is not None:
                anchor = anchor_kl(out.logits, frozen_logits, batch["attention_mask"])
                anchor_value = float(anchor)
                loss = task_loss + cfg.anchor_weight * anchor

            if not torch.isfinite(loss):
                result.diverged = True
                result.reason = f"non-finite loss at step {step}"
                break

            loss.backward()
            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
                if cfg.grad_clip > 0
                else _grad_norm(params)
            )
            if not math.isfinite(grad_norm):
                result.diverged = True
                result.reason = f"non-finite gradient at step {step}"
                break

            optimiser.step()
            result.steps_taken = step + 1

            delta = adapter.delta_norm()
            if _update_is_runaway(adapter, delta, cfg.max_delta_ratio):
                result.diverged = True
                result.reason = (
                    f"adapter update reached {delta:.3g}, over {cfg.max_delta_ratio:g}x "
                    f"the base weight norm ({base_norm:.3g}) at step {step}"
                )
                break

            probe_loss = None
            if probe_batches:
                probe_loss = evaluate_batches(model, probe_batches)
                result.forward_tokens += sum(int(b["attention_mask"].sum()) for b in probe_batches)
                if probe_loss < best_probe:
                    best_probe = probe_loss
                    best_state = capture_adapter_state(adapter)
                    result.best_step = step + 1

            result.records.append(
                StepRecord(
                    step=step,
                    lr=lr,
                    loss=float(loss),
                    task_loss=float(task_loss),
                    anchor_loss=anchor_value,
                    grad_norm=grad_norm,
                    delta_norm=delta,
                    probe_loss=probe_loss,
                )
            )

    if result.diverged:
        # Fall back to the frozen model rather than answering from a model the
        # inner loop has just destroyed.
        zero_adapter(adapter)
        result.best_step = 0
    elif probe_batches:
        restore_adapter_state(adapter, best_state)

    result.final_delta_norm = adapter.delta_norm()
    return result


def _update_is_runaway(adapter, delta: float, max_ratio: float) -> bool:
    """Has the effective weight update outgrown the weights it is added to?

    The guard exists because a non-finite loss is *not* a reliable signal of
    collapse. Cross-entropy saturates: once the logits are large the loss simply
    plateaus, so an adapter can grow to 1e11 -- utterly destroying the model --
    while every number the loop prints stays finite. Measuring the update
    against the base weight norm makes the check scale-free, so one threshold
    works across model sizes and LoRA ranks.
    """
    if max_ratio <= 0 or not math.isfinite(delta):
        return not math.isfinite(delta)
    base = adapter.base_norm()
    if base <= 0:
        return False
    return delta > max_ratio * base


def _grad_norm(params) -> float:
    total = 0.0
    for p in params:
        if p.grad is not None:
            total += float(p.grad.detach().float().norm() ** 2)
    return total**0.5


@torch.no_grad()
def _frozen_logits(model, adapter, batch) -> torch.Tensor:
    """Logits from the *unadapted* model, for the anchor term.

    Recomputed every step rather than cached: the cache would be a
    `batch x tokens x vocab` tensor, which for a 151k-token vocabulary is
    gigabytes. One extra forward pass per step is the cheaper half of that
    trade, and it is counted in `forward_tokens`.
    """
    with disabled_adapter(adapter):
        return model(
            input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]
        ).logits


class disabled_adapter:
    """Temporarily make the adapter a no-op, whatever kind of adapter it is."""

    def __init__(self, adapter):
        self.adapter = adapter
        self.saved: list[torch.Tensor] | None = None

    def __enter__(self):
        self.saved = capture_adapter_state(self.adapter)
        if hasattr(self.adapter, "wrappers"):
            with torch.no_grad():
                for wrapper in self.adapter.wrappers:
                    wrapper.lora_B.zero_()
        elif hasattr(self.adapter, "snapshot"):
            self.adapter.snapshot.restore(self.adapter.model)
        return self.adapter

    def __exit__(self, *exc):
        if self.saved is not None:
            restore_adapter_state(self.adapter, self.saved)
        return False


__all__ = [
    "adapt_instance",
    "AdaptationResult",
    "StepRecord",
    "lr_at",
    "sequence_losses",
    "weighted_loss",
    "anchor_kl",
    "evaluate_batches",
    "capture_adapter_state",
    "restore_adapter_state",
    "disabled_adapter",
]

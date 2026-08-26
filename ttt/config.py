"""Configuration for a test-time-training run.

One frozen `Config` object is threaded through the whole pipeline, serialised
into every results directory, and echoed into each per-instance record. The
sections mirror the four things a run has to pin down: which instances it sees
(`DataConfig`), which network answers them (`ModelConfig`), what the inner loop
does between the prompt and the answer (`AdaptConfig`), and how the answer is
turned into a score (`EvalConfig`).

Nothing here imports torch, so the config layer stays importable on any
machine and the CLI can be exercised without a GPU.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

# --- vocabularies -----------------------------------------------------------
#
# Kept as module constants so the CLI, the tests, and the report code all agree
# on the legal values instead of each hard-coding its own list.

SHIFTS = ("none", "symbol", "permute", "format")
OBJECTIVES = ("ctx-lm", "loo", "loo-aug", "input-lm", "ctx-lm+loo")
SCOPES = ("lora", "last-k", "full", "none")
ARMS = ("frozen", "ttt", "frozen-more-demos", "frozen-sc")
SCORING = ("mean", "sum")
SCHEDULES = ("constant", "linear", "cosine")


@dataclass(frozen=True)
class DataConfig:
    """Which instances the run is evaluated on.

    An *instance* is `n_demos` demonstrations plus one query, all drawn from the
    same shifted distribution. `seed` fixes both the query selection and the
    per-instance demo draw, so two arms compared against each other see exactly
    the same prompts — the comparison is paired, not merely same-sized.
    """

    task: str = "sst2"
    shift: str = "symbol"
    n_demos: int = 16
    n_instances: int = 200
    seed: int = 0
    # Queries are sampled from the task's eval split; demos come from a
    # disjoint pool of this size so a demo is never also a query.
    demo_pool: int = 512
    split: str = "validation"
    # Draw demos round-robin over the label set. Label balance is one of the
    # largest sources of ICL variance, and an unbalanced draw would show up as
    # adaptation noise rather than as what it is.
    balanced_demos: bool = True


@dataclass(frozen=True)
class ModelConfig:
    base_model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    # "auto" -> bfloat16 on an Ampere-or-newer GPU, float32 otherwise. Only the
    # A40 node has real bf16, so this is not a formality on this cluster.
    dtype: str = "auto"
    device: str = "auto"
    attn_implementation: str = "eager"
    # Left-truncate adaptation sequences to this many tokens (0 = no limit).
    # A 32-demo AG News prompt runs past 1900 tokens, and every one of them goes
    # through a backward pass on every step.
    max_length: int = 0


@dataclass(frozen=True)
class AdaptConfig:
    """The inner loop: what happens between reading the prompt and answering.

    Defaults are the conservative corner of the stability grid (few steps, small
    LR, LoRA only, fp32 adapter parameters). Phase 8 sweeps outward from here to
    find where adaptation stops helping and starts destroying the model.
    """

    objective: str = "loo"
    steps: int = 8
    lr: float = 1e-4
    scope: str = "lora"

    lora_rank: int = 8
    lora_alpha: int = 16
    lora_targets: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")
    # 0 adapts every layer; a positive value confines LoRA to the top of the
    # stack, which is a cheaper adapter and a separate ablation axis from the
    # `last-k` full-finetune scope below.
    lora_last_k: int = 0
    last_k_layers: int = 2

    batch_size: int = 4
    grad_clip: float = 1.0
    # Divergence guard. A blown-up adapter does *not* reliably produce a NaN:
    # cross-entropy saturates, so the loss can stay finite while the effective
    # weight update grows without bound. Adaptation is abandoned once the update
    # exceeds this multiple of the norm of the weights it is added to.
    max_delta_ratio: float = 1.0
    weight_decay: float = 0.0
    lr_schedule: str = "constant"
    warmup_steps: int = 0

    # Regularisation toward the frozen model. `anchor_weight > 0` adds a KL term
    # against the frozen next-token distribution on the context, which costs one
    # extra forward pass per step -- it is a stability/compute trade, and both
    # halves are measured.
    anchor_weight: float = 0.0

    # Hold this many demos out of adaptation and use them to pick the best step
    # (0 disables). The most reliable stabiliser we have, and the most expensive.
    probe_demos: int = 0

    # Adapter parameters stay fp32 even when the base model is bf16.
    param_dtype: str = "float32"

    # `ctx-lm+loo` mixes the two losses with these weights.
    ctx_lm_weight: float = 1.0
    loo_weight: float = 1.0
    # `loo-aug`: how many demo orderings each LOO sequence is rendered under.
    aug_orders: int = 4
    seed: int = 0


@dataclass(frozen=True)
class EvalConfig:
    """Turning a model into a prediction.

    Classification tasks are scored by ranking the label words under the model
    (`scoring` picks sum vs length-normalised log-prob -- which matters whenever
    the shifted label words tokenize to different lengths). Generative tasks
    decode and string-match.
    """

    scoring: str = "mean"
    max_new_tokens: int = 16
    # `frozen-sc` majority-votes over this many sampled generations.
    sc_samples: int = 1
    temperature: float = 0.7
    # `frozen-more-demos` gets this many demos instead of `DataConfig.n_demos`.
    more_demos: int = 32


@dataclass(frozen=True)
class Config:
    arm: str = "ttt"
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    adapt: AdaptConfig = field(default_factory=AdaptConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    out_dir: str = "results"
    tag: str = ""

    def __post_init__(self) -> None:
        _check("arm", self.arm, ARMS)
        _check("shift", self.data.shift, SHIFTS)
        _check("objective", self.adapt.objective, OBJECTIVES)
        _check("scope", self.adapt.scope, SCOPES)
        _check("scoring", self.eval.scoring, SCORING)
        _check("lr_schedule", self.adapt.lr_schedule, SCHEDULES)
        if self.data.n_demos < 1:
            raise ValueError("n_demos must be >= 1")
        if self.adapt.probe_demos >= self.data.n_demos:
            raise ValueError(
                f"probe_demos={self.adapt.probe_demos} leaves no demos to adapt on "
                f"(n_demos={self.data.n_demos})"
            )
        if self.adapt.steps < 0:
            raise ValueError("steps must be >= 0")

    # -- serialisation -------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Config":
        sections = {
            "data": DataConfig,
            "model": ModelConfig,
            "adapt": AdaptConfig,
            "eval": EvalConfig,
        }
        kwargs: dict[str, Any] = {
            k: v for k, v in raw.items() if k not in sections and k in _FIELDS[cls]
        }
        for name, klass in sections.items():
            if name in raw:
                payload = dict(raw[name])
                # tuple fields survive a JSON round trip as lists
                for f in dataclasses.fields(klass):
                    if f.name in payload and isinstance(payload[f.name], list):
                        payload[f.name] = tuple(payload[f.name])
                payload = {k: v for k, v in payload.items() if k in _FIELDS[klass]}
                kwargs[name] = klass(**payload)
        return cls(**kwargs)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True, default=list)

    @property
    def run_id(self) -> str:
        """Stable, readable, collision-resistant directory name for this run.

        The hash covers *every* field, so two runs that differ only in, say,
        `lora_rank` cannot silently write into the same directory -- a mistake
        that would otherwise only show up as inexplicable results.
        """
        digest = hashlib.sha1(
            json.dumps(self.to_dict(), sort_keys=True, default=list).encode()
        ).hexdigest()[:8]
        parts = [self.data.task, self.data.shift, self.arm]
        if self.arm == "ttt":
            parts.append(f"{self.adapt.objective}-s{self.adapt.steps}")
        if self.tag:
            parts.append(self.tag)
        parts.append(digest)
        return "_".join(parts)


_FIELDS = {
    klass: {f.name for f in dataclasses.fields(klass)}
    for klass in (Config, DataConfig, ModelConfig, AdaptConfig, EvalConfig)
}


def _check(name: str, value: str, allowed: tuple[str, ...]) -> None:
    if value not in allowed:
        raise ValueError(f"{name}={value!r} not in {allowed}")


# --- CLI --------------------------------------------------------------------
#
# Flags are flat (`--lora-rank`, not `--adapt.lora-rank`) because they are typed
# by hand into sbatch lines; the nesting is reassembled in `config_from_args`.


def build_parser(parser: argparse.ArgumentParser | None = None) -> argparse.ArgumentParser:
    p = parser or argparse.ArgumentParser(description="Test-time training benchmark")

    g = p.add_argument_group("data")
    g.add_argument("--task", default=DataConfig.task)
    g.add_argument("--shift", default=DataConfig.shift, choices=SHIFTS)
    g.add_argument("--n-demos", type=int, default=DataConfig.n_demos)
    g.add_argument("--n-instances", type=int, default=DataConfig.n_instances)
    g.add_argument("--seed", type=int, default=DataConfig.seed)
    g.add_argument("--demo-pool", type=int, default=DataConfig.demo_pool)
    g.add_argument("--split", default=DataConfig.split)
    g.add_argument(
        "--unbalanced-demos",
        dest="balanced_demos",
        action="store_false",
        default=DataConfig.balanced_demos,
        help="sample demos i.i.d. instead of round-robin over the label set",
    )

    g = p.add_argument_group("model")
    g.add_argument("--base-model", default=ModelConfig.base_model)
    g.add_argument("--dtype", default=ModelConfig.dtype)
    g.add_argument("--device", default=ModelConfig.device)
    g.add_argument("--attn-implementation", default=ModelConfig.attn_implementation)
    g.add_argument("--max-length", type=int, default=ModelConfig.max_length)

    g = p.add_argument_group("adapt")
    g.add_argument("--objective", default=AdaptConfig.objective, choices=OBJECTIVES)
    g.add_argument("--steps", type=int, default=AdaptConfig.steps)
    g.add_argument("--lr", type=float, default=AdaptConfig.lr)
    g.add_argument("--scope", default=AdaptConfig.scope, choices=SCOPES)
    g.add_argument("--lora-rank", type=int, default=AdaptConfig.lora_rank)
    g.add_argument("--lora-alpha", type=int, default=AdaptConfig.lora_alpha)
    g.add_argument("--lora-targets", nargs="+", default=list(AdaptConfig.lora_targets))
    g.add_argument("--lora-last-k", type=int, default=AdaptConfig.lora_last_k)
    g.add_argument("--last-k-layers", type=int, default=AdaptConfig.last_k_layers)
    g.add_argument("--batch-size", type=int, default=AdaptConfig.batch_size)
    g.add_argument("--grad-clip", type=float, default=AdaptConfig.grad_clip)
    g.add_argument("--max-delta-ratio", type=float, default=AdaptConfig.max_delta_ratio)
    g.add_argument("--weight-decay", type=float, default=AdaptConfig.weight_decay)
    g.add_argument("--lr-schedule", default=AdaptConfig.lr_schedule, choices=SCHEDULES)
    g.add_argument("--warmup-steps", type=int, default=AdaptConfig.warmup_steps)
    g.add_argument("--anchor-weight", type=float, default=AdaptConfig.anchor_weight)
    g.add_argument("--probe-demos", type=int, default=AdaptConfig.probe_demos)
    g.add_argument("--param-dtype", default=AdaptConfig.param_dtype)
    g.add_argument("--ctx-lm-weight", type=float, default=AdaptConfig.ctx_lm_weight)
    g.add_argument("--loo-weight", type=float, default=AdaptConfig.loo_weight)
    g.add_argument("--aug-orders", type=int, default=AdaptConfig.aug_orders)
    g.add_argument("--adapt-seed", type=int, default=AdaptConfig.seed)

    g = p.add_argument_group("eval")
    g.add_argument("--scoring", default=EvalConfig.scoring, choices=SCORING)
    g.add_argument("--max-new-tokens", type=int, default=EvalConfig.max_new_tokens)
    g.add_argument("--sc-samples", type=int, default=EvalConfig.sc_samples)
    g.add_argument("--temperature", type=float, default=EvalConfig.temperature)
    g.add_argument("--more-demos", type=int, default=EvalConfig.more_demos)

    g = p.add_argument_group("run")
    g.add_argument("--arm", default=Config.arm, choices=ARMS)
    g.add_argument("--out-dir", default=Config.out_dir)
    g.add_argument("--tag", default=Config.tag)
    return p


def config_from_args(args: argparse.Namespace) -> Config:
    return Config(
        arm=args.arm,
        out_dir=args.out_dir,
        tag=args.tag,
        data=DataConfig(
            task=args.task,
            shift=args.shift,
            n_demos=args.n_demos,
            n_instances=args.n_instances,
            seed=args.seed,
            demo_pool=args.demo_pool,
            split=args.split,
            balanced_demos=args.balanced_demos,
        ),
        model=ModelConfig(
            base_model=args.base_model,
            dtype=args.dtype,
            device=args.device,
            attn_implementation=args.attn_implementation,
            max_length=args.max_length,
        ),
        adapt=AdaptConfig(
            objective=args.objective,
            steps=args.steps,
            lr=args.lr,
            scope=args.scope,
            lora_rank=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_targets=tuple(args.lora_targets),
            lora_last_k=args.lora_last_k,
            last_k_layers=args.last_k_layers,
            batch_size=args.batch_size,
            grad_clip=args.grad_clip,
            max_delta_ratio=args.max_delta_ratio,
            weight_decay=args.weight_decay,
            lr_schedule=args.lr_schedule,
            warmup_steps=args.warmup_steps,
            anchor_weight=args.anchor_weight,
            probe_demos=args.probe_demos,
            param_dtype=args.param_dtype,
            ctx_lm_weight=args.ctx_lm_weight,
            loo_weight=args.loo_weight,
            aug_orders=args.aug_orders,
            seed=args.adapt_seed,
        ),
        eval=EvalConfig(
            scoring=args.scoring,
            max_new_tokens=args.max_new_tokens,
            sc_samples=args.sc_samples,
            temperature=args.temperature,
            more_demos=args.more_demos,
        ),
    )


def parse_args(argv: list[str] | None = None) -> Config:
    return config_from_args(build_parser().parse_args(argv))

"""The four arms, behind one call.

Every arm answers the same instance and is charged for what it spent, so the
comparison is paired on the data and honest on the cost:

    frozen              one scored forward pass. The reference point.
    ttt                 adapt on the context, answer, revert.
    frozen-more-demos   spend the extra budget on a longer prompt instead.
    frozen-sc           spend it on sampled generations and a majority vote.

The last two exist because "TTT improved accuracy" is not by itself
interesting. Any extra compute might have. The question the report has to answer
is whether *this* way of spending it beats the obvious alternatives at equal
FLOPs, and the only way to answer that is to run them.

`frozen-more-demos` reads `demos + extra_demos`, which is a strict superset of
what `frozen` read — sampled at instance-construction time precisely so this
arm is a longer prompt rather than a different one.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from ttt.adapt.scope import adapted
from ttt.adapt.trainer import AdaptationResult, adapt_instance
from ttt.config import Config
from ttt.cost import CostRecord, ModelProfile, Timer, adaptation_cost, forward_flops
from ttt.data.render import instance_prompt
from ttt.data.schema import Instance
from ttt.evaluate import Prediction, predict_by_ranking, predict_by_vote


@dataclass
class InstanceResult:
    prediction: Prediction
    cost: CostRecord
    adaptation: AdaptationResult | None = None
    arm: str = "frozen"
    instance_index: int = 0
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        payload = {
            "arm": self.arm,
            "instance_index": self.instance_index,
            "prediction": self.prediction.to_dict(),
            "cost": self.cost.to_dict(),
            "meta": dict(self.meta),
        }
        if self.adaptation is not None:
            payload["adaptation"] = self.adaptation.to_dict()
        return payload


def _prompt_length(tok, prompt: str) -> int:
    return len(tok.encode(prompt, add_special_tokens=False))


def run_instance(
    model,
    tok,
    inst: Instance,
    cfg: Config,
    profile: ModelProfile | None = None,
    device=None,
    max_length: int | None = None,
) -> InstanceResult:
    """Answer one instance under `cfg.arm`, and account for it.

    For the `ttt` arm the adapter's whole lifetime is inside `adapted()`, so the
    frozen weights are restored whether the instance succeeds, diverges, or
    raises.
    """
    device = device or next(model.parameters()).device
    profile = profile or ModelProfile.from_model(model)
    cost = CostRecord(scope=cfg.adapt.scope if cfg.arm == "ttt" else "none")

    if cfg.arm == "frozen":
        return _frozen(model, tok, inst, cfg, profile, cost, device)
    if cfg.arm == "frozen-more-demos":
        return _more_demos(model, tok, inst, cfg, profile, cost, device)
    if cfg.arm == "frozen-sc":
        return _self_consistency(model, tok, inst, cfg, profile, cost, device)
    if cfg.arm == "ttt":
        return _ttt(model, tok, inst, cfg, profile, cost, device, max_length)
    raise ValueError(f"unknown arm {cfg.arm!r}")


def _score(model, tok, inst, cfg, profile, cost, device, prompt):
    with Timer(device) as timer:
        prediction = predict_by_ranking(model, tok, inst, cfg.eval, prompt=prompt, device=device)
    cost.answer_seconds = timer.elapsed
    cost.answer_tokens = prediction.forward_tokens
    cost.answer_flops = forward_flops(
        profile, prediction.forward_tokens, seq_len=_prompt_length(tok, prompt)
    )
    return prediction


def _frozen(model, tok, inst, cfg, profile, cost, device) -> InstanceResult:
    prompt = instance_prompt(inst)
    prediction = _score(model, tok, inst, cfg, profile, cost, device, prompt)
    return InstanceResult(
        prediction=prediction, cost=cost, arm="frozen", instance_index=inst.index
    )


def _more_demos(model, tok, inst, cfg, profile, cost, device) -> InstanceResult:
    available = len(inst.demos) + len(inst.extra_demos)
    n = min(cfg.eval.more_demos, available)
    prompt = instance_prompt(inst, n_demos=n)
    prediction = _score(model, tok, inst, cfg, profile, cost, device, prompt)
    return InstanceResult(
        prediction=prediction,
        cost=cost,
        arm="frozen-more-demos",
        instance_index=inst.index,
        meta={"n_demos": n, "requested_demos": cfg.eval.more_demos},
    )


def _self_consistency(model, tok, inst, cfg, profile, cost, device) -> InstanceResult:
    prompt = instance_prompt(inst)
    with Timer(device) as timer:
        prediction = predict_by_vote(model, tok, inst, cfg.eval, prompt=prompt, device=device)
    cost.answer_seconds = timer.elapsed
    cost.answer_tokens = prediction.forward_tokens
    cost.answer_flops = forward_flops(
        profile, prediction.forward_tokens, seq_len=_prompt_length(tok, prompt)
    )
    return InstanceResult(
        prediction=prediction,
        cost=cost,
        arm="frozen-sc",
        instance_index=inst.index,
        meta={"sc_samples": cfg.eval.sc_samples},
    )


def _ttt(model, tok, inst, cfg, profile, cost, device, max_length) -> InstanceResult:
    prompt = instance_prompt(inst)
    with adapted(model, cfg.adapt, seed=(cfg.adapt.seed, inst.index)) as adapter:
        # The profile is rebuilt with the adapter attached so its parameters are
        # counted as adapter rather than base -- they are charged at a different
        # rate in the backward pass.
        adapted_profile = ModelProfile.from_model(model, adapter)
        with Timer(device) as timer:
            adaptation = adapt_instance(
                model, tok, inst, cfg.adapt, adapter, device=device, max_length=max_length
            )
        cost.adapt_seconds = timer.elapsed
        cost.adapt_flops = adaptation_cost(
            adapted_profile, adaptation, scope=cfg.adapt.scope, seq_len=None
        )
        cost.adapt_forward_tokens = adaptation.forward_tokens
        cost.adapt_backward_tokens = adaptation.backward_tokens
        prediction = _score(model, tok, inst, cfg, adapted_profile, cost, device, prompt)

    return InstanceResult(
        prediction=prediction,
        cost=cost,
        adaptation=adaptation,
        arm="ttt",
        instance_index=inst.index,
        meta={
            "diverged": adaptation.diverged,
            "steps_taken": adaptation.steps_taken,
            "best_step": adaptation.best_step,
            "delta_norm": adaptation.final_delta_norm,
        },
    )


__all__ = ["InstanceResult", "run_instance"]

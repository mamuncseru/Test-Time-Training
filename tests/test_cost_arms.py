"""Compute accounting and the four arms."""

from __future__ import annotations

import math

import pytest
import torch

from ttt.adapt.snapshot import fingerprint
from ttt.adapt.trainer import AdaptationResult
from ttt.arms import run_instance
from ttt.config import AdaptConfig, Config, DataConfig, EvalConfig
from ttt.cost import (
    CostRecord,
    ModelProfile,
    Timer,
    adaptation_cost,
    attention_flops,
    forward_flops,
    summarise,
    track_peak_memory,
    training_flops,
)
from ttt.data import build_synthetic_instances
from ttt.models import tiny_setup


@pytest.fixture
def setup():
    model, tok = tiny_setup(seed=0)
    for p in model.parameters():
        p.requires_grad_(False)
    inst = build_synthetic_instances(n_instances=1, n_demos=6, n_labels=3, shift="symbol")[0]
    return model, tok, inst


@pytest.fixture
def profile():
    return ModelProfile(n_params=1_000_000, n_layers=4, hidden_size=64, n_adapter_params=10_000)


def _cfg(arm="frozen", **adapt):
    base = dict(objective="loo", steps=4, lr=5e-3, lora_rank=4, max_delta_ratio=1e3)
    base.update(adapt)
    return Config(
        arm=arm,
        data=DataConfig(task="synth3", n_demos=6, n_instances=1),
        adapt=AdaptConfig(**base),
        eval=EvalConfig(more_demos=6),
    )


# --- the FLOP model ---------------------------------------------------------


def test_forward_flops_is_two_times_params_times_tokens(profile):
    assert forward_flops(profile, 100) == pytest.approx(2 * 1_000_000 * 100)


def test_attention_term_is_quadratic_in_sequence_length(profile):
    short = attention_flops(profile, 100)
    long = attention_flops(profile, 200)
    assert long == pytest.approx(4 * short)


def test_attention_term_is_included_only_when_length_is_known(profile):
    assert forward_flops(profile, 100, seq_len=100) > forward_flops(profile, 100)


def test_lora_backward_is_cheaper_than_a_full_one(profile):
    # LoRA saves the weight-gradient pass but still needs input gradients
    # through every frozen layer: 2x a forward, not 1x, and not 3x.
    fwd = forward_flops(profile, 100)
    lora = training_flops(profile, 100, scope="lora")
    full = training_flops(profile, 100, scope="full")
    assert lora == pytest.approx(2 * fwd + 2 * 10_000 * 100)
    assert full == pytest.approx(3 * fwd)
    assert fwd < lora < full


def test_frozen_scope_costs_a_forward_only(profile):
    assert training_flops(profile, 50, scope="none") == forward_flops(profile, 50)


def test_probe_and_anchor_forwards_are_charged_at_the_forward_rate(profile):
    # Charging a forward-only pass as if it were forward+backward would
    # overstate the price of the stabilisers by about half.
    result = AdaptationResult(backward_tokens=1000, forward_tokens=1000)
    total = adaptation_cost(profile, result, scope="lora")
    expected = training_flops(profile, 1000, scope="lora") + forward_flops(profile, 1000)
    assert total == pytest.approx(expected)
    assert total < training_flops(profile, 2000, scope="lora")


def test_model_profile_separates_adapter_parameters(setup):
    from ttt.adapt import inject_lora

    model, _, _ = setup
    bare = ModelProfile.from_model(model)
    handle = inject_lora(model, rank=4)
    withlora = ModelProfile.from_model(model, handle)
    assert withlora.n_adapter_params == handle.n_trainable()
    assert withlora.n_params == pytest.approx(bare.n_params, rel=1e-9)
    handle.remove()


# --- records ----------------------------------------------------------------


def test_cost_record_totals_and_overhead():
    record = CostRecord(adapt_seconds=1.0, answer_seconds=0.5, adapt_flops=90.0, answer_flops=10.0)
    assert record.total_seconds == pytest.approx(1.5)
    assert record.total_flops == pytest.approx(100.0)
    assert record.overhead_ratio == pytest.approx(10.0)


def test_overhead_ratio_is_one_when_nothing_was_adapted():
    assert CostRecord(answer_flops=10.0).overhead_ratio == pytest.approx(1.0)


def test_cost_record_serialises():
    import json

    payload = json.loads(json.dumps(CostRecord(adapt_flops=1.0, answer_flops=2.0).to_dict()))
    assert payload["total_flops"] == pytest.approx(3.0)


def test_timer_measures_elapsed_time():
    with Timer() as timer:
        sum(range(200_000))
    assert timer.elapsed > 0


def test_peak_memory_is_zero_on_cpu_rather_than_raising():
    with track_peak_memory(torch.device("cpu")) as holder:
        torch.randn(256, 256)
    assert holder[0] == 0


def test_summarise_reports_means_and_totals():
    records = [
        CostRecord(adapt_flops=10.0, answer_flops=10.0, adapt_seconds=1.0, answer_seconds=1.0),
        CostRecord(adapt_flops=30.0, answer_flops=10.0, adapt_seconds=3.0, answer_seconds=1.0),
    ]
    stats = summarise(records)
    assert stats["n_instances"] == 2
    assert stats["mean_total_seconds"] == pytest.approx(3.0)
    assert stats["total_tflops"] == pytest.approx(60.0 / 1e12)
    assert summarise([]) == {}


# --- arms -------------------------------------------------------------------


def test_frozen_arm_pays_for_one_answer_only(setup):
    model, tok, inst = setup
    result = run_instance(model, tok, inst, _cfg("frozen"))
    assert result.arm == "frozen"
    assert result.adaptation is None
    assert result.cost.adapt_flops == 0.0
    assert result.cost.answer_flops > 0
    assert result.cost.overhead_ratio == pytest.approx(1.0)


def test_ttt_arm_costs_strictly_more_than_frozen(setup):
    model, tok, inst = setup
    frozen = run_instance(model, tok, inst, _cfg("frozen"))
    ttt = run_instance(model, tok, inst, _cfg("ttt"))
    assert ttt.cost.total_flops > frozen.cost.total_flops
    assert ttt.cost.overhead_ratio > 1.0
    assert ttt.adaptation is not None and ttt.adaptation.steps_taken == 4


def test_ttt_arm_reverts_the_model(setup):
    model, tok, inst = setup
    baseline = fingerprint(model)
    run_instance(model, tok, inst, _cfg("ttt"))
    assert fingerprint(model) == baseline


def test_more_demos_arm_reads_a_longer_prompt(setup):
    model, tok, inst = setup
    cfg = _cfg("frozen-more-demos")
    cfg = Config(
        arm="frozen-more-demos", data=cfg.data, adapt=cfg.adapt, eval=EvalConfig(more_demos=6)
    )
    frozen = run_instance(model, tok, inst, _cfg("frozen"))
    longer = run_instance(model, tok, inst, cfg)
    assert longer.cost.answer_tokens >= frozen.cost.answer_tokens
    assert longer.meta["n_demos"] == 6


def test_more_demos_arm_is_capped_by_what_the_instance_holds(setup):
    model, tok, inst = setup
    cfg = _cfg("frozen-more-demos")
    cfg = Config(
        arm="frozen-more-demos", data=cfg.data, adapt=cfg.adapt, eval=EvalConfig(more_demos=999)
    )
    result = run_instance(model, tok, inst, cfg)
    assert result.meta["n_demos"] == len(inst.demos) + len(inst.extra_demos)


def test_self_consistency_arm_votes_and_is_charged_for_it(setup):
    model, tok, inst = setup
    cfg = _cfg("frozen-sc")
    cfg = Config(
        arm="frozen-sc",
        data=cfg.data,
        adapt=cfg.adapt,
        eval=EvalConfig(sc_samples=3, max_new_tokens=3),
    )
    frozen = run_instance(model, tok, inst, _cfg("frozen"))
    voted = run_instance(model, tok, inst, cfg)
    assert voted.prediction.method == "vote"
    assert voted.cost.answer_flops > frozen.cost.answer_flops
    assert voted.meta["sc_samples"] == 3


@pytest.mark.parametrize("arm", ["frozen", "ttt", "frozen-more-demos", "frozen-sc"])
def test_every_arm_produces_a_serialisable_result(setup, arm):
    import json

    model, tok, inst = setup
    cfg = _cfg(arm)
    if arm == "frozen-sc":
        cfg = Config(
            arm=arm, data=cfg.data, adapt=cfg.adapt, eval=EvalConfig(sc_samples=2, max_new_tokens=3)
        )
    payload = json.loads(json.dumps(run_instance(model, tok, inst, cfg).to_dict()))
    assert payload["arm"] == arm
    assert payload["prediction"]["predicted_label"] in inst.labels
    assert math.isfinite(payload["cost"]["total_flops"])


@pytest.mark.parametrize("arm", ["frozen", "frozen-more-demos", "frozen-sc"])
def test_frozen_arms_never_touch_the_weights(setup, arm):
    model, tok, inst = setup
    baseline = fingerprint(model)
    cfg = _cfg(arm)
    if arm == "frozen-sc":
        cfg = Config(
            arm=arm, data=cfg.data, adapt=cfg.adapt, eval=EvalConfig(sc_samples=2, max_new_tokens=3)
        )
    run_instance(model, tok, inst, cfg)
    assert fingerprint(model) == baseline


def test_all_arms_answer_the_same_instance(setup):
    # Pairing again, one level up: whatever the arms disagree about, it must not
    # be which question they were asked.
    model, tok, inst = setup
    golds = {
        run_instance(model, tok, inst, _cfg(arm)).prediction.gold_label
        for arm in ("frozen", "ttt", "frozen-more-demos")
    }
    assert len(golds) == 1


def test_unknown_arm_raises(setup):
    model, tok, inst = setup
    cfg = _cfg("frozen")
    object.__setattr__(cfg, "arm", "telepathy")
    with pytest.raises(ValueError, match="telepathy"):
        run_instance(model, tok, inst, cfg)


def test_diverged_instance_is_flagged_in_the_result(setup):
    model, tok, inst = setup
    cfg = _cfg("ttt", lr=1e9, grad_clip=0.0, max_delta_ratio=1.0)
    result = run_instance(model, tok, inst, cfg)
    assert result.meta["diverged"] is True
    assert result.prediction.predicted_label in inst.labels

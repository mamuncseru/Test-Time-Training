"""The inner loop: does it learn, does it stop, and does it always hand the model back."""

from __future__ import annotations

import math

import pytest
import torch

from ttt.adapt.encoding import Segment, TrainingSequence, collate, encode_all
from ttt.adapt.scope import adapted, build_adapter
from ttt.adapt.snapshot import fingerprint
from ttt.adapt.trainer import (
    adapt_instance,
    anchor_kl,
    capture_adapter_state,
    disabled_adapter,
    evaluate_batches,
    lr_at,
    restore_adapter_state,
    sequence_losses,
    weighted_loss,
)
from ttt.config import AdaptConfig
from ttt.data import build_synthetic_instances
from ttt.models import tiny_setup


@pytest.fixture
def setup():
    model, tok = tiny_setup(seed=0)
    for p in model.parameters():
        p.requires_grad_(False)
    inst = build_synthetic_instances(n_instances=1, n_demos=6, n_labels=3, shift="symbol")[0]
    return model, tok, inst


def _cfg(**kw):
    # `max_delta_ratio` is relaxed for the toy model. The production default of
    # 1.0 is calibrated against a real network, whose adapted projections have a
    # combined Frobenius norm in the hundreds; this 2-layer, hidden-32 model has
    # a base norm of ~1.6, so a perfectly healthy adaptation clears the
    # production threshold. The guard itself is tested directly below.
    base = dict(
        objective="loo", steps=6, lr=5e-3, scope="lora", lora_rank=4,
        batch_size=3, max_delta_ratio=1e3,
    )
    base.update(kw)
    return AdaptConfig(**base)


# --- learning-rate schedule -------------------------------------------------


def test_constant_schedule_is_constant():
    cfg = _cfg(steps=5, lr_schedule="constant", lr=1e-3)
    assert [lr_at(cfg, s) for s in range(5)] == [1e-3] * 5


def test_linear_schedule_decays_to_zero():
    cfg = _cfg(steps=5, lr_schedule="linear", lr=1.0)
    values = [lr_at(cfg, s) for s in range(6)]
    assert values[0] == 1.0
    assert values == sorted(values, reverse=True)
    assert values[-1] == pytest.approx(0.0)


def test_cosine_schedule_is_monotone_and_bounded():
    cfg = _cfg(steps=8, lr_schedule="cosine", lr=1.0)
    values = [lr_at(cfg, s) for s in range(9)]
    assert values == sorted(values, reverse=True)
    assert values[-1] == pytest.approx(0.0, abs=1e-9)


def test_warmup_ramps_before_decaying():
    cfg = _cfg(steps=10, warmup_steps=3, lr=1.0, lr_schedule="constant")
    assert lr_at(cfg, 0) == pytest.approx(1 / 3)
    assert lr_at(cfg, 2) == pytest.approx(1.0)
    assert lr_at(cfg, 5) == pytest.approx(1.0)


def test_unknown_schedule_raises():
    cfg = AdaptConfig.__new__(AdaptConfig)
    object.__setattr__(cfg, "lr_schedule", "spiral")
    object.__setattr__(cfg, "steps", 4)
    object.__setattr__(cfg, "warmup_steps", 0)
    object.__setattr__(cfg, "lr", 1.0)
    with pytest.raises(ValueError):
        lr_at(cfg, 0)


# --- loss mechanics ---------------------------------------------------------


def test_sequence_loss_ignores_masked_positions():
    torch.manual_seed(0)
    logits = torch.randn(2, 5, 7)
    labels = torch.full((2, 5), -100)
    labels[0, 3] = 2
    labels[1, 4] = 5
    per_sequence, counts = sequence_losses(logits, labels)
    assert counts.tolist() == [1.0, 1.0]
    # Position 3's label is predicted from logits at position 2 (causal shift).
    expected = torch.nn.functional.cross_entropy(logits[0, 2], torch.tensor(2))
    assert per_sequence[0] == pytest.approx(float(expected), rel=1e-5)


def test_loss_is_computed_in_float32_from_bf16_logits():
    # bf16 has ~3 decimal digits; reducing cross-entropy in it loses exactly the
    # bits a small LoRA gradient lives in.
    logits = torch.randn(1, 4, 6, dtype=torch.bfloat16)
    labels = torch.tensor([[-100, 1, -100, 3]])
    per_sequence, _ = sequence_losses(logits, labels)
    assert per_sequence.dtype is torch.float32


def test_sequence_weights_shift_the_batch_loss():
    torch.manual_seed(0)
    logits = torch.randn(2, 4, 6)
    labels = torch.tensor([[-100, 1, -100, -100], [-100, -100, -100, 2]])
    per_sequence, _ = sequence_losses(logits, labels)
    even = weighted_loss(logits, labels, torch.tensor([1.0, 1.0]))
    skewed = weighted_loss(logits, labels, torch.tensor([0.0, 1.0]))
    assert float(even) == pytest.approx(float(per_sequence.mean()), rel=1e-5)
    assert float(skewed) == pytest.approx(float(per_sequence[1]), rel=1e-5)


def test_long_sequence_cannot_drown_short_ones():
    # A ctx-lm sequence has hundreds of supervised tokens and a loo sequence has
    # one; a token-level mean would make the mixing weights a fiction.
    torch.manual_seed(0)
    logits = torch.randn(2, 12, 6)
    labels = torch.full((2, 12), -100)
    labels[0, 1:] = 3           # many supervised tokens
    labels[1, -1] = 4           # exactly one
    per_sequence, counts = sequence_losses(logits, labels)
    assert counts.tolist() == [11.0, 1.0]
    combined = weighted_loss(logits, labels, torch.tensor([1.0, 1.0]))
    assert float(combined) == pytest.approx(float(per_sequence.mean()), rel=1e-5)


def test_batch_without_supervision_raises():
    logits = torch.randn(1, 4, 6)
    labels = torch.full((1, 4), -100)
    with pytest.raises(ValueError, match="no supervised tokens"):
        weighted_loss(logits, labels, torch.tensor([1.0]))


def test_anchor_kl_is_zero_against_itself():
    torch.manual_seed(0)
    logits = torch.randn(2, 5, 9)
    mask = torch.ones(2, 5, dtype=torch.long)
    assert float(anchor_kl(logits, logits, mask)) == pytest.approx(0.0, abs=1e-6)


def test_anchor_kl_is_positive_and_ignores_padding():
    torch.manual_seed(0)
    a, b = torch.randn(1, 4, 9), torch.randn(1, 4, 9)
    full = torch.ones(1, 4, dtype=torch.long)
    partial = torch.tensor([[1, 1, 0, 0]])
    assert float(anchor_kl(a, b, full)) > 0
    assert float(anchor_kl(a, b, partial)) != float(anchor_kl(a, b, full))


# --- the loop ---------------------------------------------------------------


def test_adaptation_reduces_its_own_objective(setup):
    model, tok, inst = setup
    with adapted(model, _cfg(steps=8, lr=1e-2)) as adapter:
        result = adapt_instance(model, tok, inst, _cfg(steps=8, lr=1e-2), adapter)
    assert result.steps_taken == 8
    assert result.final_loss < result.initial_loss, "the inner loop did not learn"
    assert result.final_delta_norm > 0


def test_zero_steps_leaves_the_model_untouched(setup):
    model, tok, inst = setup
    with adapted(model, _cfg(steps=0)) as adapter:
        result = adapt_instance(model, tok, inst, _cfg(steps=0), adapter)
        assert adapter.is_identity
    assert result.steps_taken == 0
    assert result.records == []


def test_none_scope_adapts_nothing(setup):
    model, tok, inst = setup
    cfg = _cfg(scope="none")
    with adapted(model, cfg) as adapter:
        result = adapt_instance(model, tok, inst, cfg, adapter)
    assert result.steps_taken == 0


def test_the_model_is_returned_exactly_after_a_full_instance(setup):
    model, tok, inst = setup
    baseline = fingerprint(model)
    cfg = _cfg(steps=6, lr=1e-2)
    with adapted(model, cfg) as adapter:
        adapt_instance(model, tok, inst, cfg, adapter)
    assert fingerprint(model) == baseline


def test_optimiser_state_does_not_leak_between_instances(setup):
    # A shared optimiser would make instance i's trajectory depend on instance
    # i-1, and the run's accuracy a function of evaluation order.
    model, tok, inst = setup
    cfg = _cfg(steps=4, lr=1e-2)
    trajectories = []
    for _ in range(2):
        with adapted(model, cfg, seed=0) as adapter:
            result = adapt_instance(model, tok, inst, cfg, adapter)
            trajectories.append([r.loss for r in result.records])
    assert trajectories[0] == trajectories[1]


def test_adaptation_is_reproducible_given_the_seed(setup):
    model, tok, inst = setup
    cfg = _cfg(objective="loo-aug", steps=5, aug_orders=2)
    runs = []
    for _ in range(2):
        with adapted(model, cfg, seed=3) as adapter:
            runs.append([r.loss for r in adapt_instance(model, tok, inst, cfg, adapter).records])
    assert runs[0] == runs[1]


def test_gradient_clipping_does_not_bound_an_adam_update(setup):
    # Worth pinning down, because the intuition is wrong: Adam normalises by the
    # gradient's own running magnitude, so its step is roughly `lr` per
    # parameter no matter how hard the gradient was clipped. Clipping controls
    # gradient *spikes*, not update size -- which is why the divergence guard
    # measures the update rather than the gradient.
    model, tok, inst = setup
    loose = _cfg(steps=4, lr=1e-1, grad_clip=0.0)
    tight = _cfg(steps=4, lr=1e-1, grad_clip=1e-6)
    deltas = []
    for cfg in (loose, tight):
        with adapted(model, cfg, seed=0) as adapter:
            result = adapt_instance(model, tok, inst, cfg, adapter)
            deltas.append(result.final_delta_norm)
        assert all(math.isfinite(r.grad_norm) for r in result.records)
    # Clipping the gradient norm from unbounded down to 1e-6 -- five orders of
    # magnitude -- shrinks the resulting weight update by only about 2x.
    assert deltas[1] > deltas[0] / 10, (
        f"expected Adam to normalise most of the clipping away, "
        f"got {deltas[0]:.3g} unclipped vs {deltas[1]:.3g} clipped"
    )
    assert deltas[1] < deltas[0], "clipping should still have some effect"


@pytest.mark.parametrize("objective", ["ctx-lm", "input-lm", "loo", "loo-aug", "ctx-lm+loo"])
def test_every_objective_trains_end_to_end(setup, objective):
    model, tok, inst = setup
    cfg = _cfg(objective=objective, steps=4, lr=5e-3, aug_orders=2)
    with adapted(model, cfg) as adapter:
        result = adapt_instance(model, tok, inst, cfg, adapter)
    assert result.steps_taken == 4
    assert result.n_supervised_tokens > 0
    assert all(math.isfinite(r.loss) for r in result.records)


def test_runaway_adapter_is_caught_even_though_the_loss_stays_finite(setup):
    # The finding that motivated the norm guard: at lr=1e9 the adapter grows to
    # ~1e10 and the model is destroyed, yet cross-entropy saturates rather than
    # overflowing, so every loss the loop prints is a perfectly finite number.
    # An isfinite() check alone would have let this through as a healthy run.
    model, tok, inst = setup
    cfg = _cfg(steps=20, lr=1e9, grad_clip=0.0, max_delta_ratio=1.0)
    with adapted(model, cfg) as adapter:
        result = adapt_instance(model, tok, inst, cfg, adapter)
        assert result.diverged
        assert adapter.is_identity, "a diverged adapter must be reset to the identity"
    assert "base weight norm" in result.reason
    assert all(math.isfinite(r.loss) for r in result.records)


def test_non_finite_loss_is_also_treated_as_divergence():
    from ttt.adapt.trainer import _update_is_runaway

    class _Adapter:
        def base_norm(self):
            return 10.0

    assert _update_is_runaway(_Adapter(), float("inf"), 1.0)
    assert _update_is_runaway(_Adapter(), float("nan"), 1.0)
    assert not _update_is_runaway(_Adapter(), 5.0, 1.0)
    assert _update_is_runaway(_Adapter(), 11.0, 1.0)


def test_guard_can_be_disabled(setup):
    from ttt.adapt.trainer import _update_is_runaway

    class _Adapter:
        def base_norm(self):
            return 1.0

    assert not _update_is_runaway(_Adapter(), 1e12, 0.0)


def test_divergence_flag_survives_to_the_result(setup):
    model, tok, inst = setup
    cfg = _cfg(steps=6, lr=1e9, grad_clip=0.0, max_delta_ratio=1.0)
    with adapted(model, cfg) as adapter:
        result = adapt_instance(model, tok, inst, cfg, adapter)
    assert result.diverged and result.best_step == 0
    assert result.final_delta_norm == 0.0


def test_a_diverged_instance_still_reverts_the_model(setup):
    model, tok, inst = setup
    baseline = fingerprint(model)
    cfg = _cfg(steps=20, lr=1e9, grad_clip=0.0)
    with adapted(model, cfg) as adapter:
        adapt_instance(model, tok, inst, cfg, adapter)
    assert fingerprint(model) == baseline


def test_cost_counters_are_recorded(setup):
    model, tok, inst = setup
    cfg = _cfg(steps=5)
    with adapted(model, cfg) as adapter:
        result = adapt_instance(model, tok, inst, cfg, adapter)
    assert result.backward_tokens > 0
    assert result.forward_tokens == 0, "no anchor and no probe means no extra forwards"


def test_anchor_costs_an_extra_forward_per_step(setup):
    model, tok, inst = setup
    cfg = _cfg(steps=3, anchor_weight=1.0)
    with adapted(model, cfg) as adapter:
        result = adapt_instance(model, tok, inst, cfg, adapter)
    assert result.forward_tokens == result.backward_tokens
    assert all(r.anchor_loss >= 0 for r in result.records)


def test_anchor_term_is_recorded_and_nonzero_once_the_adapter_moves(setup):
    model, tok, inst = setup
    cfg = _cfg(steps=4, lr=1e-2, anchor_weight=0.5)
    with adapted(model, cfg) as adapter:
        result = adapt_instance(model, tok, inst, cfg, adapter)
    assert result.records[0].anchor_loss == pytest.approx(0.0, abs=1e-6)
    assert result.records[-1].anchor_loss > 0


# --- probe early stopping ---------------------------------------------------


def test_probe_demos_are_held_out_and_scored(setup):
    model, tok, inst = setup
    cfg = _cfg(steps=5, probe_demos=2)
    with adapted(model, cfg) as adapter:
        result = adapt_instance(model, tok, inst, cfg, adapter)
    assert all(r.probe_loss is not None for r in result.records)
    assert result.forward_tokens > 0, "probing costs forward passes and must be counted"


def test_early_stopping_restores_the_best_step(setup):
    model, tok, inst = setup
    cfg = _cfg(steps=6, lr=1e-2, probe_demos=2)
    with adapted(model, cfg) as adapter:
        result = adapt_instance(model, tok, inst, cfg, adapter)
        losses = [r.probe_loss for r in result.records]
        best = min(range(len(losses)), key=lambda i: losses[i]) + 1
        assert result.best_step == best
        final_state = capture_adapter_state(adapter)
    # Re-running to `best_step` must land on the state that was restored.
    with adapted(model, cfg) as adapter:
        adapt_instance(model, tok, inst, _cfg(steps=best, lr=1e-2, probe_demos=2), adapter)
        replayed = capture_adapter_state(adapter)
    assert all(torch.allclose(a, b, atol=1e-5) for a, b in zip(final_state, replayed))


def test_probe_split_shrinks_the_adaptation_set(setup):
    model, tok, inst = setup
    with adapted(model, _cfg(steps=1)) as adapter:
        full = adapt_instance(model, tok, inst, _cfg(steps=1), adapter)
    with adapted(model, _cfg(steps=1, probe_demos=2)) as adapter:
        held = adapt_instance(model, tok, inst, _cfg(steps=1, probe_demos=2), adapter)
    assert held.n_sequences < full.n_sequences


# --- adapter state helpers --------------------------------------------------


def test_disabled_adapter_restores_what_it_suspended(setup):
    model, tok, inst = setup
    cfg = _cfg(steps=3, lr=1e-2)
    with adapted(model, cfg) as adapter:
        adapt_instance(model, tok, inst, cfg, adapter)
        before = capture_adapter_state(adapter)
        moved = adapter.delta_norm()
        with disabled_adapter(adapter):
            assert adapter.delta_norm() == pytest.approx(0.0)
        after = capture_adapter_state(adapter)
        assert adapter.delta_norm() == pytest.approx(moved)
    assert all(torch.equal(a, b) for a, b in zip(before, after))


def test_capture_and_restore_round_trip(setup):
    model, tok, inst = setup
    cfg = _cfg(steps=2, lr=1e-2)
    with adapted(model, cfg) as adapter:
        adapt_instance(model, tok, inst, cfg, adapter)
        saved = capture_adapter_state(adapter)
        with torch.no_grad():
            for p in adapter.parameters():
                p.add_(1.0)
        restore_adapter_state(adapter, saved)
        assert all(torch.equal(p, s) for p, s in zip(adapter.parameters(), saved))


def test_evaluate_batches_reports_a_finite_loss(setup):
    model, tok, inst = setup
    seq = TrainingSequence(segments=(Segment("Item: x\nClass:"), Segment(" foo", supervised=True)))
    batch = collate(encode_all(tok, [seq]), tok.pad_token_id)
    value = evaluate_batches(model, [batch])
    assert math.isfinite(value) and value > 0


# --- snapshot scope ---------------------------------------------------------


def test_last_k_scope_trains_and_reverts(setup):
    model, tok, inst = setup
    baseline = fingerprint(model)
    cfg = _cfg(scope="last-k", last_k_layers=1, steps=3, lr=1e-3)
    with adapted(model, cfg) as adapter:
        result = adapt_instance(model, tok, inst, cfg, adapter)
        assert result.final_delta_norm > 0
    assert fingerprint(model) == baseline

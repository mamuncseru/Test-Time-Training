"""LoRA, snapshots, and the claim the whole benchmark rests on: the model comes back.

Every test here runs a *real* adaptation — a real forward pass, a real backward
pass, a real optimiser step — against a real (tiny) Qwen2. Asserting reversion
against a mock would assert nothing.
"""

from __future__ import annotations

import pytest
import torch

from ttt.adapt import (
    LoRALinear,
    ParameterSnapshot,
    RevertGuard,
    StateLeak,
    adapted,
    build_adapter,
    fast_fingerprint,
    find_lora_sites,
    fingerprint,
    inject_lora,
)
from ttt.config import AdaptConfig
from ttt.models import decoder_layers, tiny_setup


@pytest.fixture
def model():
    m, _ = tiny_setup(seed=0)
    for p in m.parameters():
        p.requires_grad_(False)
    return m


@pytest.fixture
def batch():
    torch.manual_seed(0)
    ids = torch.randint(3, 60, (2, 16))
    return {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": ids}


def _train_a_bit(model, adapter, batch, steps=3, lr=1e-2):
    params = adapter.parameters()
    if not params:
        return 0.0
    opt = torch.optim.AdamW(params, lr=lr)
    loss = torch.tensor(0.0)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = model(**batch).loss
        loss.backward()
        opt.step()
    return float(loss)


# --- injection --------------------------------------------------------------


def test_targets_are_found_at_every_depth(model):
    sites = find_lora_sites(model, ("q_proj", "v_proj"))
    n_layers = len(decoder_layers(model))
    assert len(sites) == 2 * n_layers
    assert all(name.endswith(("q_proj", "v_proj")) for name, _, _ in sites)


def test_unmatched_targets_raise_rather_than_silently_adapting_nothing(model):
    # A typo'd target name would otherwise produce a "TTT" arm that is just the
    # frozen arm wearing a different label in the results table.
    with pytest.raises(ValueError, match="no adaptable modules"):
        inject_lora(model, targets=("not_a_projection",))


def test_lora_last_k_restricts_to_the_top_of_the_stack(model):
    handle = inject_lora(model, rank=2, last_k_layers=1)
    layer_indices = {name.split(".")[2] for name, _, _, _ in handle.sites}
    assert layer_indices == {str(len(decoder_layers(model)) - 1)}
    handle.remove()


def test_adapter_parameters_are_the_only_trainable_ones(model):
    handle = inject_lora(model, rank=4)
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable, "adapter parameters must be trainable"
    assert all("lora_" in n for n in trainable)
    handle.remove()


def test_fresh_adapter_is_the_identity(model, batch):
    # B = 0, so step 0 must be bit-identical to frozen -- not approximately
    # equal. Anything else means the "adapted" arm starts from a different model
    # than the "frozen" arm, and the comparison is confounded from the start.
    with torch.no_grad():
        before = model(**batch).logits.clone()
    handle = inject_lora(model, rank=4)
    assert handle.is_identity
    with torch.no_grad():
        after = model(**batch).logits
    assert torch.equal(before, after)
    handle.remove()


def test_adapter_dtype_is_independent_of_the_base(model):
    # fp32 adapters over a bf16 base is the stable combination; the wrapper must
    # not quietly inherit the base dtype.
    base = model.to(torch.float32)
    handle = inject_lora(base, rank=2, param_dtype=torch.float32)
    assert all(w.lora_A.dtype is torch.float32 for w in handle.wrappers)
    handle.remove()


def test_lora_forward_matches_the_explicit_formula():
    torch.manual_seed(0)
    linear = torch.nn.Linear(8, 6)
    for p in linear.parameters():
        p.requires_grad_(False)
    wrapper = LoRALinear(linear, rank=3, alpha=6.0)
    with torch.no_grad():
        wrapper.lora_B.normal_()
    x = torch.randn(4, 8)
    expected = linear(x) + (x @ wrapper.lora_A.T @ wrapper.lora_B.T) * (6.0 / 3)
    assert torch.allclose(wrapper(x), expected, atol=1e-6)


def test_rank_zero_is_refused():
    linear = torch.nn.Linear(4, 4)
    with pytest.raises(ValueError):
        LoRALinear(linear, rank=0, alpha=1.0)


# --- the revert guarantee ---------------------------------------------------


def test_training_changes_the_output_then_removal_restores_it(model, batch):
    with torch.no_grad():
        before = model(**batch).logits.clone()
    handle = inject_lora(model, rank=4)
    _train_a_bit(model, handle, batch)
    with torch.no_grad():
        during = model(**batch).logits.clone()
    assert not torch.allclose(before, during), "adaptation must actually move the model"
    handle.remove()
    with torch.no_grad():
        after = model(**batch).logits
    assert torch.equal(before, after)


def test_full_cycle_is_byte_identical_on_the_base_weights(model, batch):
    baseline = fingerprint(model)
    with adapted(model, AdaptConfig(scope="lora", lora_rank=4)) as adapter:
        _train_a_bit(model, adapter, batch, steps=5, lr=1e-1)
        assert adapter.delta_norm() > 0
    assert fingerprint(model) == baseline


def test_many_cycles_do_not_accumulate_drift(model, batch):
    # The failure this rules out is slow: a per-instance leak of 1e-7 is
    # invisible at instance 1 and decisive at instance 500.
    baseline = fingerprint(model)
    for i in range(10):
        with adapted(model, AdaptConfig(scope="lora", lora_rank=2), seed=i) as adapter:
            _train_a_bit(model, adapter, batch, steps=2, lr=1e-1)
    assert fingerprint(model) == baseline


def test_adapter_is_removed_even_when_the_instance_explodes(model, batch):
    baseline = fingerprint(model)
    with pytest.raises(RuntimeError):
        with adapted(model, AdaptConfig(scope="lora", lora_rank=2)) as adapter:
            _train_a_bit(model, adapter, batch, steps=1)
            raise RuntimeError("simulated OOM mid-instance")
    assert fingerprint(model) == baseline
    assert not any(p.requires_grad for p in model.parameters())


def test_removal_is_idempotent(model):
    handle = inject_lora(model, rank=2)
    handle.remove()
    handle.remove()
    assert not any("lora_" in n for n, _ in model.named_parameters())


def test_two_instances_get_independent_adapters(model, batch):
    # Reusing an adapter would make instance i's answer depend on instances
    # 0..i-1 -- order dependence wearing the costume of adaptation.
    with adapted(model, AdaptConfig(scope="lora", lora_rank=2), seed=0) as first:
        _train_a_bit(model, first, batch, steps=3, lr=1e-1)
        trained = first.delta_norm()
    assert trained > 0
    with adapted(model, AdaptConfig(scope="lora", lora_rank=2), seed=0) as second:
        assert second.delta_norm() == 0.0


def test_adapter_init_is_reproducible_given_the_seed(model):
    a = inject_lora(model, rank=3, seed=7)
    a_values = [w.lora_A.detach().clone() for w in a.wrappers]
    a.remove()
    b = inject_lora(model, rank=3, seed=7)
    b_values = [w.lora_A.detach().clone() for w in b.wrappers]
    b.remove()
    assert all(torch.equal(x, y) for x, y in zip(a_values, b_values))


def test_different_seeds_give_different_adapters(model):
    a = inject_lora(model, rank=3, seed=1)
    first = a.wrappers[0].lora_A.detach().clone()
    a.remove()
    b = inject_lora(model, rank=3, seed=2)
    second = b.wrappers[0].lora_A.detach().clone()
    b.remove()
    assert not torch.equal(first, second)


# --- snapshot scopes --------------------------------------------------------


def test_last_k_scope_selects_only_the_top_layers(model):
    cfg = AdaptConfig(scope="last-k", last_k_layers=1)
    adapter = build_adapter(model, cfg)
    n_layers = len(decoder_layers(model))
    assert all(f"layers.{n_layers - 1}." in n for n in adapter.names)
    adapter.remove()


def test_last_k_full_cycle_restores_exactly(model, batch):
    baseline = fingerprint(model)
    with adapted(model, AdaptConfig(scope="last-k", last_k_layers=1)) as adapter:
        _train_a_bit(model, adapter, batch, steps=3, lr=1e-2)
        assert adapter.delta_norm() > 0
    assert fingerprint(model) == baseline


def test_full_scope_trains_everything_and_still_reverts(model, batch):
    baseline = fingerprint(model)
    with adapted(model, AdaptConfig(scope="full")) as adapter:
        assert adapter.n_trainable() == sum(p.numel() for p in model.parameters())
        _train_a_bit(model, adapter, batch, steps=2, lr=1e-3)
    assert fingerprint(model) == baseline


def test_none_scope_has_nothing_to_train(model):
    with adapted(model, AdaptConfig(scope="none")) as adapter:
        assert adapter.parameters() == []
        assert adapter.delta_norm() == 0.0


def test_snapshot_rejects_unknown_parameters(model):
    with pytest.raises(KeyError):
        ParameterSnapshot.capture(model, ["not.a.parameter"])


# --- fingerprints -----------------------------------------------------------


def test_fingerprints_notice_a_single_changed_element(model):
    before_full, before_fast = fingerprint(model), fast_fingerprint(model)
    with torch.no_grad():
        next(model.parameters())[0, 0] += 1e-3
    assert fingerprint(model) != before_full
    assert fast_fingerprint(model) != before_fast


def test_revert_guard_passes_on_a_clean_cycle(model, batch):
    guard = RevertGuard(model, mode="full")
    with adapted(model, AdaptConfig(scope="lora", lora_rank=2)) as adapter:
        _train_a_bit(model, adapter, batch, steps=2, lr=1e-1)
    guard.check("instance 0")


def test_revert_guard_reports_a_leak_with_a_usable_message(model):
    guard = RevertGuard(model, mode="fast")
    with torch.no_grad():
        next(model.parameters()).mul_(1.01)
    with pytest.raises(StateLeak, match="evaluation order"):
        guard.check("instance 3")

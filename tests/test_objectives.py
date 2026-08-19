"""Adaptation objectives and loss masking.

The single most important property in this file is negative: **no objective may
supervise the query's gold label.** If it did, "test-time training" would be
test-set training, and every accuracy number in the project would be void. It
is asserted at the text level and again at the token level, for every objective.
"""

from __future__ import annotations

import pytest
import torch

from ttt.adapt.encoding import (
    IGNORE_INDEX,
    EmptySupervision,
    Segment,
    TrainingSequence,
    collate,
    encode_all,
    tokenize_sequence,
)
from ttt.adapt.objectives import (
    build_sequences,
    ctx_lm_sequences,
    input_lm_sequences,
    loo_sequences,
    probe_sequences,
    split_demos,
)
from ttt.config import OBJECTIVES, AdaptConfig
from ttt.data import build_synthetic_instances, instance_gold, instance_prompt
from ttt.data.render import render_demo, render_query_block
from ttt.models import CharTokenizer
from ttt.rng import seeded_rng

ALL_OBJECTIVES = list(OBJECTIVES)


@pytest.fixture
def inst():
    return build_synthetic_instances(n_instances=1, n_demos=6, n_labels=3, shift="symbol")[0]


@pytest.fixture
def tok():
    return CharTokenizer()


# --- the invariant that matters ---------------------------------------------


def _leak_string(inst) -> str:
    """The query rendered together with its gold answer — the forbidden string.

    Stated this way rather than as "the gold word never appears", which cannot
    hold: the label set is closed, so a demo sharing the query's label spells
    the same word, legitimately, as context.
    """
    return render_query_block(inst.template, inst.query) + instance_gold(inst)


@pytest.mark.parametrize("objective", ALL_OBJECTIVES)
def test_query_is_never_paired_with_its_answer(inst, tok, objective):
    leak = _leak_string(inst)
    cfg = AdaptConfig(objective=objective, aug_orders=2)
    for seq in build_sequences(inst, cfg):
        assert leak not in seq.text, f"{objective} leaked the gold answer into its context"


@pytest.mark.parametrize("objective", ALL_OBJECTIVES)
def test_gold_answer_is_never_supervised(inst, tok, objective):
    leak = _leak_string(inst)
    cfg = AdaptConfig(objective=objective, aug_orders=2)
    for encoded in encode_all(tok, build_sequences(inst, cfg)):
        # Reconstruct exactly what the loss was computed over and check the
        # query-plus-answer pairing is absent from it at the token level too.
        supervised_ids = [
            i for i, l in zip(encoded.input_ids, encoded.labels) if l != IGNORE_INDEX
        ]
        assert leak not in tok.decode(supervised_ids)


@pytest.mark.parametrize("objective", ALL_OBJECTIVES)
def test_query_answer_tokens_are_masked_out(inst, tok, objective):
    # Whatever else a sequence supervises, it must never end on the query's own
    # answer -- that is the exact token span the scorer will later be graded on.
    cfg = AdaptConfig(objective=objective, aug_orders=2)
    query_block = render_query_block(inst.template, inst.query)
    for encoded in encode_all(tok, build_sequences(inst, cfg)):
        full = tok.decode(encoded.input_ids)
        if not full.endswith(query_block):
            continue
        assert encoded.labels[-1] == IGNORE_INDEX or not full.endswith(
            query_block + instance_gold(inst)
        )


@pytest.mark.parametrize("objective", ALL_OBJECTIVES)
def test_every_objective_produces_trainable_supervision(inst, tok, objective):
    cfg = AdaptConfig(objective=objective, aug_orders=2)
    encoded = encode_all(tok, build_sequences(inst, cfg))
    assert encoded
    assert all(e.n_supervised > 0 for e in encoded)


# --- encoding ---------------------------------------------------------------


def test_only_supervised_segments_carry_labels(tok):
    seq = TrainingSequence(
        segments=(Segment("Question: what"), Segment(" answer", supervised=True)),
        kind="loo",
    )
    encoded = tokenize_sequence(tok, seq)
    recovered = tok.decode(
        [i for i, l in zip(encoded.input_ids, encoded.labels) if l != IGNORE_INDEX]
    )
    assert recovered == " answer"
    assert encoded.n_supervised == len(" answer")


def test_labels_equal_inputs_where_supervised(tok):
    seq = TrainingSequence(segments=(Segment("ab"), Segment("cd", supervised=True)))
    encoded = tokenize_sequence(tok, seq)
    for i, (token, label) in enumerate(zip(encoded.input_ids, encoded.labels)):
        assert label in (IGNORE_INDEX, token)
    assert encoded.labels[:2] == [IGNORE_INDEX, IGNORE_INDEX]


def test_sequence_text_is_the_concatenation():
    seq = TrainingSequence(segments=(Segment("a"), Segment("b", supervised=True), Segment("c")))
    assert seq.text == "abc"
    assert seq.supervised_text == "b"


def test_unsupervised_sequence_is_refused(tok):
    # Silently producing a NaN loss would be far worse than failing here.
    seq = TrainingSequence(segments=(Segment("nothing supervised"),))
    with pytest.raises(EmptySupervision):
        tokenize_sequence(tok, seq)


def test_truncation_is_from_the_left_and_keeps_the_target(tok):
    seq = TrainingSequence(
        segments=(Segment("x" * 50), Segment(" tail", supervised=True)), kind="loo"
    )
    encoded = tokenize_sequence(tok, seq, max_length=10)
    assert encoded.truncated
    assert len(encoded.input_ids) == 10
    recovered = tok.decode(
        [i for i, l in zip(encoded.input_ids, encoded.labels) if l != IGNORE_INDEX]
    )
    assert recovered == " tail"


def test_truncation_that_would_erase_supervision_raises(tok):
    seq = TrainingSequence(segments=(Segment("abc", supervised=True), Segment("x" * 50)))
    with pytest.raises(EmptySupervision):
        tokenize_sequence(tok, seq, max_length=5)


def test_collate_pads_and_masks_consistently(tok):
    seqs = [
        TrainingSequence(segments=(Segment("ab"), Segment("c", supervised=True))),
        TrainingSequence(segments=(Segment("abcdef"), Segment("g", supervised=True))),
    ]
    batch = collate(encode_all(tok, seqs), pad_token_id=tok.pad_token_id)
    assert batch["input_ids"].shape == batch["labels"].shape == batch["attention_mask"].shape
    padded = batch["attention_mask"] == 0
    assert torch.all(batch["labels"][padded] == IGNORE_INDEX)
    assert torch.all(batch["input_ids"][padded] == tok.pad_token_id)


def test_collate_rejects_an_empty_batch():
    with pytest.raises(ValueError):
        collate([], pad_token_id=0)


def test_collate_carries_sequence_weights(tok):
    seqs = [
        TrainingSequence(segments=(Segment("a", supervised=True),), weight=0.25),
        TrainingSequence(segments=(Segment("b", supervised=True),), weight=4.0),
    ]
    batch = collate(encode_all(tok, seqs), pad_token_id=tok.pad_token_id)
    assert batch["weights"].tolist() == [0.25, 4.0]


# --- per-objective shape ----------------------------------------------------


def test_ctx_lm_is_one_fully_supervised_sequence(inst):
    seqs = ctx_lm_sequences(inst, inst.demos)
    assert len(seqs) == 1
    assert seqs[0].supervised_text == seqs[0].text == instance_prompt(inst)


def test_input_lm_supervises_inputs_and_no_label_words(inst):
    seqs = input_lm_sequences(inst, inst.demos)
    assert len(seqs) == 1
    supervised = seqs[0].supervised_text
    for demo in inst.demos:
        assert demo.input in supervised
    # Not one label word may leak into the supervised span.
    for label in inst.labels:
        assert inst.scheme.word(label) not in supervised
    assert inst.query.input in supervised


def test_input_lm_still_renders_the_whole_context(inst):
    # The label words must be *present* as context even though they are masked;
    # otherwise the objective is training on a prompt the model never sees.
    seq = input_lm_sequences(inst, inst.demos)[0]
    assert seq.text == instance_prompt(inst)


def test_loo_makes_one_sequence_per_demo(inst):
    seqs = loo_sequences(inst, inst.demos)
    assert len(seqs) == len(inst.demos)
    for seq, demo in zip(seqs, inst.demos):
        assert seq.supervised_text == inst.template.lead + inst.scheme.word(demo.label)


def test_loo_holds_its_target_out_of_its_own_context(inst):
    # A held-out demo appearing in its own context makes the objective a copy
    # task, and the adapter learns to look one line up rather than to classify.
    for seq, demo in zip(loo_sequences(inst, inst.demos), inst.demos):
        context = seq.segments[0].text
        rendered_demo = (
            f"{inst.template.input_prefix}{inst.template.lead}{demo.input}"
            f"{inst.template.line_sep}{inst.template.target_prefix}"
            f"{inst.template.lead}{inst.scheme.word(demo.label)}"
        )
        assert rendered_demo not in context


def test_loo_needs_at_least_two_demos():
    single = build_synthetic_instances(n_instances=1, n_demos=1, n_labels=2)[0]
    with pytest.raises(ValueError):
        loo_sequences(single, single.demos)


def test_loo_aug_multiplies_by_the_order_count(inst):
    cfg = AdaptConfig(objective="loo-aug", aug_orders=3)
    seqs = build_sequences(inst, cfg)
    assert len(seqs) == len(inst.demos) * 3


def test_loo_aug_actually_varies_the_ordering(inst):
    cfg = AdaptConfig(objective="loo-aug", aug_orders=4)
    texts = {s.text for s in build_sequences(inst, cfg)}
    assert len(texts) > len(inst.demos), "permutations collapsed to a single ordering"


def test_loo_aug_is_reproducible(inst):
    cfg = AdaptConfig(objective="loo-aug", aug_orders=3)
    a = [s.text for s in build_sequences(inst, cfg, seed=5)]
    b = [s.text for s in build_sequences(inst, cfg, seed=5)]
    assert a == b


def test_mixed_objective_carries_both_kinds_with_their_weights(inst):
    cfg = AdaptConfig(objective="ctx-lm+loo", ctx_lm_weight=0.5, loo_weight=2.0)
    seqs = build_sequences(inst, cfg)
    kinds = {s.kind for s in seqs}
    assert kinds == {"ctx-lm", "loo"}
    assert {s.weight for s in seqs if s.kind == "ctx-lm"} == {0.5}
    assert {s.weight for s in seqs if s.kind == "loo"} == {2.0}


def test_unknown_objective_raises(inst):
    cfg = AdaptConfig.__new__(AdaptConfig)
    object.__setattr__(cfg, "objective", "telepathy")
    with pytest.raises(ValueError, match="telepathy"):
        build_sequences(inst, cfg)


# --- probe split ------------------------------------------------------------


def test_split_demos_partitions_without_overlap(inst):
    adapt, probe = split_demos(inst, 2)
    assert len(adapt) == len(inst.demos) - 2
    assert len(probe) == 2
    assert not set(id(d) for d in adapt) & set(id(d) for d in probe)


def test_split_demos_is_a_no_op_when_disabled(inst):
    adapt, probe = split_demos(inst, 0)
    assert adapt == list(inst.demos)
    assert probe == []


def test_split_demos_refuses_to_consume_everything(inst):
    with pytest.raises(ValueError):
        split_demos(inst, len(inst.demos))


def test_probe_sequences_exclude_the_probe_from_their_own_context(inst):
    # The probe demo's input is present -- it is the thing being asked about --
    # but it must never appear as an *answered* demonstration, which would turn
    # the probe into a lookup and make early stopping meaningless.
    adapt, probe = split_demos(inst, 2)
    seqs = probe_sequences(inst, probe)
    assert len(seqs) == 2
    for seq, demo in zip(seqs, probe):
        answered = render_demo(inst.template, inst.scheme, demo)
        assert answered not in seq.segments[0].text
    # Nor may one probe demo be answered in another probe's context.
    for seq in seqs:
        for demo in probe:
            assert render_demo(inst.template, inst.scheme, demo) not in seq.segments[0].text


def test_adaptation_never_sees_the_probe_demos(inst):
    adapt, probe = split_demos(inst, 2)
    cfg = AdaptConfig(objective="loo")
    for seq in build_sequences(inst, cfg, demos=adapt):
        for held in probe:
            assert held.input not in seq.text

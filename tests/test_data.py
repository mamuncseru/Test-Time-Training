"""The data layer: shifts, rendering, and the two invariants the benchmark rests on."""

from __future__ import annotations

import random

import pytest

from ttt.config import Config, DataConfig, EvalConfig
from ttt.data import (
    continuation,
    SYMBOL_WORDS,
    Example,
    build_synthetic_instances,
    instance_choices,
    instance_gold,
    instance_prompt,
    label_scheme,
    render_context,
    render_demo,
    render_prompt,
    render_query_block,
    sample_demos,
    shifted_template,
)
from ttt.data.build import build_instances
from ttt.data.shift import FORMAT_TEMPLATE, is_derangement
from ttt.data.synthetic import synthetic_spec, synthetic_task


@pytest.fixture
def spec():
    return synthetic_spec(n_labels=3)


# --- shifts -----------------------------------------------------------------


def test_none_shift_uses_natural_words(spec):
    scheme = label_scheme(spec, "none")
    assert scheme.words == spec.natural_words


def test_symbol_shift_replaces_every_word(spec):
    scheme = label_scheme(spec, "symbol")
    words = [scheme.word(l) for l in spec.labels]
    assert words == list(SYMBOL_WORDS[: len(spec.labels)])
    assert not set(words) & set(spec.natural_words.values())


def test_permute_is_a_derangement(spec):
    # The point of `permute` is that priors are *wrong*, not merely useless. A
    # label that kept its own word would dilute the shift for that class.
    scheme = label_scheme(spec, "permute")
    assert is_derangement(spec, scheme)
    assert sorted(scheme.words.values()) == sorted(spec.natural_words.values())


def test_permute_is_a_bijection_for_two_labels():
    spec2 = synthetic_spec(n_labels=2)
    scheme = label_scheme(spec2, "permute")
    assert scheme.word("c0") == spec2.natural_words["c1"]
    assert scheme.word("c1") == spec2.natural_words["c0"]


def test_format_shift_keeps_words_but_changes_scaffolding(spec):
    scheme = label_scheme(spec, "format")
    assert scheme.words == spec.natural_words
    assert shifted_template(spec, "format") is FORMAT_TEMPLATE
    assert shifted_template(spec, "symbol") is spec.template


def test_unknown_shift_raises(spec):
    with pytest.raises(ValueError):
        label_scheme(spec, "sideways")


def test_symbol_shift_refuses_when_it_would_run_out_of_words(spec):
    from ttt.data.schema import TaskSpec

    labels = tuple(f"l{i}" for i in range(len(SYMBOL_WORDS) + 1))
    wide = TaskSpec(
        name="wide",
        labels=labels,
        natural_words={l: l for l in labels},
        template=spec.template,
    )
    with pytest.raises(ValueError):
        label_scheme(wide, "symbol")


# --- rendering --------------------------------------------------------------


def test_query_block_stops_before_the_lead(spec):
    block = render_query_block(spec.template, Example("a thing", "c0"))
    assert block.endswith(spec.template.target_prefix)
    assert not block.endswith(" ")


def test_prompt_plus_continuation_equals_a_demonstration(spec):
    # This is the invariant the scorer depends on: scoring a label word is
    # exactly scoring the string that a demo of that answer would have been.
    # The prompt carries the instruction as well, so the demo is its tail.
    scheme = label_scheme(spec, "symbol")
    ex = Example("a thing", "c1")
    scored = render_prompt(spec.template, scheme, [], ex) + continuation(
        spec.template, scheme.word("c1")
    )
    assert scored.endswith(render_demo(spec.template, scheme, ex))


def test_prompt_contains_every_demo_and_the_query(spec):
    insts = build_synthetic_instances(n_instances=1, n_demos=4, n_labels=3)
    inst = insts[0]
    prompt = instance_prompt(inst)
    for demo in inst.demos:
        assert demo.input in prompt
        assert inst.scheme.word(demo.label) in prompt
    assert inst.query.input in prompt


def test_gold_word_is_not_in_the_prompt_as_the_answer(spec):
    # The prompt must stop at the target prefix -- the gold continuation is
    # never part of what the model (or the inner loop) reads.
    inst = build_synthetic_instances(n_instances=1, n_demos=4)[0]
    prompt = instance_prompt(inst)
    assert not prompt.endswith(instance_gold(inst))


def test_choices_follow_canonical_label_order(spec):
    inst = build_synthetic_instances(n_instances=1, n_demos=3, shift="symbol")[0]
    choices = instance_choices(inst)
    assert len(choices) == len(inst.labels)
    for choice, label in zip(choices, inst.labels):
        assert choice == inst.template.lead + inst.scheme.word(label)
    assert instance_gold(inst) in choices


def test_render_context_omits_the_query(spec):
    inst = build_synthetic_instances(n_instances=1, n_demos=4)[0]
    ctx = render_context(inst.template, inst.scheme, inst.demos)
    assert inst.query.input not in ctx
    assert instance_prompt(inst).startswith(ctx)


def test_format_shift_changes_the_rendered_string(spec):
    natural = build_synthetic_instances(n_instances=1, n_demos=2, shift="none")[0]
    odd = build_synthetic_instances(n_instances=1, n_demos=2, shift="format")[0]
    assert "[[ INPUT ]]" in instance_prompt(odd)
    assert "[[ INPUT ]]" not in instance_prompt(natural)


# --- demo sampling ----------------------------------------------------------


def test_balanced_sampling_covers_labels_evenly():
    spec, splits = synthetic_task(n_labels=3)
    demos = sample_demos(splits["train"], 9, spec.labels, random.Random(0), balanced=True)
    counts = {l: sum(1 for d in demos if d.label == l) for l in spec.labels}
    assert set(counts.values()) == {3}


def test_balanced_sampling_never_repeats_an_example():
    spec, splits = synthetic_task(n_labels=3)
    demos = sample_demos(splits["train"], 12, spec.labels, random.Random(1))
    assert len({(d.input, d.label) for d in demos}) == len(demos)


def test_head_and_tail_are_each_balanced():
    # `frozen` reads the head; `frozen-more-demos` reads head+tail. Both must be
    # balanced, which a single shuffle of the whole list would not guarantee.
    spec, splits = synthetic_task(n_labels=3)
    demos = sample_demos(
        splits["train"], 12, spec.labels, random.Random(2), n_primary=6
    )
    head, tail = demos[:6], demos[6:]
    for part in (head, tail):
        counts = {l: sum(1 for d in part if d.label == l) for l in spec.labels}
        assert set(counts.values()) == {len(part) // 3}


def test_sampling_more_than_the_pool_raises():
    spec, splits = synthetic_task(n_labels=3)
    with pytest.raises(ValueError):
        sample_demos(splits["train"], len(splits["train"]) + 1, spec.labels, random.Random(0))


# --- instance construction --------------------------------------------------


def _cfg(**data_kwargs):
    return Config(
        data=DataConfig(task="synth3", shift="symbol", n_instances=6, n_demos=6, **data_kwargs),
        eval=EvalConfig(more_demos=12),
    )


def test_instances_are_deterministic_given_the_seed():
    a = build_instances(_cfg())
    b = build_instances(_cfg())
    assert [instance_prompt(i) for i in a] == [instance_prompt(i) for i in b]


def test_instances_do_not_depend_on_the_arm_or_objective():
    # Pairing: two arms must see byte-identical prompts, or the comparison is
    # measuring sampling noise alongside the treatment.
    from ttt.config import AdaptConfig

    frozen = _cfg()
    ttt = Config(
        arm="ttt",
        data=frozen.data,
        eval=frozen.eval,
        adapt=AdaptConfig(objective="loo-aug", steps=32, lr=1e-3),
    )
    assert [instance_prompt(i) for i in build_instances(frozen)] == [
        instance_prompt(i) for i in build_instances(ttt)
    ]


def test_seed_actually_changes_the_draw():
    a = build_instances(_cfg(seed=0))
    b = build_instances(_cfg(seed=1))
    assert [i.query.input for i in a] != [i.query.input for i in b]


def test_demos_and_queries_are_disjoint():
    # A demo reappearing as its own query would leak the gold answer straight
    # into the adaptation objective.
    for inst in build_instances(_cfg()):
        seen = {(d.input, d.label) for d in inst.demos + inst.extra_demos}
        assert (inst.query.input, inst.query.label) not in seen


def test_extra_demos_extend_rather_than_replace():
    for inst in build_instances(_cfg()):
        assert inst.demos_for(6) == inst.demos
        assert inst.demos_for(12)[:6] == inst.demos
        assert len(inst.demos_for(12)) == 12


def test_asking_for_more_demos_than_exist_raises():
    inst = build_instances(_cfg())[0]
    with pytest.raises(ValueError):
        inst.demos_for(999)


def test_instance_to_dict_is_json_safe():
    import json

    inst = build_instances(_cfg())[0]
    payload = json.loads(json.dumps(inst.to_dict()))
    assert payload["shift"] == "symbol"
    assert payload["gold_word"] in SYMBOL_WORDS
    assert payload["n_demos"] == 6

"""The self-supervised objectives, built from the test instance's own context.

The rule every objective obeys, and which the tests enforce: **the query's gold
label is never supervised, and never appears in any sequence.** Everything
trained on is either a demonstration -- which the frozen arm reads too -- or the
query's input text, which is given at test time. TTT here buys adaptation, not
extra information.

The four objectives are chosen to decompose *where* any gain comes from:

    ctx-lm    fit the whole prompt, labels included .... domain + task format
    input-lm  fit the inputs, never the label words .... domain only
    loo       predict a held-out demo's label word ..... task format only
    loo-aug   loo under several demo orderings ......... task format, de-noised

So `loo` beating `input-lm` says TTT is learning the *task*; the two matching
says it is merely acclimatising to the *text*. That contrast is the point of
the objective ablation, and it is why a label-free control is in the set at all.
"""

from __future__ import annotations

import random
from collections.abc import Sequence

from ttt.adapt.encoding import Segment, TrainingSequence
from ttt.config import AdaptConfig
from ttt.data.render import (
    continuation,
    render_context,
    render_demo,
    render_prompt,
    render_query_block,
)
from ttt.data.schema import Example, Instance
from ttt.rng import seeded_rng


def ctx_lm_sequences(inst: Instance, demos: Sequence[Example]) -> list[TrainingSequence]:
    """One sequence: the rendered prompt, supervised end to end.

    This is dynamic evaluation (Krause et al., 2018) applied per instance -- the
    model simply fits the text it is about to be asked about. It supervises the
    demonstrations' label words too, which is what separates it from `input-lm`.

    Note it produces a *single* sequence, so `batch_size` has no effect on this
    objective: `steps` gradient steps are `steps` passes over the same context.
    """
    text = render_prompt(inst.template, inst.scheme, demos, inst.query)
    return [TrainingSequence(segments=(Segment(text, supervised=True),), kind="ctx-lm")]


def input_lm_sequences(inst: Instance, demos: Sequence[Example]) -> list[TrainingSequence]:
    """One sequence over the same text, but only the *inputs* carry loss.

    The label-free control. Every scaffolding token and every label word is
    masked out, so the objective cannot convey the demos' label mapping even in
    principle -- any gain it produces is adaptation to the domain's text.

    Real span corruption (a `[MASK]` sentinel and a reconstruction prompt) was
    the alternative here and was rejected: it introduces a format the model
    never sees at test time, confounding "learned the domain" with "was
    perturbed by an alien template". Restricting ordinary LM loss to the input
    spans has no such confound.
    """
    t = inst.template
    segments: list[Segment] = []
    if t.instruction:
        segments.append(Segment(t.instruction + t.demo_sep))
    for i, demo in enumerate(demos):
        segments.append(Segment(f"{t.input_prefix}{t.lead}"))
        segments.append(Segment(demo.input, supervised=True))
        segments.append(
            Segment(f"{t.line_sep}{t.target_prefix}{t.lead}{inst.scheme.word(demo.label)}")
        )
        segments.append(Segment(t.demo_sep))
    # The query's input is given at test time and carries no label, so it is
    # the most on-distribution text available -- include it.
    segments.append(Segment(f"{t.input_prefix}{t.lead}"))
    segments.append(Segment(inst.query.input, supervised=True))
    segments.append(Segment(f"{t.line_sep}{t.target_prefix}"))
    return [TrainingSequence(segments=tuple(segments), kind="input-lm")]


def loo_sequences(
    inst: Instance,
    demos: Sequence[Example],
    orders: int = 1,
    rng: random.Random | None = None,
) -> list[TrainingSequence]:
    """Leave-one-out: each demo becomes a query for the others.

    The construction is exactly the evaluation prompt with demo `i` standing in
    for the real query, so the inner loop optimises the *same* quantity the
    scorer measures -- which is what makes this objective the strong one, and
    also why it is the one most able to overfit `k` examples.

    `orders > 1` re-renders each held-out demo under several permutations of its
    context. ICL is famously order-sensitive, and with only `k` sequences in the
    batch, a single ordering makes the gradient a sample of one.
    """
    if len(demos) < 2:
        raise ValueError("leave-one-out needs at least two demos")
    sequences: list[TrainingSequence] = []
    for i, held_out in enumerate(demos):
        others = list(demos[:i]) + list(demos[i + 1 :])
        for variant in range(max(1, orders)):
            context = others
            if variant > 0:
                if rng is None:
                    raise ValueError("orders > 1 requires an rng")
                context = list(others)
                rng.shuffle(context)
            prefix = render_prompt(inst.template, inst.scheme, context, held_out)
            answer = continuation(inst.template, inst.scheme.word(held_out.label))
            sequences.append(
                TrainingSequence(
                    segments=(Segment(prefix), Segment(answer, supervised=True)),
                    kind="loo",
                )
            )
    return sequences


def build_sequences(
    inst: Instance,
    cfg: AdaptConfig,
    demos: Sequence[Example] | None = None,
    seed: int | tuple = 0,
) -> list[TrainingSequence]:
    """The adaptation batch for one instance under `cfg.objective`.

    `demos` defaults to the instance's full demo set; the trainer passes a
    subset when it is holding demos out as an early-stopping probe.
    """
    demos = list(inst.demos if demos is None else demos)
    if not demos:
        raise ValueError("no demos to adapt on")
    rng = seeded_rng(seed, "objective", inst.index)
    objective = cfg.objective

    if objective == "ctx-lm":
        return ctx_lm_sequences(inst, demos)
    if objective == "input-lm":
        return input_lm_sequences(inst, demos)
    if objective == "loo":
        return loo_sequences(inst, demos)
    if objective == "loo-aug":
        return loo_sequences(inst, demos, orders=cfg.aug_orders, rng=rng)
    if objective == "ctx-lm+loo":
        mixed = []
        for seq in ctx_lm_sequences(inst, demos):
            mixed.append(
                TrainingSequence(seq.segments, kind=seq.kind, weight=cfg.ctx_lm_weight)
            )
        for seq in loo_sequences(inst, demos):
            mixed.append(TrainingSequence(seq.segments, kind=seq.kind, weight=cfg.loo_weight))
        return mixed
    raise ValueError(f"unknown objective {objective!r}")


def probe_sequences(inst: Instance, probe_demos: Sequence[Example]) -> list[TrainingSequence]:
    """Held-out demos scored the `loo` way, for early stopping.

    Deliberately identical in shape to a `loo` training sequence but built from
    demos the inner loop never trains on, so the probe loss is an honest
    estimate of whether the adapter is still generalising or has begun to
    memorise its `k` examples.
    """
    if not probe_demos:
        return []
    context = [d for d in inst.demos if d not in probe_demos]
    sequences = []
    for held_out in probe_demos:
        prefix = render_prompt(inst.template, inst.scheme, context, held_out)
        answer = continuation(inst.template, inst.scheme.word(held_out.label))
        sequences.append(
            TrainingSequence(
                segments=(Segment(prefix), Segment(answer, supervised=True)),
                kind="probe",
            )
        )
    return sequences


def split_demos(
    inst: Instance, n_probe: int
) -> tuple[list[Example], list[Example]]:
    """`(adapt_demos, probe_demos)` — the probe is taken from the tail.

    Taking a fixed slice rather than a random one keeps the split identical
    across arms and steps, so an early-stopping run and a fixed-step run are
    still comparing the same adaptation data.
    """
    if n_probe <= 0:
        return list(inst.demos), []
    if n_probe >= len(inst.demos):
        raise ValueError(
            f"probe_demos={n_probe} would leave nothing to adapt on "
            f"(instance has {len(inst.demos)} demos)"
        )
    return list(inst.demos[:-n_probe]), list(inst.demos[-n_probe:])


__all__ = [
    "build_sequences",
    "ctx_lm_sequences",
    "input_lm_sequences",
    "loo_sequences",
    "probe_sequences",
    "split_demos",
]

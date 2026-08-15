"""Synthetic tasks, so the whole pipeline is exercisable with no network.

These back the test suite and the offline demo. They mimic the *shape* of the
real ICL suite -- a closed label set, short inputs, a natural prompt form -- so
code paths tested here are the same ones the A40 runs take.

The construction is a lexical concept task: each class owns a disjoint
vocabulary, and an input is filler plus a few of that class's words. It is
learnable in principle from the demonstrations alone, which is what makes it a
fair miniature of the `symbol` shift rather than a shape-only stub.
"""

from __future__ import annotations

from ttt.data.schema import Example, PromptTemplate, TaskSpec
from ttt.rng import seeded_rng

_CLASS_VOCAB = (
    ("thrum", "vane", "quill", "brack", "sloop", "grist"),
    ("plinth", "corvid", "mistral", "sallow", "verge", "tundra"),
    ("cog", "flange", "ratchet", "spindle", "gudgeon", "trestle"),
    ("nectar", "sorrel", "pollen", "briar", "fennel", "yarrow"),
)
_FILLER = ("the", "a", "some", "another", "this", "that", "each", "every")
_NATURAL = ("alpha", "beta", "gamma", "delta")

SYNTH_TEMPLATE = PromptTemplate(
    instruction="Classify each item.",
    input_prefix="Item:",
    target_prefix="Class:",
)


def synthetic_spec(name: str = "synth", n_labels: int = 3) -> TaskSpec:
    if not 2 <= n_labels <= len(_CLASS_VOCAB):
        raise ValueError(f"n_labels must be in [2, {len(_CLASS_VOCAB)}], got {n_labels}")
    labels = tuple(f"c{i}" for i in range(n_labels))
    return TaskSpec(
        name=name,
        labels=labels,
        natural_words={l: _NATURAL[i] for i, l in enumerate(labels)},
        template=SYNTH_TEMPLATE,
    )


def synthetic_examples(
    spec: TaskSpec, n: int, seed: int = 0, split: str = "train"
) -> list[Example]:
    """`n` examples, round-robin over the label set so classes stay balanced.

    `split` is folded into the seed so the demo pool and the query set are
    drawn independently — a demo can never turn up as its own query.
    """
    rng = seeded_rng(seed, split, spec.name)
    out: list[Example] = []
    for i in range(n):
        label = spec.labels[i % len(spec.labels)]
        vocab = _CLASS_VOCAB[spec.labels.index(label)]
        words = [rng.choice(_FILLER), rng.choice(vocab), rng.choice(_FILLER), rng.choice(vocab)]
        out.append(Example(input=" ".join(words), label=label))
    rng.shuffle(out)
    return out


def synthetic_task(name: str = "synth", n_labels: int = 3, seed: int = 0):
    """`(spec, {split: examples})` — the same shape the real loaders return."""
    spec = synthetic_spec(name, n_labels)
    splits = {
        "train": synthetic_examples(spec, 240, seed=seed, split="train"),
        "validation": synthetic_examples(spec, 120, seed=seed, split="validation"),
    }
    return spec, splits

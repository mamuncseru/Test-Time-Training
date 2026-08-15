"""The unit of evaluation: one instance = `k` demonstrations plus one query.

Everything downstream -- the adaptation objectives, the scorer, the compute
accounting -- consumes `Instance` and nothing else, so a new task only has to
produce `Example`s and a `TaskSpec` to become benchmarkable.

The separation that matters here is **canonical label vs surface word**. An
`Example` stores a canonical label key (`"positive"`), never the string the
model actually sees. A `LabelScheme` maps canonical keys to surface words, and
*that* is what a distribution shift rewrites. Keeping the two apart is what
makes `permute` expressible at all: the gold answer is unchanged, only its
spelling moves.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Example:
    """One labelled item. `label` is a canonical key, not a surface string."""

    input: str
    label: str


@dataclass(frozen=True)
class PromptTemplate:
    """Surface form of a prompt.

    `lead` is the string between the target prefix and the label word. A query
    block deliberately stops *before* the lead, so the label word -- lead
    included -- is scored as a plain continuation. Getting this wrong (leaving a
    trailing space in the prompt) is the classic way to make every label word
    score badly at once.
    """

    instruction: str
    input_prefix: str
    target_prefix: str
    lead: str = " "
    line_sep: str = "\n"
    demo_sep: str = "\n\n"


@dataclass(frozen=True)
class TaskSpec:
    """A task's label set, its natural spellings, and its natural prompt form."""

    name: str
    labels: tuple[str, ...]
    natural_words: dict[str, str]
    template: PromptTemplate
    generative: bool = False

    def __post_init__(self) -> None:
        missing = [l for l in self.labels if l not in self.natural_words]
        if missing:
            raise ValueError(f"task {self.name}: no natural word for {missing}")
        if len(set(self.labels)) != len(self.labels):
            raise ValueError(f"task {self.name}: duplicate labels in {self.labels}")


@dataclass(frozen=True)
class LabelScheme:
    """Canonical label -> the surface word the model actually sees."""

    shift: str
    words: dict[str, str]

    def word(self, label: str) -> str:
        try:
            return self.words[label]
        except KeyError:
            raise KeyError(f"label {label!r} has no surface word under shift {self.shift!r}")


@dataclass(frozen=True)
class Instance:
    """One test instance, fully rendered-able and self-describing.

    `extra_demos` exists so the compute-matched `frozen-more-demos` arm can be
    given a longer prompt that *contains* `demos` as a prefix. Sampling a fresh
    larger set instead would confound "more demos" with "different demos", and
    the whole benchmark is built on paired comparisons.
    """

    task: str
    index: int
    demos: tuple[Example, ...]
    query: Example
    scheme: LabelScheme
    template: PromptTemplate
    labels: tuple[str, ...]
    extra_demos: tuple[Example, ...] = ()
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def shift(self) -> str:
        return self.scheme.shift

    @property
    def gold_label(self) -> str:
        return self.query.label

    def demos_for(self, n: int) -> tuple[Example, ...]:
        """The first `n` demos, drawing on `extra_demos` once `demos` runs out."""
        pool = self.demos + self.extra_demos
        if n > len(pool):
            raise ValueError(f"asked for {n} demos, instance {self.index} has {len(pool)}")
        return pool[:n]

    def to_dict(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "index": self.index,
            "shift": self.scheme.shift,
            "n_demos": len(self.demos),
            "query": self.query.input,
            "gold_label": self.query.label,
            "gold_word": self.scheme.word(self.query.label),
            "labels": list(self.labels),
            "words": {l: self.scheme.word(l) for l in self.labels},
            "meta": dict(self.meta),
        }

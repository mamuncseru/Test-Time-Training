"""Distribution shift, with a knob.

Each shift attacks a different part of what the frozen model relies on, so the
four of them together separate "TTT recovers priors" from "TTT learns surface
form":

- `none`     nothing moves. The control. TTT must not *hurt* here.
- `symbol`   label words become metasyntactic nonsense. The mapping from
             meaning to word exists **only** in the demonstrations, so a model
             that ignores the context cannot do better than chance.
- `permute`  label words are cyclically rotated among themselves. Strictly
             harder than `symbol`: the model's priors are not merely useless,
             they are actively wrong, and confidently so.
- `format`   label words stay natural but the prompt scaffolding becomes
             off-distribution. Isolates surface form from semantics.

`permute` uses a *rotation* rather than a random permutation for two reasons:
it is deterministic given the label order, and for any label count >= 2 it is a
derangement, so no label accidentally keeps its own word and dilutes the shift.
"""

from __future__ import annotations

from ttt.data.schema import LabelScheme, PromptTemplate, TaskSpec

# Metasyntactic variables: familiar to a code-trained tokenizer (so they stay
# short) but carrying no sentiment, topic, or entailment signal of their own.
SYMBOL_WORDS = (
    "foo", "bar", "baz", "qux", "corge", "grault",
    "garply", "waldo", "fred", "plugh", "xyzzy", "thud",
)

# Deliberately unlike any instruction-tuning format: bracketed all-caps markers
# and a separator built from a sentinel-looking token.
FORMAT_TEMPLATE = PromptTemplate(
    instruction="",
    input_prefix="[[ INPUT ]]",
    target_prefix="[[ OUTPUT ]]",
    lead=" ",
    line_sep="\n",
    demo_sep="\n<|sep|>\n",
)


def label_scheme(spec: TaskSpec, shift: str) -> LabelScheme:
    """The canonical-label -> surface-word map implied by `shift`."""
    labels = spec.labels
    if shift == "none" or shift == "format":
        words = {l: spec.natural_words[l] for l in labels}
    elif shift == "symbol":
        if len(labels) > len(SYMBOL_WORDS):
            raise ValueError(
                f"task {spec.name} has {len(labels)} labels but only "
                f"{len(SYMBOL_WORDS)} symbol words are defined"
            )
        words = {l: SYMBOL_WORDS[i] for i, l in enumerate(labels)}
    elif shift == "permute":
        if len(labels) < 2:
            raise ValueError("permute needs at least two labels to be a shift")
        n = len(labels)
        words = {l: spec.natural_words[labels[(i + 1) % n]] for i, l in enumerate(labels)}
    else:
        raise ValueError(f"unknown shift {shift!r}")
    return LabelScheme(shift=shift, words=words)


def shifted_template(spec: TaskSpec, shift: str) -> PromptTemplate:
    """The prompt scaffolding implied by `shift` (only `format` changes it)."""
    return FORMAT_TEMPLATE if shift == "format" else spec.template


def is_derangement(spec: TaskSpec, scheme: LabelScheme) -> bool:
    """True when no label kept its natural word — the property `permute` claims."""
    return all(scheme.word(l) != spec.natural_words[l] for l in spec.labels)

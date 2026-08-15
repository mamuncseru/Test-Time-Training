"""Turning an `Instance` into strings.

Every arm and every adaptation objective renders through these functions, which
is the point: if the frozen arm and the TTT arm disagreed by so much as a
newline, the comparison would silently stop being paired.

The one invariant worth stating out loud: a *query* block ends immediately
after the target prefix, with no trailing whitespace, and `continuation()`
supplies the lead. So `prompt + continuation(word)` is always exactly the
string a demonstration of that answer would have been.
"""

from __future__ import annotations

from collections.abc import Sequence

from ttt.data.schema import Example, Instance, LabelScheme, PromptTemplate


def render_demo(template: PromptTemplate, scheme: LabelScheme, ex: Example) -> str:
    return (
        f"{template.input_prefix}{template.lead}{ex.input}{template.line_sep}"
        f"{template.target_prefix}{template.lead}{scheme.word(ex.label)}"
    )


def render_query_block(template: PromptTemplate, ex: Example) -> str:
    """The query, stopping where the answer would begin."""
    return (
        f"{template.input_prefix}{template.lead}{ex.input}{template.line_sep}"
        f"{template.target_prefix}"
    )


def continuation(template: PromptTemplate, word: str) -> str:
    return f"{template.lead}{word}"


def render_prompt(
    template: PromptTemplate,
    scheme: LabelScheme,
    demos: Sequence[Example],
    query: Example,
) -> str:
    blocks = [render_demo(template, scheme, d) for d in demos]
    blocks.append(render_query_block(template, query))
    body = template.demo_sep.join(blocks)
    if template.instruction:
        return f"{template.instruction}{template.demo_sep}{body}"
    return body


def render_context(
    template: PromptTemplate, scheme: LabelScheme, demos: Sequence[Example]
) -> str:
    """Demos only, no query — what the `ctx-lm` and `infill` objectives read."""
    blocks = [render_demo(template, scheme, d) for d in demos]
    body = template.demo_sep.join(blocks)
    if template.instruction:
        return f"{template.instruction}{template.demo_sep}{body}"
    return body


# --- instance-level conveniences -------------------------------------------


def instance_prompt(inst: Instance, n_demos: int | None = None) -> str:
    demos = inst.demos if n_demos is None else inst.demos_for(n_demos)
    return render_prompt(inst.template, inst.scheme, demos, inst.query)


def instance_choices(inst: Instance) -> tuple[str, ...]:
    """Scoreable continuations, one per label, in canonical label order."""
    return tuple(continuation(inst.template, inst.scheme.word(l)) for l in inst.labels)


def instance_gold(inst: Instance) -> str:
    return continuation(inst.template, inst.scheme.word(inst.query.label))

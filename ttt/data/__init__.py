"""Instances, shifts, and rendering."""

from ttt.data.build import build_instances, build_synthetic_instances, sample_demos
from ttt.data.render import (
    continuation,
    instance_choices,
    instance_gold,
    instance_prompt,
    render_context,
    render_demo,
    render_prompt,
    render_query_block,
)
from ttt.data.schema import Example, Instance, LabelScheme, PromptTemplate, TaskSpec
from ttt.data.shift import SYMBOL_WORDS, label_scheme, shifted_template
from ttt.data.sources import (
    ICL_TASKS,
    available_tasks,
    data_dir,
    load_examples,
    materialise,
    task_spec,
)

__all__ = [
    "Example",
    "Instance",
    "LabelScheme",
    "PromptTemplate",
    "TaskSpec",
    "build_instances",
    "build_synthetic_instances",
    "sample_demos",
    "label_scheme",
    "shifted_template",
    "SYMBOL_WORDS",
    "render_demo",
    "render_prompt",
    "render_query_block",
    "render_context",
    "continuation",
    "instance_prompt",
    "instance_choices",
    "instance_gold",
    "load_examples",
    "task_spec",
    "materialise",
    "available_tasks",
    "data_dir",
    "ICL_TASKS",
]

# Adding a task or objective

The pipeline is decoupled around two small data structures: `Instance`
(`ttt/data/schema.py`) and `TrainingSequence` (`ttt/adapt/encoding.py`). Adding
a new task or adaptation objective requires touching only one registry.

## Adding a new task

In `ttt/data/sources.py`, a task builder is a zero-argument function returning
`(TaskSpec, {"train": [Example, ...], "validation": [Example, ...]})`:

```python
def _build_my_task():
    from datasets import load_dataset  # lazy import so offline runs never need datasets

    ds = load_dataset("...")
    spec = TaskSpec(
        name="my_task",
        labels=("class_a", "class_b"),
        natural_words={"class_a": "yes", "class_b": "no"},
        template=PromptTemplate(
            instruction="Classify the input.",
            input_prefix="Text:",
            target_prefix="Label:",
        ),
    )
    splits = {
        "train": [Example(r["text"].strip(), r["label"]) for r in ds["train"]],
        "validation": [Example(r["text"].strip(), r["label"]) for r in ds["validation"]],
    }
    return spec, splits
```

1. Register `"my_task": _build_my_task` in `BUILDERS` in `ttt/data/sources.py`.
2. Keep `datasets` imported inside the builder so compute nodes without network
   access can read the cached JSONL without importing `datasets`.
3. Cache the task on the login node:

```bash
python scripts/prefetch.py --tasks my_task --skip-model
python -m ttt.run --task my_task --shift symbol --show-prompt
```

All four shift transforms (`none`, `symbol`, `permute`, `format`), balanced
demo sampling, all five adaptation objectives, and KV-cached scoring work
automatically.

## Adding a new adaptation objective

Every objective in `ttt/adapt/objectives.py` turns `(inst, demos)` into a
`list[TrainingSequence]`:

```python
def my_objective_sequences(inst: Instance, demos: Sequence[Example]) -> list[TrainingSequence]:
    # Mark only the spans that should carry cross-entropy loss as supervised=True.
    # Never include inst.query.label anywhere in any Segment.
    ...
```

1. Add the objective name to `OBJECTIVES` in `ttt/config.py` (this updates the
   CLI `--objective` choices and validation automatically).
2. Wire it into `build_sequences()` in `ttt/adapt/objectives.py`.
3. Add a test in `tests/test_objectives.py` asserting that `inst.query.label`
   (and its surface word) never enters any supervised token position.

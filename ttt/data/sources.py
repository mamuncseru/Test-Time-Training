"""Task registry and the on-disk cache that makes compute nodes self-sufficient.

Compute nodes have no outbound network, so nothing here may reach for HuggingFace
at run time. The contract is:

    login node   `scripts/prefetch.py` -> builds `data/<task>/<split>.jsonl`
    compute node `load_examples()`     -> reads that JSONL, never imports datasets

`datasets` is imported lazily, inside the builders, precisely so an offline run
that already has its JSONL cannot fail on an import it doesn't need.

Adding a task means adding one builder that returns `(TaskSpec, {split: [Example]})`
with canonical label keys; the shift layer, the renderer and the scorer follow
automatically.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

from ttt.data.schema import Example, PromptTemplate, TaskSpec
from ttt.data.synthetic import synthetic_task

# Full train splits run to 120k examples; a demo pool never needs more than a
# few thousand, and the JSONL is copied around the cluster.
MAX_CACHED_TRAIN = 20_000

# Above this many distinct targets a task is not sensibly scored by ranking
# label words, and should be treated generatively instead.
MAX_DERIVED_LABELS = 12


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def data_dir() -> Path:
    return repo_root() / "data"


def cache_path(task: str, split: str) -> Path:
    return data_dir() / task / f"{split}.jsonl"


# --- builders ---------------------------------------------------------------


def _build_sst2():
    from datasets import load_dataset

    ds = load_dataset("glue", "sst2")
    spec = TaskSpec(
        name="sst2",
        labels=("negative", "positive"),
        natural_words={"negative": "negative", "positive": "positive"},
        template=PromptTemplate(
            instruction="Classify the sentiment of each review.",
            input_prefix="Review:",
            target_prefix="Sentiment:",
        ),
    )
    names = ds["train"].features["label"].names
    splits = {
        "train": [Example(r["sentence"].strip(), names[r["label"]]) for r in ds["train"]],
        "validation": [
            Example(r["sentence"].strip(), names[r["label"]]) for r in ds["validation"]
        ],
    }
    return spec, splits


def _build_agnews():
    from datasets import load_dataset

    ds = load_dataset("ag_news")
    labels = ("world", "sports", "business", "technology")
    spec = TaskSpec(
        name="agnews",
        labels=labels,
        natural_words={l: l for l in labels},
        template=PromptTemplate(
            instruction="Classify the topic of each news article.",
            input_prefix="Article:",
            target_prefix="Topic:",
        ),
    )
    # ag_news ships 'Sci/Tech', which tokenizes badly as a label word.
    remap = {"World": "world", "Sports": "sports", "Business": "business", "Sci/Tech": "technology"}
    names = ds["train"].features["label"].names
    splits = {
        "train": [Example(r["text"].strip(), remap[names[r["label"]]]) for r in ds["train"]],
        # ag_news has no validation split; its test split is the held-out set.
        "validation": [Example(r["text"].strip(), remap[names[r["label"]]]) for r in ds["test"]],
    }
    return spec, splits


def _build_trec():
    from datasets import load_dataset

    ds = load_dataset("trec", trust_remote_code=True)
    remap = {
        "ABBR": "abbreviation",
        "ENTY": "entity",
        "DESC": "description",
        "HUM": "person",
        "LOC": "location",
        "NUM": "number",
    }
    labels = tuple(remap.values())
    spec = TaskSpec(
        name="trec",
        labels=labels,
        natural_words={l: l for l in labels},
        template=PromptTemplate(
            instruction="Classify what each question is asking about.",
            input_prefix="Question:",
            target_prefix="Type:",
        ),
    )
    names = ds["train"].features["coarse_label"].names
    splits = {
        "train": [Example(r["text"].strip(), remap[names[r["coarse_label"]]]) for r in ds["train"]],
        "validation": [
            Example(r["text"].strip(), remap[names[r["coarse_label"]]]) for r in ds["test"]
        ],
    }
    return spec, splits


def _build_rte():
    from datasets import load_dataset

    ds = load_dataset("glue", "rte")
    spec = TaskSpec(
        name="rte",
        labels=("entailment", "not_entailment"),
        natural_words={"entailment": "yes", "not_entailment": "no"},
        template=PromptTemplate(
            instruction="Decide whether the passage implies the statement.",
            input_prefix="Passage:",
            target_prefix="Answer:",
        ),
    )
    names = ds["train"].features["label"].names

    def to_example(r):
        text = f"{r['sentence1'].strip()}\nStatement: {r['sentence2'].strip()}"
        return Example(text, names[r["label"]])

    return spec, {
        "train": [to_example(r) for r in ds["train"]],
        "validation": [to_example(r) for r in ds["validation"]],
    }


def _build_bbh(config: str):
    """A BIG-Bench Hard task: natural distribution shift, no transform applied.

    BBH ships a single 250-example split, so the demo pool and the query set are
    carved out of it deterministically — disjoint by construction, since a demo
    that reappeared as its own query would hand TTT the answer.

    The label set is *derived* from the observed targets. Most BBH tasks are
    closed-form (`Yes`/`No`, `(A)`..`(F)`, `valid`/`invalid`), and deriving
    rather than hard-coding means a new config needs no new code -- but a task
    with an open-ended answer space is refused rather than silently mis-scored.
    """
    from datasets import load_dataset

    ds = load_dataset("lukaemon/bbh", config, trust_remote_code=True)["test"]
    targets = sorted({r["target"] for r in ds})
    if len(targets) > MAX_DERIVED_LABELS:
        raise ValueError(
            f"bbh/{config} has {len(targets)} distinct targets; it is generative, "
            "not a closed-label task, and cannot be scored by ranking label words"
        )
    spec = TaskSpec(
        name=f"bbh_{config}",
        labels=tuple(targets),
        natural_words={t: t for t in targets},
        template=PromptTemplate(
            instruction="",
            input_prefix="Q:",
            target_prefix="A:",
        ),
    )
    rows = [Example(r["input"].strip(), r["target"]) for r in ds]
    n_pool = min(100, len(rows) // 2)
    return spec, {"train": rows[:n_pool], "validation": rows[n_pool:]}


def _build_synth(n_labels: int):
    def build():
        return synthetic_task(name=f"synth{n_labels}", n_labels=n_labels)

    return build


BBH_CONFIGS = (
    "navigate",
    "date_understanding",
    "snarks",
    "logical_deduction_five_objects",
    "logical_deduction_three_objects",
    "boolean_expressions",
    "sports_understanding",
    "hyperbaton",
    "disambiguation_qa",
    "temporal_sequences",
)

BUILDERS: dict[str, Callable[[], tuple[TaskSpec, dict[str, list[Example]]]]] = {
    "sst2": _build_sst2,
    "agnews": _build_agnews,
    "trec": _build_trec,
    "rte": _build_rte,
    **{f"synth{n}": _build_synth(n) for n in (2, 3, 4)},
    **{f"bbh_{c}": (lambda c=c: _build_bbh(c)) for c in BBH_CONFIGS},
}

ICL_TASKS = ("sst2", "agnews", "trec", "rte")
SYNTHETIC_TASKS = tuple(f"synth{n}" for n in (2, 3, 4))


def available_tasks() -> tuple[str, ...]:
    return tuple(sorted(BUILDERS))


# --- cache ------------------------------------------------------------------


def _is_synthetic(task: str) -> bool:
    return task in SYNTHETIC_TASKS


def _write_cache(task: str, splits: dict[str, list[Example]], spec: TaskSpec) -> None:
    target = data_dir() / task
    target.mkdir(parents=True, exist_ok=True)
    for split, examples in splits.items():
        if split == "train" and len(examples) > MAX_CACHED_TRAIN:
            examples = examples[:MAX_CACHED_TRAIN]
        with cache_path(task, split).open("w") as fh:
            for ex in examples:
                fh.write(json.dumps({"input": ex.input, "label": ex.label}) + "\n")
    (target / "spec.json").write_text(
        json.dumps(
            {
                "name": spec.name,
                "labels": list(spec.labels),
                "natural_words": spec.natural_words,
                "template": spec.template.__dict__,
                "generative": spec.generative,
            },
            indent=2,
        )
    )


def _read_spec(task: str) -> TaskSpec | None:
    path = data_dir() / task / "spec.json"
    if not path.exists():
        return None
    raw = json.loads(path.read_text())
    return TaskSpec(
        name=raw["name"],
        labels=tuple(raw["labels"]),
        natural_words=raw["natural_words"],
        template=PromptTemplate(**raw["template"]),
        generative=raw.get("generative", False),
    )


def materialise(task: str, force: bool = False) -> TaskSpec:
    """Build and cache a task. Requires network unless it is synthetic."""
    if task not in BUILDERS:
        raise KeyError(f"unknown task {task!r}; known: {available_tasks()}")
    if not force:
        cached = _read_spec(task)
        if cached is not None:
            return cached
    spec, splits = BUILDERS[task]()
    _write_cache(task, splits, spec)
    return spec


def task_spec(task: str) -> TaskSpec:
    cached = _read_spec(task)
    if cached is not None:
        return cached
    if _is_synthetic(task):
        return materialise(task)
    raise FileNotFoundError(
        f"task {task!r} is not cached under {data_dir()/task}. "
        f"Run `python scripts/prefetch.py --tasks {task}` on the login node "
        "(compute nodes have no outbound network)."
    )


def load_examples(task: str, split: str, limit: int | None = None) -> list[Example]:
    path = cache_path(task, split)
    if not path.exists():
        if _is_synthetic(task):
            materialise(task)
        else:
            raise FileNotFoundError(
                f"{path} is missing. Run `python scripts/prefetch.py --tasks {task}` "
                "on the login node first."
            )
    out: list[Example] = []
    with path.open() as fh:
        for line in fh:
            if not line.strip():
                continue
            raw = json.loads(line)
            out.append(Example(raw["input"], raw["label"]))
            if limit is not None and len(out) >= limit:
                break
    return out

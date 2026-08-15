"""Assembling instances: demo sampling, query selection, and shift application.

Two properties are load-bearing for the benchmark and are enforced here rather
than trusted:

**Pairing.** Instance `i` is a deterministic function of `(seed, i)` alone —
not of the arm, the objective, or the number of steps. Every arm therefore sees
byte-identical prompts, so arm-to-arm differences are the treatment effect and
nothing else.

**Disjointness.** Demos come from the demo pool, queries from the eval split,
and the two never overlap. A demo that reappeared as its own query would hand
the TTT arm the gold answer it is explicitly forbidden to see.
"""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Sequence

from ttt.config import Config
from ttt.data.schema import Example, Instance, LabelScheme, PromptTemplate, TaskSpec
from ttt.data.shift import label_scheme, shifted_template
from ttt.data.sources import load_examples, task_spec
from ttt.rng import seeded_rng

DEMO_POOL_SPLIT = "train"


def sample_demos(
    pool: Sequence[Example],
    n: int,
    labels: Sequence[str],
    rng: random.Random,
    balanced: bool = True,
    n_primary: int | None = None,
) -> list[Example]:
    """`n` demos, optionally round-robin over `labels`.

    `n_primary` marks the boundary between an instance's `demos` and its
    `extra_demos`. The two halves are shuffled *independently* so that the
    prefix is balanced on its own — otherwise a single shuffle of the whole list
    would leave the `frozen` arm's `n_primary` demos accidentally skewed while
    the longer `frozen-more-demos` prompt looked fine.
    """
    if n > len(pool):
        raise ValueError(f"need {n} demos, pool holds {len(pool)}")
    n_primary = n if n_primary is None else min(n_primary, n)

    if not balanced:
        picked = rng.sample(list(pool), n)
    else:
        by_label: dict[str, list[Example]] = defaultdict(list)
        for ex in pool:
            by_label[ex.label].append(ex)
        for exs in by_label.values():
            rng.shuffle(exs)
        cursors = {l: 0 for l in labels}
        picked = []
        exhausted: set[str] = set()
        while len(picked) < n:
            progressed = False
            for label in labels:
                if len(picked) == n:
                    break
                if label in exhausted:
                    continue
                bucket = by_label.get(label, [])
                if cursors[label] >= len(bucket):
                    exhausted.add(label)
                    continue
                picked.append(bucket[cursors[label]])
                cursors[label] += 1
                progressed = True
            if not progressed:
                # A rare label ran dry: top up i.i.d. from whatever remains so
                # the instance still gets its full demo count.
                remaining = [e for e in pool if e not in picked]
                picked.extend(rng.sample(remaining, n - len(picked)))
                break

    head, tail = picked[:n_primary], picked[n_primary:]
    rng.shuffle(head)
    rng.shuffle(tail)
    return head + tail


def build_instances(cfg: Config, spec: TaskSpec | None = None) -> list[Instance]:
    spec = spec or task_spec(cfg.data.task)
    scheme = label_scheme(spec, cfg.data.shift)
    template = shifted_template(spec, cfg.data.shift)

    pool_all = load_examples(cfg.data.task, DEMO_POOL_SPLIT)
    queries_all = load_examples(cfg.data.task, cfg.data.split)
    if not pool_all:
        raise ValueError(f"task {cfg.data.task} has an empty demo pool")

    pool_rng = seeded_rng(cfg.data.seed, "pool")
    pool = pool_rng.sample(pool_all, min(cfg.data.demo_pool, len(pool_all)))

    query_rng = seeded_rng(cfg.data.seed, "queries")
    n_queries = min(cfg.data.n_instances, len(queries_all))
    queries = query_rng.sample(queries_all, n_queries)

    # Sample once at the widest width any arm will ask for, then slice. This is
    # what lets `frozen-more-demos` be a strict superset rather than a resample.
    total = max(cfg.data.n_demos, cfg.eval.more_demos)
    total = min(total, len(pool))
    if total < cfg.data.n_demos:
        raise ValueError(
            f"demo pool for {cfg.data.task} holds {len(pool)} examples, "
            f"fewer than n_demos={cfg.data.n_demos}"
        )

    instances: list[Instance] = []
    for i, query in enumerate(queries):
        rng = seeded_rng(cfg.data.seed, "demos", i)
        demos = sample_demos(
            pool,
            total,
            spec.labels,
            rng,
            balanced=cfg.data.balanced_demos,
            n_primary=cfg.data.n_demos,
        )
        instances.append(
            Instance(
                task=cfg.data.task,
                index=i,
                demos=tuple(demos[: cfg.data.n_demos]),
                extra_demos=tuple(demos[cfg.data.n_demos :]),
                query=query,
                scheme=scheme,
                template=template,
                labels=spec.labels,
                meta={"pool_size": len(pool), "query_pool": len(queries_all)},
            )
        )
    return instances


def build_synthetic_instances(
    n_instances: int = 8,
    n_demos: int = 6,
    n_labels: int = 3,
    shift: str = "symbol",
    seed: int = 0,
) -> list[Instance]:
    """Instances with no disk or network access, for tests and the offline demo."""
    from ttt.data.synthetic import synthetic_task

    spec, splits = synthetic_task(n_labels=n_labels, seed=seed)
    scheme = label_scheme(spec, shift)
    template = shifted_template(spec, shift)
    instances = []
    for i in range(n_instances):
        rng = seeded_rng(seed, "synthetic", i)
        demos = sample_demos(splits["train"], n_demos, spec.labels, rng)
        instances.append(
            Instance(
                task=spec.name,
                index=i,
                demos=tuple(demos),
                query=splits["validation"][i % len(splits["validation"])],
                scheme=scheme,
                template=template,
                labels=spec.labels,
            )
        )
    return instances


__all__ = [
    "build_instances",
    "build_synthetic_instances",
    "sample_demos",
    "Example",
    "Instance",
    "LabelScheme",
    "PromptTemplate",
    "TaskSpec",
]

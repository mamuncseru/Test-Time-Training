"""Fetch everything a run needs, from the login node.

Compute nodes have no outbound network, so both the task caches and the model
weights must be in place before any job is submitted. Run this once, and again
whenever `--base-model` changes:

    .venv/bin/python scripts/prefetch.py
    .venv/bin/python scripts/prefetch.py --tasks sst2 agnews --base-model gpt2

Datasets land in the repo's `data/` as JSONL, which is what the compute node
reads; the model lands in the shared `~/.cache/huggingface`, which is on `/home`
and therefore visible from every node.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ttt.data.sources import (  # noqa: E402
    BBH_CONFIGS,
    ICL_TASKS,
    SYNTHETIC_TASKS,
    data_dir,
    load_examples,
    materialise,
)

DEFAULT_TASKS = list(ICL_TASKS) + [f"bbh_{c}" for c in BBH_CONFIGS] + list(SYNTHETIC_TASKS)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="*", default=DEFAULT_TASKS)
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--force", action="store_true", help="rebuild even if cached")
    parser.add_argument("--skip-model", action="store_true")
    args = parser.parse_args()

    failures = []
    for task in args.tasks:
        try:
            spec = materialise(task, force=args.force)
            train = len(load_examples(task, "train"))
            valid = len(load_examples(task, "validation"))
            print(f"{task:38s} labels={len(spec.labels):2d} train={train:6d} valid={valid:6d}")
        except Exception as exc:  # noqa: BLE001 - report all, fail at the end
            failures.append((task, exc))
            print(f"{task:38s} FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)

    if not args.skip_model:
        from transformers import AutoModelForCausalLM

        from ttt.models.build import build_tokenizer

        build_tokenizer(args.base_model)
        AutoModelForCausalLM.from_pretrained(args.base_model)
        print(f"cached model + tokenizer: {args.base_model}")

    print(f"task cache: {data_dir()}")
    if failures:
        print(f"\n{len(failures)} task(s) failed to prefetch", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

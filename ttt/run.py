"""Command line entry point.

    python -m ttt.run --task sst2 --shift symbol --arm ttt --objective loo
    python -m ttt.run --task sst2 --shift symbol --arm frozen --n-instances 200
    python -m ttt.run --show-prompt          # what the model will actually read
    python -m ttt.run --dry-run              # resolve the config, touch nothing

`--show-prompt` earns its place: almost every silent failure in an ICL
benchmark is a prompt that does not say what its author believed, and the shift
transforms make that easier to get wrong, not harder.
"""

from __future__ import annotations

import argparse
import sys

from ttt.config import build_parser, config_from_args
from ttt.data.build import build_instances
from ttt.data.render import instance_choices, instance_gold, instance_prompt
from ttt.experiment import run_directory, run_experiment


def build_cli() -> argparse.ArgumentParser:
    parser = build_parser()
    group = parser.add_argument_group("execution")
    group.add_argument("--dry-run", action="store_true", help="resolve config and exit")
    group.add_argument("--show-prompt", action="store_true", help="print instance 0 and exit")
    group.add_argument(
        "--no-resume",
        dest="resume",
        action="store_false",
        default=True,
        help="ignore any existing records and start the run over",
    )
    group.add_argument(
        "--check-revert",
        default="fast",
        choices=("none", "fast", "full"),
        help="how hard to verify the frozen weights are unchanged after each instance",
    )
    group.add_argument("--progress-every", type=int, default=20)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_cli().parse_args(argv)
    cfg = config_from_args(args)

    if args.dry_run:
        print(cfg.to_json())
        print(f"\nrun directory: {run_directory(cfg)}", file=sys.stderr)
        return 0

    if args.show_prompt:
        instance = build_instances(cfg)[0]
        print(f"task={cfg.data.task} shift={cfg.data.shift} labels={instance.labels}")
        print(f"label words: {instance.scheme.words}")
        print("-" * 72)
        print(instance_prompt(instance))
        print("-" * 72)
        print(f"choices: {list(instance_choices(instance))}")
        print(f"gold:    {instance_gold(instance)!r}")
        return 0

    run_experiment(
        cfg,
        resume=args.resume,
        check_revert=args.check_revert,
        progress_every=args.progress_every,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

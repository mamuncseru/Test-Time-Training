"""The whole pipeline, on a laptop, in a few seconds.

Runs all four arms over a handful of synthetic instances with a random-init
tiny model — no download, no GPU, no network. The accuracies are meaningless
(the model is random), but everything else is real: the adaptation loop runs,
the cost accounting runs, and the frozen weights are verified byte-identical at
the end.

    .venv/bin/python examples/offline_demo.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ttt.adapt.snapshot import fingerprint  # noqa: E402
from ttt.config import AdaptConfig, Config, DataConfig, EvalConfig, ModelConfig  # noqa: E402
from ttt.data.build import build_instances  # noqa: E402
from ttt.data.render import instance_choices, instance_gold, instance_prompt  # noqa: E402
from ttt.experiment import run_experiment  # noqa: E402
from ttt.models import tiny_setup  # noqa: E402

ARMS = ("frozen", "ttt", "frozen-more-demos", "frozen-sc")


def main() -> int:
    model, tok = tiny_setup(seed=0)
    for p in model.parameters():
        p.requires_grad_(False)
    baseline = fingerprint(model)

    def config(arm: str) -> Config:
        return Config(
            arm=arm,
            data=DataConfig(
                task="synth3", shift="symbol", n_demos=6, n_instances=12, demo_pool=120
            ),
            model=ModelConfig(base_model="tiny", device="cpu", dtype="float32"),
            adapt=AdaptConfig(
                objective="loo", steps=4, lr=5e-3, lora_rank=4, max_delta_ratio=1e3
            ),
            eval=EvalConfig(
                more_demos=12, sc_samples=4 if arm == "frozen-sc" else 1, max_new_tokens=4
            ),
            out_dir=out_dir,
        )

    with tempfile.TemporaryDirectory() as out_dir_str:
        out_dir = out_dir_str

        instance = build_instances(config("frozen"))[0]
        print("=" * 72)
        print(f"task={instance.task}  shift={instance.shift}  labels={instance.labels}")
        print(f"label words under this shift: {instance.scheme.words}")
        print("-" * 72)
        print(instance_prompt(instance))
        print("-" * 72)
        print(f"choices {list(instance_choices(instance))}   gold {instance_gold(instance)!r}")
        print("=" * 72)

        rows = []
        for arm in ARMS:
            summary = run_experiment(
                config(arm), model=model, tok=tok, progress_every=0, stream=sys.stderr
            )
            rows.append(summary)

        header = f"{'arm':20s} {'acc':>6s} {'TFLOP/inst':>11s} {'overhead':>9s} {'s/inst':>8s}"
        print("\n" + header)
        print("-" * len(header))
        for summary in rows:
            cost = summary.cost
            print(
                f"{summary.arm:20s} {summary.accuracy:6.3f} "
                f"{cost['mean_total_tflops']:11.6f} "
                f"{cost['mean_overhead_ratio']:8.2f}x "
                f"{cost['mean_total_seconds']:8.3f}"
            )

    same = fingerprint(model) == baseline
    print(
        f"\nfrozen weights byte-identical after {len(ARMS)} arms x 12 instances: {same}"
    )
    print("(accuracies are noise -- the model is randomly initialised)")
    return 0 if same else 1


if __name__ == "__main__":
    raise SystemExit(main())

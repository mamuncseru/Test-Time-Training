"""Running one arm over a task, and writing down enough to defend the number.

A run is a directory under `results/<run_id>/`:

    config.json       the exact Config, so the run is reconstructible
    environment.json  host, device, dtype, bf16 support, SLURM job id
    instances.jsonl   one record per instance: prediction, cost, adaptation trace
    summary.json      accuracy, cost statistics, divergence count

The JSONL is appended as instances complete, which makes runs **resumable**: a
job that hits the 24-hour wall clock is restarted with the same command and
picks up where it stopped. This matters more than it sounds — the sweep in
Phase 8 is a few hundred runs, and losing one to a queue eviction should cost
minutes, not hours.

Every run also carries a `RevertGuard`. It fingerprints the frozen weights at
the start and re-checks after every instance, so a state leak fails the run at
the instance that caused it rather than showing up as an unexplained trend in
accuracy three hundred instances later.
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch

from ttt.adapt.snapshot import RevertGuard
from ttt.arms import InstanceResult, run_instance
from ttt.config import Config
from ttt.cost import ModelProfile, summarise
from ttt.data.build import build_instances
from ttt.data.schema import Instance
from ttt.env import describe_environment, resolve_device
from ttt.evaluate import accuracy
from ttt.models.build import build_model, model_summary

CONFIG_FILE = "config.json"
ENVIRONMENT_FILE = "environment.json"
INSTANCES_FILE = "instances.jsonl"
SUMMARY_FILE = "summary.json"


@dataclass
class RunSummary:
    run_id: str
    arm: str
    task: str
    shift: str
    n_instances: int = 0
    accuracy: float = float("nan")
    n_diverged: int = 0
    mean_margin: float = float("nan")
    cost: dict = field(default_factory=dict)
    adaptation: dict = field(default_factory=dict)
    seconds: float = 0.0

    def to_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "arm": self.arm,
            "task": self.task,
            "shift": self.shift,
            "n_instances": self.n_instances,
            "accuracy": self.accuracy,
            "n_diverged": self.n_diverged,
            "mean_margin": self.mean_margin,
            "cost": self.cost,
            "adaptation": self.adaptation,
            "seconds": self.seconds,
        }


def run_directory(cfg: Config) -> Path:
    return Path(cfg.out_dir) / cfg.run_id


def completed_indices(path: Path) -> set[int]:
    """Instance indices already written, for resuming.

    Malformed trailing lines are ignored rather than fatal: a job killed
    mid-write leaves a truncated final record, and refusing to resume because of
    it would be the wrong trade.
    """
    if not path.exists():
        return set()
    done: set[int] = set()
    with path.open() as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                done.add(int(json.loads(line)["instance_index"]))
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                continue
    return done


def _ensure_newline_terminated(path: Path) -> None:
    """Close off a partial final line before appending to it.

    A job killed mid-write leaves a record with no trailing newline. Appending
    straight onto that would glue the next run's first record to the fragment,
    corrupting a line that *was* recoverable and losing the instance that
    followed it — silently, since both halves then fail to parse and are
    skipped. One newline turns the fragment into its own ignorable line.
    """
    if not path.exists() or path.stat().st_size == 0:
        return
    with path.open("rb") as fh:
        fh.seek(-1, 2)
        if fh.read(1) == b"\n":
            return
    with path.open("a") as fh:
        fh.write("\n")


def _adaptation_stats(results: list[InstanceResult]) -> dict:
    traces = [r.adaptation for r in results if r.adaptation is not None]
    if not traces:
        return {}
    finished = [t for t in traces if t.records]
    return {
        "mean_steps_taken": sum(t.steps_taken for t in traces) / len(traces),
        "mean_best_step": sum(t.best_step for t in traces) / len(traces),
        "mean_delta_norm": sum(t.final_delta_norm for t in traces) / len(traces),
        "mean_initial_loss": (
            sum(t.initial_loss for t in finished) / len(finished) if finished else float("nan")
        ),
        "mean_final_loss": (
            sum(t.final_loss for t in finished) / len(finished) if finished else float("nan")
        ),
        "mean_sequences": sum(t.n_sequences for t in traces) / len(traces),
        "n_truncated": sum(t.truncated_sequences for t in traces),
    }


def summarise_results(cfg: Config, results: list[InstanceResult], seconds: float) -> RunSummary:
    predictions = [r.prediction for r in results]
    finite_margins = [p.margin for p in predictions if p.margin != float("inf")]
    return RunSummary(
        run_id=cfg.run_id,
        arm=cfg.arm,
        task=cfg.data.task,
        shift=cfg.data.shift,
        n_instances=len(results),
        accuracy=accuracy(predictions),
        n_diverged=sum(1 for r in results if r.meta.get("diverged")),
        mean_margin=(
            sum(finite_margins) / len(finite_margins) if finite_margins else float("nan")
        ),
        cost=summarise([r.cost for r in results]),
        adaptation=_adaptation_stats(results),
        seconds=seconds,
    )


def load_results(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    with path.open() as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return out


def run_experiment(
    cfg: Config,
    model=None,
    tok=None,
    instances: list[Instance] | None = None,
    resume: bool = True,
    check_revert: str = "fast",
    progress_every: int = 20,
    stream=None,
) -> RunSummary:
    """Evaluate `cfg.arm` over the configured instances and write the run out."""
    stream = stream or sys.stdout
    started = time.perf_counter()

    directory = run_directory(cfg)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / CONFIG_FILE).write_text(cfg.to_json())

    device = resolve_device(cfg.model.device)
    if model is None or tok is None:
        model, tok = build_model(cfg.model, device=device)
    else:
        device = next(model.parameters()).device

    torch.manual_seed(cfg.data.seed)
    (directory / ENVIRONMENT_FILE).write_text(
        json.dumps(
            {"environment": describe_environment(device), "model": model_summary(model)},
            indent=2,
        )
    )

    if instances is None:
        instances = build_instances(cfg)

    jsonl = directory / INSTANCES_FILE
    _ensure_newline_terminated(jsonl)
    done = completed_indices(jsonl) if resume else set()
    if done and not resume:
        jsonl.unlink()
    todo = [i for i in instances if i.index not in done]
    print(
        f"[{cfg.run_id}] {len(todo)} of {len(instances)} instances to run"
        + (f" ({len(done)} already complete)" if done else ""),
        file=stream,
        flush=True,
    )

    guard = RevertGuard(model, mode=check_revert) if check_revert != "none" else None
    profile = ModelProfile.from_model(model)
    max_length = cfg.model.max_length or None

    results: list[InstanceResult] = []
    correct = 0
    with jsonl.open("a") as sink:
        for position, inst in enumerate(todo, start=1):
            result = run_instance(
                model, tok, inst, cfg, profile=profile, device=device, max_length=max_length
            )
            sink.write(json.dumps(result.to_dict()) + "\n")
            sink.flush()
            results.append(result)
            correct += int(result.prediction.correct)

            if guard is not None:
                guard.check(f"instance {inst.index}")
            if progress_every and position % progress_every == 0:
                print(
                    f"[{cfg.run_id}] {position}/{len(todo)} "
                    f"acc={correct / position:.3f} "
                    f"mean_s={sum(r.cost.total_seconds for r in results) / position:.3f}",
                    file=stream,
                    flush=True,
                )

    # Re-read from disk so a resumed run summarises the whole thing, not just
    # the slice this process happened to compute.
    all_records = load_results(jsonl)
    summary = _summary_from_records(cfg, all_records, time.perf_counter() - started)
    (directory / SUMMARY_FILE).write_text(json.dumps(summary.to_dict(), indent=2))
    print(
        f"[{cfg.run_id}] done: acc={summary.accuracy:.4f} on {summary.n_instances} "
        f"instances, {summary.n_diverged} diverged, "
        f"{summary.cost.get('mean_total_tflops', 0):.4f} TFLOP/instance",
        file=stream,
        flush=True,
    )
    return summary


def _summary_from_records(cfg: Config, records: list[dict], seconds: float) -> RunSummary:
    """Summarise from serialised records, so resumed runs report over everything."""
    if not records:
        return RunSummary(cfg.run_id, cfg.arm, cfg.data.task, cfg.data.shift, seconds=seconds)

    n = len(records)
    correct = sum(1 for r in records if r["prediction"]["correct"])
    margins = [
        r["prediction"]["margin"]
        for r in records
        if r["prediction"]["margin"] not in (None, float("inf"))
        and r["prediction"]["margin"] != float("inf")
    ]
    diverged = sum(1 for r in records if r.get("meta", {}).get("diverged"))

    def mean(path: list[str]) -> float:
        values = []
        for record in records:
            node = record
            for key in path:
                node = node.get(key, {}) if isinstance(node, dict) else {}
            if isinstance(node, (int, float)):
                values.append(float(node))
        return sum(values) / len(values) if values else float("nan")

    cost = {
        "n_instances": n,
        "mean_total_seconds": mean(["cost", "total_seconds"]),
        "mean_adapt_seconds": mean(["cost", "adapt_seconds"]),
        "mean_answer_seconds": mean(["cost", "answer_seconds"]),
        "mean_total_tflops": mean(["cost", "total_flops"]) / 1e12,
        "mean_adapt_tflops": mean(["cost", "adapt_flops"]) / 1e12,
        "mean_answer_tflops": mean(["cost", "answer_flops"]) / 1e12,
        "mean_overhead_ratio": mean(["cost", "overhead_ratio"]),
        "peak_memory_gb": max(
            (r["cost"].get("peak_memory_bytes", 0) for r in records), default=0
        )
        / 1024**3,
    }
    adaptation = {}
    if any("adaptation" in r for r in records):
        adaptation = {
            "mean_steps_taken": mean(["adaptation", "steps_taken"]),
            "mean_best_step": mean(["adaptation", "best_step"]),
            "mean_delta_norm": mean(["adaptation", "final_delta_norm"]),
            "mean_initial_loss": mean(["adaptation", "initial_loss"]),
            "mean_final_loss": mean(["adaptation", "final_loss"]),
            "mean_sequences": mean(["adaptation", "n_sequences"]),
        }

    return RunSummary(
        run_id=cfg.run_id,
        arm=cfg.arm,
        task=cfg.data.task,
        shift=cfg.data.shift,
        n_instances=n,
        accuracy=correct / n,
        n_diverged=diverged,
        mean_margin=sum(margins) / len(margins) if margins else float("nan"),
        cost=cost,
        adaptation=adaptation,
        seconds=seconds,
    )


__all__ = [
    "run_experiment",
    "RunSummary",
    "run_directory",
    "completed_indices",
    "load_results",
    "summarise_results",
]

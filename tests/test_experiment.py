"""The harness: resumability, revert checking, and end-to-end runs on a tiny model."""

from __future__ import annotations

import json

import pytest
import torch

from ttt.adapt.snapshot import StateLeak, fingerprint
from ttt.config import AdaptConfig, Config, DataConfig, EvalConfig, ModelConfig
from ttt.data.build import build_instances
from ttt.experiment import (
    completed_indices,
    load_results,
    run_directory,
    run_experiment,
)
from ttt.models import tiny_setup
from ttt.run import main as run_main


@pytest.fixture
def model_and_tok():
    model, tok = tiny_setup(seed=0)
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok


def _cfg(tmp_path, arm="frozen", n=4, **adapt):
    base = dict(objective="loo", steps=2, lr=5e-3, lora_rank=4, max_delta_ratio=1e3)
    base.update(adapt)
    return Config(
        arm=arm,
        data=DataConfig(task="synth3", shift="symbol", n_demos=6, n_instances=n, demo_pool=64),
        model=ModelConfig(device="cpu", dtype="float32"),
        adapt=AdaptConfig(**base),
        eval=EvalConfig(more_demos=6),
        out_dir=str(tmp_path),
    )


# --- end to end -------------------------------------------------------------


@pytest.mark.parametrize("arm", ["frozen", "ttt", "frozen-more-demos"])
def test_run_writes_a_complete_directory(tmp_path, model_and_tok, arm, capsys):
    model, tok = model_and_tok
    cfg = _cfg(tmp_path, arm)
    summary = run_experiment(cfg, model=model, tok=tok, progress_every=0)

    directory = run_directory(cfg)
    for name in ("config.json", "environment.json", "instances.jsonl", "summary.json"):
        assert (directory / name).exists(), f"{name} was not written"

    assert summary.n_instances == 4
    assert 0.0 <= summary.accuracy <= 1.0
    records = load_results(directory / "instances.jsonl")
    assert len(records) == 4
    assert {r["instance_index"] for r in records} == {0, 1, 2, 3}


def test_config_on_disk_reconstructs_the_run(tmp_path, model_and_tok):
    model, tok = model_and_tok
    cfg = _cfg(tmp_path, "ttt")
    run_experiment(cfg, model=model, tok=tok, progress_every=0)
    saved = json.loads((run_directory(cfg) / "config.json").read_text())
    assert Config.from_dict(saved) == cfg


def test_summary_reports_cost_and_adaptation(tmp_path, model_and_tok):
    model, tok = model_and_tok
    summary = run_experiment(_cfg(tmp_path, "ttt"), model=model, tok=tok, progress_every=0)
    assert summary.cost["mean_total_tflops"] > 0
    assert summary.cost["mean_overhead_ratio"] > 1.0
    assert summary.adaptation["mean_steps_taken"] == pytest.approx(2.0)


def test_frozen_summary_has_no_adaptation_section(tmp_path, model_and_tok):
    model, tok = model_and_tok
    summary = run_experiment(_cfg(tmp_path, "frozen"), model=model, tok=tok, progress_every=0)
    assert summary.adaptation == {}
    assert summary.cost["mean_overhead_ratio"] == pytest.approx(1.0)


def test_two_arms_on_the_same_seed_answer_the_same_questions(tmp_path, model_and_tok):
    model, tok = model_and_tok
    frozen = _cfg(tmp_path, "frozen")
    ttt = _cfg(tmp_path, "ttt")
    run_experiment(frozen, model=model, tok=tok, progress_every=0)
    run_experiment(ttt, model=model, tok=tok, progress_every=0)
    golds = [
        [r["prediction"]["gold_label"] for r in load_results(run_directory(c) / "instances.jsonl")]
        for c in (frozen, ttt)
    ]
    assert golds[0] == golds[1]


def test_runs_that_differ_only_in_a_knob_do_not_share_a_directory(tmp_path):
    a = _cfg(tmp_path, "ttt", lora_rank=4)
    b = _cfg(tmp_path, "ttt", lora_rank=8)
    assert run_directory(a) != run_directory(b)


# --- resumability -----------------------------------------------------------


def test_a_resumed_run_completes_the_remainder(tmp_path, model_and_tok):
    model, tok = model_and_tok
    cfg = _cfg(tmp_path, "frozen", n=6)
    instances = build_instances(cfg)

    # Simulate a job killed after three instances.
    run_experiment(cfg, model=model, tok=tok, instances=instances[:3], progress_every=0)
    assert len(load_results(run_directory(cfg) / "instances.jsonl")) == 3

    summary = run_experiment(cfg, model=model, tok=tok, instances=instances, progress_every=0)
    records = load_results(run_directory(cfg) / "instances.jsonl")
    assert len(records) == 6
    assert {r["instance_index"] for r in records} == set(range(6))
    assert summary.n_instances == 6, "the summary must cover the whole run, not just the resumed part"


def test_no_resume_reruns_everything(tmp_path, model_and_tok):
    model, tok = model_and_tok
    cfg = _cfg(tmp_path, "frozen", n=3)
    run_experiment(cfg, model=model, tok=tok, progress_every=0)
    run_experiment(cfg, model=model, tok=tok, resume=False, progress_every=0)
    # resume=False appends a fresh pass; every index appears twice.
    records = load_results(run_directory(cfg) / "instances.jsonl")
    assert len(records) == 6


def test_a_truncated_final_line_does_not_block_resuming(tmp_path, model_and_tok):
    # A job killed mid-write leaves a partial record. Refusing to resume because
    # of it would be the wrong trade.
    model, tok = model_and_tok
    cfg = _cfg(tmp_path, "frozen", n=4)
    instances = build_instances(cfg)
    run_experiment(cfg, model=model, tok=tok, instances=instances[:2], progress_every=0)

    jsonl = run_directory(cfg) / "instances.jsonl"
    with jsonl.open("a") as fh:
        fh.write('{"instance_index": 2, "prediction": {"corr')
    assert completed_indices(jsonl) == {0, 1}

    run_experiment(cfg, model=model, tok=tok, instances=instances, progress_every=0)
    indices = {r["instance_index"] for r in load_results(jsonl)}
    assert indices == {0, 1, 2, 3}


def test_completed_indices_on_a_missing_file():
    assert completed_indices(run_directory(Config(out_dir="/nonexistent")) / "x.jsonl") == set()


# --- the revert guard -------------------------------------------------------


def test_the_run_leaves_the_model_byte_identical(tmp_path, model_and_tok):
    model, tok = model_and_tok
    baseline = fingerprint(model)
    run_experiment(_cfg(tmp_path, "ttt"), model=model, tok=tok, progress_every=0)
    assert fingerprint(model) == baseline


def test_a_state_leak_fails_the_run_at_the_instance_that_caused_it(tmp_path, model_and_tok):
    # The guard's whole purpose: catch a leak where it happened, not as an
    # unexplained accuracy trend three hundred instances later.
    model, tok = model_and_tok
    cfg = _cfg(tmp_path, "frozen", n=4)

    import ttt.experiment as experiment_module

    original = experiment_module.run_instance
    calls = {"n": 0}

    def leaky(*args, **kwargs):
        result = original(*args, **kwargs)
        calls["n"] += 1
        if calls["n"] == 2:
            with torch.no_grad():
                next(model.parameters()).add_(1e-2)
        return result

    experiment_module.run_instance = leaky
    try:
        with pytest.raises(StateLeak, match="evaluation order"):
            run_experiment(cfg, model=model, tok=tok, progress_every=0)
    finally:
        experiment_module.run_instance = original


def test_revert_checking_can_be_switched_off(tmp_path, model_and_tok):
    model, tok = model_and_tok
    summary = run_experiment(
        _cfg(tmp_path, "frozen"), model=model, tok=tok, check_revert="none", progress_every=0
    )
    assert summary.n_instances == 4


# --- CLI --------------------------------------------------------------------


def test_dry_run_prints_a_reconstructible_config(capsys):
    assert run_main(["--dry-run", "--task", "synth3", "--arm", "ttt"]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert Config.from_dict(printed).data.task == "synth3"


def test_show_prompt_renders_the_real_prompt(capsys):
    assert (
        run_main(["--show-prompt", "--task", "synth3", "--shift", "symbol", "--n-demos", "4"]) == 0
    )
    out = capsys.readouterr().out
    assert "Item:" in out and "Class:" in out
    assert "gold:" in out
    assert "foo" in out


def test_cli_runs_an_experiment(tmp_path, capsys):
    code = run_main(
        [
            "--task", "synth3", "--shift", "symbol", "--arm", "frozen",
            "--n-instances", "3", "--n-demos", "4", "--more-demos", "4",
            "--base-model", "tiny", "--device", "cpu", "--dtype", "float32",
            "--out-dir", str(tmp_path), "--progress-every", "0",
        ]
    )
    assert code == 0

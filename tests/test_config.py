"""The config layer: validation, CLI round-trips, and run-id uniqueness."""

from __future__ import annotations

import json

import pytest

from ttt.config import AdaptConfig, Config, DataConfig, parse_args


def test_defaults_are_valid():
    cfg = Config()
    assert cfg.arm == "ttt"
    assert cfg.adapt.objective == "loo"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"arm": "nope"},
        {"data": DataConfig(shift="sideways")},
        {"adapt": AdaptConfig(objective="magic")},
        {"adapt": AdaptConfig(scope="everything")},
        {"adapt": AdaptConfig(steps=-1)},
        {"data": DataConfig(n_demos=0)},
    ],
)
def test_invalid_values_are_rejected(kwargs):
    with pytest.raises(ValueError):
        Config(**kwargs)


def test_probe_demos_cannot_consume_every_demo():
    # Holding out all 4 demos would leave the inner loop with nothing to train
    # on, and it would fail as a silent no-op rather than an error.
    with pytest.raises(ValueError):
        Config(data=DataConfig(n_demos=4), adapt=AdaptConfig(probe_demos=4))
    Config(data=DataConfig(n_demos=4), adapt=AdaptConfig(probe_demos=3))


def test_json_round_trip_preserves_everything():
    cfg = Config(
        arm="ttt",
        data=DataConfig(task="agnews", shift="permute", n_demos=8),
        adapt=AdaptConfig(objective="loo-aug", steps=12, lr=3e-4, lora_targets=("q_proj",)),
    )
    again = Config.from_dict(json.loads(cfg.to_json()))
    assert again == cfg
    # tuples must survive the trip as tuples, or run_id hashing changes shape
    assert isinstance(again.adapt.lora_targets, tuple)


def test_cli_parses_nested_sections():
    cfg = parse_args(
        [
            "--task", "trec",
            "--shift", "permute",
            "--arm", "ttt",
            "--objective", "ctx-lm",
            "--steps", "4",
            "--lr", "5e-5",
            "--lora-targets", "q_proj", "v_proj",
        ]
    )
    assert cfg.data.task == "trec"
    assert cfg.data.shift == "permute"
    assert cfg.adapt.objective == "ctx-lm"
    assert cfg.adapt.steps == 4
    assert cfg.adapt.lr == pytest.approx(5e-5)
    assert cfg.adapt.lora_targets == ("q_proj", "v_proj")


def test_cli_rejects_unknown_choices():
    with pytest.raises(SystemExit):
        parse_args(["--shift", "diagonal"])


def test_run_id_is_readable_and_separates_near_identical_runs():
    a = Config(adapt=AdaptConfig(lora_rank=8))
    b = Config(adapt=AdaptConfig(lora_rank=16))
    assert a.run_id != b.run_id, "runs differing only in rank must not share a directory"
    assert a.run_id.startswith("sst2_symbol_ttt_loo-s8")


def test_run_id_is_stable_across_identical_configs():
    assert Config().run_id == Config().run_id

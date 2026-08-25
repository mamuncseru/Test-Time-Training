"""Scoring: the cached and naive paths must agree, and adaptation must be visible."""

from __future__ import annotations

import math

import pytest
import torch

from ttt.adapt.scope import adapted
from ttt.adapt.snapshot import fingerprint
from ttt.adapt.trainer import adapt_instance
from ttt.config import AdaptConfig, EvalConfig
from ttt.data import build_synthetic_instances, instance_choices, instance_prompt
from ttt.evaluate import (
    Prediction,
    accuracy,
    parse_label,
    predict,
    predict_by_ranking,
    predict_by_vote,
    score_continuations,
    score_continuations_naive,
)
from ttt.models import tiny_setup


@pytest.fixture
def setup():
    model, tok = tiny_setup(seed=0)
    for p in model.parameters():
        p.requires_grad_(False)
    inst = build_synthetic_instances(n_instances=1, n_demos=6, n_labels=3, shift="symbol")[0]
    return model, tok, inst


# --- the two scoring paths --------------------------------------------------


@pytest.mark.parametrize("scoring", ["mean", "sum"])
def test_cached_and_naive_scoring_agree(setup, scoring):
    # The cached path is an optimisation of the naive one. If they disagree, the
    # efficiency win has been bought with a wrong answer.
    model, tok, inst = setup
    prompt = instance_prompt(inst)
    choices = list(instance_choices(inst))
    cached, _ = score_continuations(model, tok, prompt, choices, scoring=scoring)
    naive, _ = score_continuations_naive(model, tok, prompt, choices, scoring=scoring)
    assert cached == pytest.approx(naive, abs=1e-4)


def test_cached_scoring_encodes_the_prompt_once(setup):
    # The whole point: a 3-way task must not pay 3x the prompt, or the frozen
    # arm's cost -- the denominator of every efficiency claim here -- is inflated.
    model, tok, inst = setup
    prompt = instance_prompt(inst)
    choices = list(instance_choices(inst))
    _, cached_tokens = score_continuations(model, tok, prompt, choices)
    _, naive_tokens = score_continuations_naive(model, tok, prompt, choices)
    prompt_len = len(tok.encode(prompt))
    assert cached_tokens < prompt_len * 2
    assert naive_tokens > prompt_len * 2


def test_sum_and_mean_differ_when_choices_differ_in_length(setup):
    model, tok, _ = tiny_setup(seed=0), None, None
    model, tok = tiny_setup(seed=0)
    prompt = "Item: a thing\nClass:"
    choices = [" a", " elaborate"]
    mean, _ = score_continuations(model, tok, prompt, choices, scoring="mean")
    total, _ = score_continuations(model, tok, prompt, choices, scoring="sum")
    # Summed log-probability always penalises the longer candidate more.
    assert total[1] < total[0]
    assert (mean[1] - mean[0]) > (total[1] - total[0])


def test_scoring_a_single_choice_works(setup):
    model, tok, inst = setup
    scores, _ = score_continuations(model, tok, "Item: x\nClass:", [" foo"])
    assert len(scores) == 1 and math.isfinite(scores[0])


def test_scores_are_log_probabilities(setup):
    model, tok, inst = setup
    scores, _ = score_continuations(model, tok, instance_prompt(inst), list(instance_choices(inst)))
    assert all(s < 0 for s in scores), "mean log-prob must be negative"


def test_empty_prompt_falls_back_without_crashing(setup):
    model, tok, _ = setup
    scores, _ = score_continuations(model, tok, "", [" foo", " bar"])
    assert len(scores) == 2


# --- prediction -------------------------------------------------------------


def test_prediction_picks_the_highest_scoring_label(setup):
    model, tok, inst = setup
    pred = predict_by_ranking(model, tok, inst, EvalConfig())
    assert pred.predicted_label == max(pred.scores, key=pred.scores.get)
    assert pred.predicted_label in inst.labels
    assert pred.correct == (pred.predicted_label == inst.gold_label)


def test_prediction_records_token_counts(setup):
    model, tok, inst = setup
    pred = predict_by_ranking(model, tok, inst, EvalConfig())
    assert pred.n_prompt_tokens > 0
    assert pred.n_scored_tokens > 0
    assert pred.forward_tokens >= pred.n_prompt_tokens


def test_margin_measures_the_gap_to_the_runner_up():
    pred = Prediction("a", "a", True, scores={"a": -1.0, "b": -1.5, "c": -3.0})
    assert pred.margin == pytest.approx(0.5)


def test_margin_is_infinite_for_a_single_choice():
    assert Prediction("a", "a", True, scores={"a": -1.0}).margin == float("inf")


def test_prediction_serialises(setup):
    import json

    model, tok, inst = setup
    payload = json.loads(json.dumps(predict_by_ranking(model, tok, inst, EvalConfig()).to_dict()))
    assert payload["gold_label"] == inst.gold_label
    assert set(payload["scores"]) == set(inst.labels)


def test_accuracy_over_predictions():
    preds = [
        Prediction("a", "a", True, scores={"a": 0.0}),
        Prediction("b", "a", False, scores={"a": 0.0}),
    ]
    assert accuracy(preds) == pytest.approx(0.5)
    assert math.isnan(accuracy([]))


# --- adaptation changes the answer ------------------------------------------


def test_adaptation_moves_the_scores_and_reverting_restores_them(setup):
    model, tok, inst = setup
    before = predict_by_ranking(model, tok, inst, EvalConfig())
    baseline = fingerprint(model)
    cfg = AdaptConfig(objective="loo", steps=6, lr=1e-2, lora_rank=4, max_delta_ratio=1e3)
    with adapted(model, cfg) as adapter:
        adapt_instance(model, tok, inst, cfg, adapter)
        during = predict_by_ranking(model, tok, inst, EvalConfig())
    after = predict_by_ranking(model, tok, inst, EvalConfig())
    assert during.scores != before.scores, "adaptation had no effect on the answer"
    assert after.scores == pytest.approx(before.scores, abs=1e-6)
    assert fingerprint(model) == baseline


def test_scoring_never_leaves_gradients_behind(setup):
    # Scoring runs under no_grad; a stray graph would leak memory across a
    # 200-instance run and eventually OOM the job.
    model, tok, inst = setup
    predict_by_ranking(model, tok, inst, EvalConfig())
    assert all(p.grad is None for p in model.parameters())


# --- self-consistency -------------------------------------------------------


def test_parse_label_finds_the_earliest_match():
    words = {"c0": "foo", "c1": "bar"}
    assert parse_label(" bar then foo", words) == "c1"
    assert parse_label(" foo then bar", words) == "c0"
    assert parse_label("FOO", words) == "c0"
    assert parse_label("nothing here", words) is None


def test_vote_prediction_returns_a_valid_label(setup):
    model, tok, inst = setup
    cfg = EvalConfig(sc_samples=3, max_new_tokens=4, temperature=0.8)
    pred = predict_by_vote(model, tok, inst, cfg)
    assert pred.method == "vote"
    assert pred.predicted_label in inst.labels
    assert sum(pred.votes.values()) <= 3
    assert pred.forward_tokens > 0


def test_predict_dispatches_on_sample_count(setup):
    model, tok, inst = setup
    assert predict(model, tok, inst, EvalConfig(sc_samples=1)).method == "rank"
    assert (
        predict(model, tok, inst, EvalConfig(sc_samples=2, max_new_tokens=3)).method == "vote"
    )


def test_unparseable_samples_are_abstentions_not_errors(setup):
    # A model that never emits a label word must still produce a prediction, or
    # the arm silently loses instances and its accuracy is computed over a
    # different denominator than the others.
    model, tok, inst = setup
    cfg = EvalConfig(sc_samples=2, max_new_tokens=2, temperature=0.9)
    pred = predict_by_vote(model, tok, inst, cfg)
    assert pred.predicted_label in inst.labels

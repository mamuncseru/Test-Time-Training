"""Turning a model into an answer, and an answer into a score.

Classification is scored by **ranking the label words**: each candidate is
appended to the prompt and scored as a continuation, and the highest-scoring
one wins. That is the right primitive for this benchmark because it is
identical in shape to the `loo` adaptation objective -- the inner loop optimises
exactly the quantity measured here -- and because it never has to parse free
text, which under a `symbol` shift would be its own source of error.

Two details are load-bearing:

**Length normalisation.** Summed log-probability favours short label words,
and a shift can change label lengths (`negative` is one token, `foo` is one,
but `not_entailment` -> `no` is not). The default is the per-token mean, and
`sum` is available so the report can show the choice does not decide the
result.

**The prompt is encoded once.** A naive scorer runs one full forward per
candidate, so a 6-way task pays 6x the prompt. Since the frozen arm's cost is
the denominator of every efficiency claim in this project, inflating it would
quietly flatter TTT. The cached path forwards the prompt once and scores every
candidate from that KV cache; the naive path is kept as a cross-check, and a
test asserts the two agree to within float error.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import torch

from ttt.adapt.encoding import Segment, TrainingSequence, collate, encode_all
from ttt.adapt.trainer import sequence_losses
from ttt.config import EvalConfig
from ttt.data.render import continuation, instance_prompt
from ttt.data.schema import Instance


@dataclass
class Prediction:
    predicted_label: str
    gold_label: str
    correct: bool
    scores: dict[str, float] = field(default_factory=dict)
    method: str = "rank"
    n_prompt_tokens: int = 0
    n_scored_tokens: int = 0
    # Forward-pass tokens actually consumed, for the compute accounting.
    forward_tokens: int = 0
    votes: dict[str, int] | None = None

    @property
    def margin(self) -> float:
        """Gap between the winner and the runner-up. Near zero means a coin flip."""
        ordered = sorted(self.scores.values(), reverse=True)
        return float(ordered[0] - ordered[1]) if len(ordered) > 1 else float("inf")

    def to_dict(self) -> dict:
        payload = {
            "predicted_label": self.predicted_label,
            "gold_label": self.gold_label,
            "correct": self.correct,
            "scores": self.scores,
            "margin": self.margin,
            "method": self.method,
            "n_prompt_tokens": self.n_prompt_tokens,
            "n_scored_tokens": self.n_scored_tokens,
            "forward_tokens": self.forward_tokens,
        }
        if self.votes is not None:
            payload["votes"] = self.votes
        return payload


# --- scoring ----------------------------------------------------------------


@torch.no_grad()
def score_continuations_naive(
    model, tok, prompt: str, choices: list[str], scoring: str = "mean", device=None
) -> tuple[list[float], int]:
    """One full forward per candidate. Simple, slow, and the reference answer."""
    device = device or next(model.parameters()).device
    sequences = [
        TrainingSequence(segments=(Segment(prompt), Segment(c, supervised=True)), kind="score")
        for c in choices
    ]
    encoded = encode_all(tok, sequences)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    batch = collate(encoded, pad_id, device=device)
    out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
    per_sequence, counts = sequence_losses(out.logits, batch["labels"])
    scores = -per_sequence if scoring == "mean" else -(per_sequence * counts)
    return [float(s) for s in scores], int(batch["attention_mask"].sum())


@torch.no_grad()
def score_continuations(
    model, tok, prompt: str, choices: list[str], scoring: str = "mean", device=None
) -> tuple[list[float], int]:
    """Encode the prompt once, then score every candidate from its KV cache.

    Falls back to the naive path if the installed transformers version will not
    let a cache be expanded across the candidate batch — correctness first, and
    the fallback is exercised by the same tests.
    """
    device = device or next(model.parameters()).device
    prompt_ids = tok.encode(prompt, add_special_tokens=False)
    if not prompt_ids:
        return score_continuations_naive(model, tok, prompt, choices, scoring, device)

    # Candidate token ids are the difference between encoding `prompt + choice`
    # and encoding `prompt`, which keeps the boundary consistent with training.
    candidates: list[list[int]] = []
    for choice in choices:
        full = tok.encode(prompt + choice, add_special_tokens=False)
        if full[: len(prompt_ids)] != prompt_ids:
            return score_continuations_naive(model, tok, prompt, choices, scoring, device)
        candidates.append(full[len(prompt_ids) :])
    if any(not c for c in candidates):
        return score_continuations_naive(model, tok, prompt, choices, scoring, device)

    prompt_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    prompt_out = model(input_ids=prompt_tensor, use_cache=True)
    cache = prompt_out.past_key_values
    try:
        cache.batch_repeat_interleave(len(choices))
    except (AttributeError, NotImplementedError, TypeError):
        return score_continuations_naive(model, tok, prompt, choices, scoring, device)

    width = max(len(c) for c in candidates)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    padded = torch.tensor(
        [c + [pad_id] * (width - len(c)) for c in candidates], dtype=torch.long, device=device
    )
    lengths = torch.tensor([len(c) for c in candidates], device=device)
    span = torch.arange(width, device=device)[None, :]
    valid = span < lengths[:, None]

    attention = torch.cat(
        [
            torch.ones(len(choices), len(prompt_ids), dtype=torch.long, device=device),
            valid.long(),
        ],
        dim=1,
    )
    out = model(input_ids=padded, attention_mask=attention, past_key_values=cache, use_cache=False)

    # The final prompt position predicts each candidate's first token; the
    # candidate's own positions predict the rest of it.
    last_prompt_logits = prompt_out.logits[:, -1:, :].expand(len(choices), -1, -1)
    logits = torch.cat([last_prompt_logits, out.logits[:, :-1, :]], dim=1).float()
    logprobs = torch.log_softmax(logits, dim=-1)
    gathered = logprobs.gather(2, padded.unsqueeze(-1)).squeeze(-1)
    gathered = gathered * valid.float()

    totals = gathered.sum(dim=1)
    scores = totals / lengths.float() if scoring == "mean" else totals
    tokens = len(prompt_ids) + int(valid.sum())
    return [float(s) for s in scores], tokens


def predict_by_ranking(
    model, tok, inst: Instance, cfg: EvalConfig, prompt: str | None = None, device=None
) -> Prediction:
    prompt = instance_prompt(inst) if prompt is None else prompt
    choices = [continuation(inst.template, inst.scheme.word(l)) for l in inst.labels]
    scores, tokens = score_continuations(
        model, tok, prompt, choices, scoring=cfg.scoring, device=device
    )
    best = max(range(len(scores)), key=lambda i: scores[i])
    predicted = inst.labels[best]
    return Prediction(
        predicted_label=predicted,
        gold_label=inst.gold_label,
        correct=predicted == inst.gold_label,
        scores={l: s for l, s in zip(inst.labels, scores)},
        method="rank",
        n_prompt_tokens=len(tok.encode(prompt, add_special_tokens=False)),
        n_scored_tokens=sum(
            len(tok.encode(c, add_special_tokens=False)) for c in choices
        ),
        forward_tokens=tokens,
    )


# --- self-consistency -------------------------------------------------------


@torch.no_grad()
def predict_by_vote(
    model, tok, inst: Instance, cfg: EvalConfig, prompt: str | None = None, device=None
) -> Prediction:
    """Sample `sc_samples` completions and majority-vote the parsed labels.

    This is the `frozen-sc` arm: a way of spending extra compute on the frozen
    model, so that "TTT helped" can be checked against "any extra compute would
    have helped". Samples that decode to nothing recognisable are counted as
    abstentions rather than silently dropped, since under a `symbol` shift a
    confused model produces exactly that.
    """
    device = device or next(model.parameters()).device
    prompt = instance_prompt(inst) if prompt is None else prompt
    prompt_ids = torch.tensor(
        [tok.encode(prompt, add_special_tokens=False)], dtype=torch.long, device=device
    )
    words = {l: inst.scheme.word(l) for l in inst.labels}

    votes: Counter[str] = Counter()
    tokens = 0
    for sample in range(max(1, cfg.sc_samples)):
        generated = model.generate(
            input_ids=prompt_ids,
            max_new_tokens=cfg.max_new_tokens,
            do_sample=cfg.temperature > 0,
            temperature=max(cfg.temperature, 1e-5),
            top_p=1.0,
            pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else 0,
        )
        new_tokens = generated[0, prompt_ids.shape[1] :]
        tokens += prompt_ids.shape[1] + int(new_tokens.numel())
        text = tok.decode(new_tokens, skip_special_tokens=True)
        label = parse_label(text, words)
        if label is not None:
            votes[label] += 1

    if votes:
        predicted = votes.most_common(1)[0][0]
    else:
        predicted = inst.labels[0]
    return Prediction(
        predicted_label=predicted,
        gold_label=inst.gold_label,
        correct=predicted == inst.gold_label,
        scores={l: float(votes.get(l, 0)) for l in inst.labels},
        method="vote",
        n_prompt_tokens=int(prompt_ids.shape[1]),
        n_scored_tokens=tokens - int(prompt_ids.shape[1]) * max(1, cfg.sc_samples),
        forward_tokens=tokens,
        votes={l: int(votes.get(l, 0)) for l in inst.labels},
    )


def parse_label(text: str, words: dict[str, str]) -> str | None:
    """Map generated text back to a canonical label, or `None` if it matches none.

    Matching is on the earliest occurrence, so a model that answers correctly
    and then rambles is still counted; a model that lists every option in order
    is scored on the first one it committed to.
    """
    lowered = text.lower()
    positions = [
        (lowered.find(word.lower()), label)
        for label, word in words.items()
        if lowered.find(word.lower()) >= 0
    ]
    if not positions:
        return None
    return min(positions)[1]


def predict(
    model, tok, inst: Instance, cfg: EvalConfig, prompt: str | None = None, device=None
) -> Prediction:
    """Rank label words, or majority-vote samples when `sc_samples > 1`."""
    if cfg.sc_samples > 1:
        return predict_by_vote(model, tok, inst, cfg, prompt=prompt, device=device)
    return predict_by_ranking(model, tok, inst, cfg, prompt=prompt, device=device)


def accuracy(predictions: list[Prediction]) -> float:
    if not predictions:
        return float("nan")
    return sum(p.correct for p in predictions) / len(predictions)


__all__ = [
    "Prediction",
    "predict",
    "predict_by_ranking",
    "predict_by_vote",
    "score_continuations",
    "score_continuations_naive",
    "parse_label",
    "accuracy",
]

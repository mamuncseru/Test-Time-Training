"""Turning rendered text into supervised token batches.

Every adaptation objective is expressed the same way: a sequence is a list of
text **segments**, each flagged supervised or not. `input-lm` supervises the
demo inputs and not the label words; `loo` supervises one label word and
nothing else; `ctx-lm` supervises everything. One masking mechanism, so a
masking bug cannot be objective-specific.

The delicate part is finding segment boundaries in *token* space. Boundaries
are located by tokenizing successive prefixes and taking their lengths, which
is exact whenever tokenization is prefix-monotone -- true at the boundaries
this project actually uses, since a label word always begins with the leading
space that BPE merges into the following token rather than the preceding one.
Where it is not true, the boundary is clamped monotonically and the sequence is
flagged, rather than silently supervising the wrong tokens.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

IGNORE_INDEX = -100


@dataclass(frozen=True)
class Segment:
    text: str
    supervised: bool = False


@dataclass(frozen=True)
class TrainingSequence:
    """One adaptation example: text, plus which parts carry loss."""

    segments: tuple[Segment, ...]
    kind: str = "loo"
    weight: float = 1.0

    @property
    def text(self) -> str:
        return "".join(s.text for s in self.segments)

    @property
    def supervised_text(self) -> str:
        return "".join(s.text for s in self.segments if s.supervised)


@dataclass
class EncodedSequence:
    input_ids: list[int]
    labels: list[int]
    kind: str
    weight: float
    n_supervised: int
    truncated: bool = False
    boundary_clamped: bool = False


class EmptySupervision(ValueError):
    """A sequence carrying no supervised tokens would make the loss NaN."""


def tokenize_sequence(
    tok, seq: TrainingSequence, max_length: int | None = None
) -> EncodedSequence:
    """Encode one sequence, masking every unsupervised token to `-100`.

    Truncation is from the **left**. The supervised span of a `loo` sequence is
    its final few tokens, so trimming the tail to fit a length budget would
    throw away the entire training signal and leave a silently useless batch.
    """
    bounds = [0]
    accumulated = ""
    clamped = False
    for segment in seq.segments:
        accumulated += segment.text
        length = len(tok.encode(accumulated, add_special_tokens=False))
        if length < bounds[-1]:
            length = bounds[-1]
            clamped = True
        bounds.append(length)

    input_ids = tok.encode(accumulated, add_special_tokens=False)
    bounds = [min(b, len(input_ids)) for b in bounds]

    labels = [IGNORE_INDEX] * len(input_ids)
    for index, segment in enumerate(seq.segments):
        if not segment.supervised:
            continue
        for position in range(bounds[index], bounds[index + 1]):
            labels[position] = input_ids[position]

    truncated = False
    if max_length is not None and len(input_ids) > max_length:
        cut = len(input_ids) - max_length
        input_ids, labels = input_ids[cut:], labels[cut:]
        truncated = True

    n_supervised = sum(1 for l in labels if l != IGNORE_INDEX)
    if n_supervised == 0:
        raise EmptySupervision(
            f"{seq.kind!r} sequence has no supervised tokens"
            + (f" after truncating to {max_length}" if truncated else "")
        )
    return EncodedSequence(
        input_ids=input_ids,
        labels=labels,
        kind=seq.kind,
        weight=seq.weight,
        n_supervised=n_supervised,
        truncated=truncated,
        boundary_clamped=clamped,
    )


def collate(encoded: list[EncodedSequence], pad_token_id: int, device=None) -> dict:
    """Right-pad a list of encoded sequences into one batch.

    Padding is masked twice over -- out of the attention mask and out of the
    labels -- so a pad token can influence neither the forward pass nor the loss.
    """
    if not encoded:
        raise ValueError("cannot collate an empty batch")
    width = max(len(e.input_ids) for e in encoded)
    input_ids, labels, mask = [], [], []
    for e in encoded:
        gap = width - len(e.input_ids)
        input_ids.append(e.input_ids + [pad_token_id] * gap)
        labels.append(e.labels + [IGNORE_INDEX] * gap)
        mask.append([1] * len(e.input_ids) + [0] * gap)

    batch = {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "attention_mask": torch.tensor(mask, dtype=torch.long),
    }
    if device is not None:
        batch = {k: v.to(device) for k, v in batch.items()}
    batch["weights"] = torch.tensor(
        [e.weight for e in encoded], dtype=torch.float32, device=device
    )
    return batch


def encode_all(
    tok, sequences: list[TrainingSequence], max_length: int | None = None
) -> list[EncodedSequence]:
    return [tokenize_sequence(tok, s, max_length=max_length) for s in sequences]

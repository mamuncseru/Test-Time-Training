"""Adaptation: what changes during an instance, and how it is undone."""

from ttt.adapt.encoding import (
    IGNORE_INDEX,
    EmptySupervision,
    Segment,
    TrainingSequence,
    collate,
    encode_all,
    tokenize_sequence,
)
from ttt.adapt.lora import LoRAHandle, LoRALinear, find_lora_sites, inject_lora
from ttt.adapt.objectives import build_sequences, probe_sequences, split_demos
from ttt.adapt.scope import NullAdapter, SnapshotAdapter, adapted, build_adapter
from ttt.adapt.snapshot import (
    ParameterSnapshot,
    RevertGuard,
    StateLeak,
    fast_fingerprint,
    fingerprint,
)

__all__ = [
    "Segment",
    "TrainingSequence",
    "tokenize_sequence",
    "encode_all",
    "collate",
    "IGNORE_INDEX",
    "EmptySupervision",
    "build_sequences",
    "probe_sequences",
    "split_demos",
    "LoRALinear",
    "LoRAHandle",
    "inject_lora",
    "find_lora_sites",
    "build_adapter",
    "adapted",
    "NullAdapter",
    "SnapshotAdapter",
    "ParameterSnapshot",
    "RevertGuard",
    "StateLeak",
    "fingerprint",
    "fast_fingerprint",
]

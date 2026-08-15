"""Deterministic seeding from structured keys.

`random.Random` accepts only scalars, but every seed in this project is
naturally a tuple -- `(seed, "demos", instance_index)`, `(seed, "lora", step)`.
Joining the parts into a string keeps the seeds readable in a traceback and
keeps distinct axes from colliding the way arithmetic on integers would
(`seed + index` makes instance 1 of run 0 identical to instance 0 of run 1).
"""

from __future__ import annotations

import random
from typing import Any


def seed_key(*parts: Any) -> str:
    return "|".join(str(p) for p in parts)


def seeded_rng(*parts: Any) -> random.Random:
    return random.Random(seed_key(*parts))


def torch_generator(*parts: Any, device: str = "cpu"):
    """A torch generator seeded from the same structured key space."""
    import torch

    gen = torch.Generator(device=device)
    gen.manual_seed(seeded_rng(*parts).getrandbits(63))
    return gen

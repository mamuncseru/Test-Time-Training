"""Loading the base model, and the structural helpers the adapters need.

Two decisions here are load-bearing for stability rather than convenience:

**The model is loaded frozen and in `eval()` mode, and stays that way.** Nothing
in the inner loop ever calls `train()`. With a batch of `k` leave-one-out
sequences, dropout noise is comparable to the signal, and leaving it on turns a
reproducible adaptation into a stochastic one. Adaptation happens through
adapter parameters that are explicitly re-enabled, never by flipping the whole
model to trainable.

**Nothing here reaches the network at run time.** On a compute node the weights
must already be in the shared cache; a missing model produces an error that
names the fix rather than a hang on retries.
"""

from __future__ import annotations

import torch
from torch import nn

from ttt.config import ModelConfig
from ttt.env import is_offline, resolve_device, resolve_dtype

# Where the decoder stack lives, by architecture family. Checked in order.
_LAYER_PATHS = ("model.layers", "transformer.h", "model.decoder.layers", "gpt_neox.layers")


def build_tokenizer(name: str):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        # Qwen and GPT-2 ship without a pad token; batching needs one, and the
        # attention mask keeps it out of every loss and every score.
        tok.pad_token = tok.eos_token
    return tok


# A random-init stand-in, so `--base-model tiny` exercises the entire pipeline
# -- CLI, harness, adaptation, scoring, accounting -- with no download and no
# GPU. Its answers are meaningless; its plumbing is the real thing.
TINY_MODEL = "tiny"


def build_model(cfg: ModelConfig, device: torch.device | None = None):
    """`(model, tokenizer)`, frozen, in eval mode, on the resolved device."""
    from transformers import AutoModelForCausalLM

    device = device or resolve_device(cfg.device)
    dtype = resolve_dtype(cfg.dtype, device)

    if cfg.base_model == TINY_MODEL:
        from ttt.models.tiny import tiny_setup

        model, tok = tiny_setup()
        model.to(device=device, dtype=dtype)
        model.eval()
        freeze(model)
        return model, tok

    try:
        tok = build_tokenizer(cfg.base_model)
        model = AutoModelForCausalLM.from_pretrained(
            cfg.base_model,
            dtype=dtype,
            attn_implementation=cfg.attn_implementation,
        )
    except OSError as exc:
        hint = (
            " Compute nodes have no outbound network: run "
            "`python scripts/prefetch.py` on the login node first."
            if is_offline()
            else ""
        )
        raise OSError(f"could not load {cfg.base_model!r}.{hint}") from exc

    model.to(device)
    model.eval()
    freeze(model)
    return model, tok


def freeze(model: nn.Module) -> None:
    for param in model.parameters():
        param.requires_grad_(False)


def decoder_layers(model: nn.Module) -> nn.ModuleList:
    """The decoder stack, whatever the architecture calls it."""
    for path in _LAYER_PATHS:
        try:
            layers = model.get_submodule(path)
        except AttributeError:
            continue
        if isinstance(layers, (nn.ModuleList, nn.Sequential)):
            return layers
    raise AttributeError(
        f"could not locate a decoder stack on {type(model).__name__}; "
        f"tried {_LAYER_PATHS}"
    )


def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


def model_summary(model: nn.Module) -> dict:
    layers = decoder_layers(model)
    return {
        "architecture": type(model).__name__,
        "n_layers": len(layers),
        "n_parameters": count_parameters(model),
        "n_trainable": count_parameters(model, trainable_only=True),
        "dtype": str(next(model.parameters()).dtype),
        "device": str(next(model.parameters()).device),
    }

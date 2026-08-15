"""A real transformer and a real tokenizer, small enough to run anywhere.

The test suite must exercise the *same* code paths the A40 runs take -- LoRA
injection, loss masking, batching, generation -- without a download and without
a GPU. Mocking the model would test the mocks; instead this builds a genuine
(randomly initialised) Qwen2 with tiny dimensions, and a character tokenizer
implementing the slice of the HuggingFace tokenizer API the project actually
uses.

Character-level means the vocabulary is ~100 entries, so a tiny model's
embedding table is tiny too, and a forward pass costs microseconds.
"""

from __future__ import annotations

import string
from collections.abc import Sequence

import torch
from transformers import BatchEncoding

PAD, EOS, UNK = "<pad>", "<eos>", "<unk>"


class CharTokenizer:
    """Character-level tokenizer with the HuggingFace surface this project needs.

    Deliberately *not* a mock: it returns real `BatchEncoding`s with real
    padding and attention masks, so a bug in how the project pads or masks shows
    up in the offline tests rather than on the cluster.
    """

    def __init__(self, extra_chars: str = "") -> None:
        alphabet = string.ascii_letters + string.digits + string.punctuation + " \n\t"
        chars = list(dict.fromkeys(alphabet + extra_chars))
        self.itos = [PAD, EOS, UNK] + chars
        self.stoi = {c: i for i, c in enumerate(self.itos)}
        self.pad_token, self.eos_token, self.unk_token = PAD, EOS, UNK
        self.pad_token_id, self.eos_token_id, self.unk_token_id = 0, 1, 2
        self.padding_side = "right"

    def __len__(self) -> int:
        return len(self.itos)

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids = [self.stoi.get(c, self.unk_token_id) for c in text]
        return ids + [self.eos_token_id] if add_special_tokens else ids

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        out = []
        for i in ids:
            i = int(i)
            if skip_special_tokens and i in (self.pad_token_id, self.eos_token_id, self.unk_token_id):
                continue
            out.append(self.itos[i] if 0 <= i < len(self.itos) else UNK)
        return "".join(out)

    def __call__(
        self,
        text: str | Sequence[str],
        return_tensors: str | None = None,
        padding: bool | str = False,
        truncation: bool = False,
        max_length: int | None = None,
        add_special_tokens: bool = False,
    ) -> BatchEncoding:
        texts = [text] if isinstance(text, str) else list(text)
        rows = [self.encode(t, add_special_tokens=add_special_tokens) for t in texts]
        if truncation and max_length is not None:
            rows = [r[:max_length] for r in rows]

        masks = [[1] * len(r) for r in rows]
        if padding:
            width = max((len(r) for r in rows), default=0)
            padded, padded_masks = [], []
            for r, m in zip(rows, masks):
                gap = width - len(r)
                if self.padding_side == "left":
                    padded.append([self.pad_token_id] * gap + r)
                    padded_masks.append([0] * gap + m)
                else:
                    padded.append(r + [self.pad_token_id] * gap)
                    padded_masks.append(m + [0] * gap)
            rows, masks = padded, padded_masks

        data = {"input_ids": rows, "attention_mask": masks}
        if return_tensors == "pt":
            data = {k: torch.tensor(v, dtype=torch.long) for k, v in data.items()}
        return BatchEncoding(data)


def tiny_causal_lm(
    vocab_size: int | None = None,
    hidden_size: int = 32,
    num_layers: int = 2,
    num_heads: int = 4,
    num_kv_heads: int = 2,
    intermediate_size: int = 64,
    seed: int = 0,
    dtype: torch.dtype = torch.float32,
):
    """A randomly initialised Qwen2 — same module names the real 0.5B has.

    Matching the module names is the point: `q_proj`/`k_proj`/`v_proj`/`o_proj`
    are what the LoRA targeting logic looks for, so a targeting bug is caught
    here rather than after a job has queued.
    """
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(seed)
    config = Qwen2Config(
        vocab_size=vocab_size or len(CharTokenizer()),
        hidden_size=hidden_size,
        num_hidden_layers=num_layers,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        intermediate_size=intermediate_size,
        max_position_embeddings=2048,
        tie_word_embeddings=False,
        attn_implementation="eager",
    )
    model = Qwen2ForCausalLM(config).to(dtype)
    model.eval()
    return model


def tiny_setup(seed: int = 0, **kwargs):
    """`(model, tokenizer)` with matching vocabularies."""
    tok = CharTokenizer()
    return tiny_causal_lm(vocab_size=len(tok), seed=seed, **kwargs), tok

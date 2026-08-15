"""The model layer and the offline stand-ins that the rest of the suite runs on."""

from __future__ import annotations

import pytest
import torch

from ttt.models import CharTokenizer, count_parameters, decoder_layers, freeze, model_summary
from ttt.models.tiny import tiny_causal_lm, tiny_setup


@pytest.fixture
def tok():
    return CharTokenizer()


def test_round_trip_is_lossless(tok):
    text = "Review: a fine film\nSentiment: positive"
    assert tok.decode(tok.encode(text)) == text


def test_unknown_characters_map_to_unk_rather_than_crashing(tok):
    ids = tok.encode("café")
    assert ids[-1] == tok.unk_token_id


def test_right_padding_masks_the_padding(tok):
    enc = tok(["ab", "abcd"], padding=True, return_tensors="pt")
    assert enc["input_ids"].shape == (2, 4)
    assert enc["attention_mask"][0].tolist() == [1, 1, 0, 0]
    assert enc["input_ids"][0, 2] == tok.pad_token_id


def test_left_padding_puts_the_pad_first(tok):
    # Generation needs left padding, or a batch's shorter rows decode from the
    # middle of their own padding.
    tok.padding_side = "left"
    enc = tok(["ab", "abcd"], padding=True, return_tensors="pt")
    assert enc["attention_mask"][0].tolist() == [0, 0, 1, 1]
    assert enc["input_ids"][0, -1] == tok.stoi["b"]


def test_truncation_respects_max_length(tok):
    enc = tok("abcdefgh", truncation=True, max_length=3)
    assert enc["input_ids"][0] == tok.encode("abc")


def test_decode_skips_special_tokens_by_default(tok):
    ids = tok.encode("hi", add_special_tokens=True)
    assert ids[-1] == tok.eos_token_id
    assert tok.decode(ids) == "hi"
    assert tok.decode(ids, skip_special_tokens=False).endswith("<eos>")


def test_tiny_model_has_the_projection_names_lora_targets(tok):
    model = tiny_causal_lm(vocab_size=len(tok))
    names = {n.rsplit(".", 1)[-1] for n, _ in model.named_modules()}
    assert {"q_proj", "k_proj", "v_proj", "o_proj"} <= names


def test_tiny_model_and_tokenizer_agree_on_vocabulary():
    model, tok = tiny_setup()
    ids = tok("hello", return_tensors="pt")["input_ids"]
    logits = model(input_ids=ids).logits
    assert logits.shape == (1, ids.shape[1], len(tok))


def test_tiny_model_is_deterministic_given_the_seed():
    a, tok = tiny_setup(seed=3)
    b, _ = tiny_setup(seed=3)
    ids = tok("abc", return_tensors="pt")["input_ids"]
    with torch.no_grad():
        assert torch.equal(a(input_ids=ids).logits, b(input_ids=ids).logits)


def test_decoder_layers_are_found():
    model, _ = tiny_setup()
    layers = decoder_layers(model)
    assert len(layers) == model.config.num_hidden_layers


def test_decoder_layers_raises_on_an_unfamiliar_architecture():
    with pytest.raises(AttributeError, match="decoder stack"):
        decoder_layers(torch.nn.Linear(2, 2))


def test_freeze_leaves_nothing_trainable():
    model, _ = tiny_setup()
    freeze(model)
    assert count_parameters(model, trainable_only=True) == 0
    assert count_parameters(model) > 0


def test_model_summary_reports_the_essentials():
    model, _ = tiny_setup()
    info = model_summary(model)
    assert info["architecture"] == "Qwen2ForCausalLM"
    assert info["n_layers"] == 2
    assert info["n_parameters"] > 0


def test_model_starts_in_eval_mode():
    # Dropout during adaptation would inject noise into a batch of ~16
    # sequences; the model must never be flipped to train().
    model, _ = tiny_setup()
    assert not model.training

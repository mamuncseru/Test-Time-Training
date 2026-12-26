# 02 · Adaptation objectives and loss masking

All five self-supervised objectives in `ttt/adapt/objectives.py` compile down
to the same representation: a list of `TrainingSequence` objects made of
`Segment(text, supervised=...)` pieces. `tokenize_sequence()` encodes each
sequence and sets every unsupervised token's label to `IGNORE_INDEX` (`-100`).

## Build and inspect all five objectives

```python
from ttt.adapt.encoding import encode_all
from ttt.adapt.objectives import build_sequences
from ttt.config import AdaptConfig
from ttt.data.build import build_synthetic_instances
from ttt.models import tiny_setup

_, tok = tiny_setup(seed=0)
inst = build_synthetic_instances(
    n_instances=1, n_demos=4, n_labels=3, shift="symbol", seed=0
)[0]

for obj in ("ctx-lm", "input-lm", "loo", "loo-aug", "ctx-lm+loo"):
    cfg = AdaptConfig(objective=obj, aug_orders=3)
    seqs = build_sequences(inst, cfg, seed=0)
    enc = encode_all(tok, seqs)
    total_toks = sum(len(e.input_ids) for e in enc)
    sup_toks = sum(e.n_supervised for e in enc)
    print(f"{obj:12s}  seqs={len(enc):2d}  total_tokens={total_toks:5d}  supervised_tokens={sup_toks:4d}")
    if obj == "loo":
        print("  sample loo supervised text:", repr(seqs[0].supervised_text))
    if obj == "input-lm":
        print("  input-lm supervised text:  ", repr(seqs[0].supervised_text))
```

Output:

```text
ctx-lm        seqs= 1  total_tokens=  221  supervised_tokens= 221
input-lm      seqs= 1  total_tokens=  221  supervised_tokens= 111
  input-lm supervised text:   'every vane some vanethe quill a vanesome ratchet each gudgeonthat tundra the corvidanother mistral every plinth'
loo           seqs= 4  total_tokens=  712  supervised_tokens=  16
  sample loo supervised text: ' foo'
loo-aug       seqs=12  total_tokens= 2136  supervised_tokens=  48
ctx-lm+loo    seqs= 5  total_tokens=  933  supervised_tokens= 237
```

## Reading the numbers

- **`ctx-lm` vs `input-lm`:** Both produce 1 sequence of 221 tokens (with the
  character tokenizer), but `input-lm` masks out all scaffolding (`Item:`,
  `Class:`) and all label words (`foo`, `bar`, `baz`), supervising only the 111
  input tokens (including the query's input text, never its label).
- **`loo`:** With \(k = 4\) demos, `loo` builds 4 sequences where each demo in
  turn acts as the query for the other 3. Only the 4-character answer span
  (`' foo'`, `' bar'`, `' baz'`) carries loss — 16 supervised tokens total.
- **`loo-aug`:** With `aug_orders=3`, each held-out demo is rendered under 3
  orderings of its context (`4 × 3 = 12` sequences, 48 supervised tokens).
- **`ctx-lm+loo`:** Combines both (`1 + 4 = 5` sequences). In the trainer
  (`weighted_loss()`), loss is averaged **per sequence first** and then
  weighted across sequences, so the 221 supervised tokens of `ctx-lm` do not
  drown out the 4-token `loo` targets.

## Left-truncation under `max_length`

When `max_length` is set (e.g. `--max-length 2048` on long AG News prompts),
`tokenize_sequence()` truncates from the **left** rather than the right. That
preserves the supervised answer tokens at the tail of every `loo` sequence; if
truncation ever removes all supervised tokens, `EmptySupervision` is raised
instead of letting a `NaN` loss through.

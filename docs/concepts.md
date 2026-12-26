# Concepts

## The claim under test

Test-time training only makes sense when **the information needed to close a
performance gap is already present in the test-time context, but the frozen
model fails to use it.** This benchmark is designed to make that condition
literally true and controllable.

Each test instance consists of \(k\) demonstrations plus one query drawn from a
shifted distribution. The frozen model performs ordinary in-context learning.
The TTT arm receives the exact same prompt, takes \(N\) gradient steps on a
self-supervised objective built from those demonstrations (never touching the
query's gold label), produces its answer, and reverts the model weights
byte-for-byte.

The headline question is not merely "does TTT beat frozen?" — any extra compute
might help — but **does TTT beat spending the same FLOPs on the frozen model?**

---

## Distribution shift, with a knob

To turn "TTT helped" into a curve rather than an anecdote, four controlled
shifts are applied to four standard ICL classification tasks (`sst2`, `agnews`,
`trec`, `rte`):

| Shift | Label words become | Prompt scaffolding | What breaks for the frozen model |
| --- | --- | --- | --- |
| `none` | Natural (`positive` / `negative`) | Natural | Nothing — control arm; TTT must not hurt |
| `symbol` | Metasyntactic (`foo`, `bar`, `baz`, …) | Natural | Label mapping exists **only** in the demos |
| `permute` | Cyclically rotated (derangement) | Natural | Pretrained priors are actively **wrong** |
| `format` | Natural | `[[ INPUT ]]` / `[[ OUTPUT ]]` / `<|sep|>` | Surface form is off-distribution |

An `Example` stores a **canonical label** (e.g. `"positive"`), never a surface
string. A `LabelScheme` maps canonical labels to surface words. Because the two
are separated, `permute` rotates the spelling while keeping the gold label
unchanged, and `is_derangement()` guarantees no label keeps its natural word.

To ensure the headline does not rest solely on synthetic shifts, the suite also
includes **10 BIG-Bench Hard tasks** (`bbh_navigate`, `bbh_snarks`,
`bbh_hyperbaton`, `bbh_disambiguation_qa`, `bbh_logical_deduction_three_objects`,
`bbh_logical_deduction_five_objects`, `bbh_date_understanding`,
`bbh_boolean_expressions`, `bbh_sports_understanding`, `bbh_temporal_sequences`)
run with `--shift none` as a natural shift benchmark.

---

## Five self-supervised objectives

Every objective is expressed through one mechanism (`ttt/adapt/encoding.py`): a
`TrainingSequence` of text `Segment`s, each marked `supervised=True` or
`False`. Unsupervised tokens are masked to `-100`, and any sequence exceeding
`max_length` is **left-truncated** so the tail answer tokens are never dropped.

| Objective | Sequences per instance | Supervised tokens | What it isolates |
| --- | --- | --- | --- |
| `ctx-lm` | 1 (full rendered prompt) | All prompt tokens (demos + query input) | Dynamic evaluation: domain + task format |
| `input-lm` | 1 (full rendered prompt) | Demo inputs and query input only; labels masked | **Label-free control:** domain text only |
| `loo` | \(k\) (each demo held out as query for the other \(k-1\)) | Held-out demo's answer tokens only | Task/format adaptation; matches eval scoring |
| `loo-aug` | \(k \times \text{aug\_orders}\) | Held-out demo's answer tokens under shuffled demo orders | Reduces order sensitivity and batch variance |
| `ctx-lm+loo` | \(1 + k\) | Weighted mean of `ctx-lm` and `loo` (per-sequence mean first) | Interaction between domain and task loss |

Comparing `loo` against `input-lm` decomposes where any gain comes from: if
`loo` beats `input-lm`, TTT is learning the shifted label mapping; if they
match, it is only acclimatising to the domain's text.

---

## Exact revert and trainable scopes

A test-time training benchmark fails silently if state leaks across instances:
if instance \(i+1\) sees weights altered by instance \(i\), accuracy becomes a
function of evaluation order.

Every adaptation runs inside `adapted(model, cfg.adapt, seed=...)`, which
restores the base model in a `finally:` block even on OOM, NaN, or exception.
Four scopes expose the same `parameters()`, `reset()`, `remove()`,
`delta_norm()`, and `base_norm()` interface:

=== "LoRA (`scope="lora"`, default)"

    Injects fresh `LoRALinear` wrappers onto target projections (default
    `q_proj`, `k_proj`, `v_proj`, `o_proj`, rank 8, \(\alpha = 16\)).
    `lora_B` is zero-initialised, so step 0 is **bit-identical** to the frozen
    model. Base weights are never written to, and reverting simply removes the
    wrappers. Adapter parameters stay `float32` even when the base model runs
    in `bfloat16`.

=== "Last-k layers (`scope="last-k"`)"

    Unfreezes the top `last_k_layers` decoder layers and saves a
    `ParameterSnapshot` clone before adapting. Reverting copies the saved
    tensors back in place. More expressive than LoRA, at the cost of holding
    a GPU copy of every adapted weight.

=== "Full fine-tune (`scope="full"`)"

    Snapshots and unfreezes all model parameters. Used for small-scale scope
    comparisons.

=== "None (`scope="none"`)"

    `NullAdapter` with zero trainable parameters, used by the frozen arms.

Every run verifies reversion with `RevertGuard` (`ttt/adapt/snapshot.py`):
`fast_fingerprint` checks `(sum, sum-of-squares, absmax)` in `float64` on
device after every instance, and `fingerprint` computes a byte-exact SHA-256
over every parameter and buffer.

---

## Compute accounting and the four arms

All four arms run through `ttt/arms.py` on the exact same `Instance` objects:

1. **`frozen`** — one KV-cached forward pass to rank candidate label words.
2. **`ttt`** — adapt inside `adapted()`, score with the same KV-cached path,
   revert.
3. **`frozen-more-demos`** — spend the extra compute on a longer prompt
   (`demos + extra_demos`, where `demos` is an exact prefix so the comparison
   remains paired).
4. **`frozen-sc`** — spend the extra compute on `sc_samples` sampled
   generations and majority-vote the parsed labels.

### Honest FLOP model

`ttt/cost.py` records analytic FLOPs, CUDA-synchronised wall-clock seconds,
token counts, and peak GPU memory separately for the adapt and answer phases:

- **Forward pass:** dense work \(2 P N\) plus quadratic attention
  \(4 L s^2 h\) per sequence, where \(P\) is base parameter count, \(L\) is
  layers, \(s\) is sequence length, and \(h\) is hidden size.
- **LoRA backward pass:** billed at **\(2\times\) forward** plus the adapter's
  own weight gradients (\(2 P_{\text{adapter}} N\)), not \(1\times\). Even
  though base weights are frozen, gradients must still backpropagate through
  every frozen layer to reach lower adapters.
- **Full / `last-k` backward pass:** billed at **\(3\times\) forward**
  (forward + input gradients + weight gradients).
- **Anchor and probe passes:** counted in `forward_tokens` (forward-only cost)
  rather than `backward_tokens`, so stabilisers are billed accurately.
- **KV-cached scoring:** `score_continuations()` encodes the prompt once and
  expands the KV cache across all candidate label words, so a 6-way task like
  `trec` does not pay \(6\times\) the prompt and inflate the frozen baseline's
  cost.

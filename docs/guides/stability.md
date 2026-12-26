# Stability and divergence guards

Adapting a pretrained language model on \(k\) demonstrations for a handful of
steps is a high-variance regime where standard fine-tuning heuristics fail
quietly. Every failure mode below is either already mitigated in
`ttt/adapt/trainer.py` or instrumented for the Phase 8 stability sweep.

## Three findings confirmed during Phase 4

### 1. A destroyed adapter does not produce a NaN

Cross-entropy saturates once logits become large: the loss plateaus rather than
overflowing to `NaN` or `Inf`. At `lr=1e9`, an adapter's effective weight
update can reach \(\sim 10^{11}\) while every printed loss stays finite.

**Mitigation:** `_update_is_runaway()` compares the Frobenius norm of the
effective weight update (`adapter.delta_norm()`) against the norm of the base
weights it is added to (`adapter.base_norm()`). Because the ratio is
scale-free, a single threshold (`--max-delta-ratio`, default `1.0`) applies
across model sizes and LoRA ranks. When triggered, `zero_adapter()` resets the
adapter to the identity map, the instance is answered by the frozen model, and
the record is flagged `diverged: true` with the exact reason.

### 2. Gradient clipping does not bound an Adam update

Clipping the gradient norm from unbounded down to `1e-6` (five orders of
magnitude) shrank the resulting AdamW step by only ~2×. Adam divides by the
running RMS of the gradient, so its per-parameter step stays near `lr` almost
regardless of clipping.

**Mitigation:** `--grad-clip` (default `1.0`) is kept to tame gradient spikes,
not as a defence against an excessive learning rate. Bounding the update itself
is the job of `--max-delta-ratio`.

### 3. Anchor KL must run the frozen pass first

When `--anchor-weight > 0`, `anchor_kl()` computes
\(\mathrm{KL}(p_{\text{frozen}} \,\|\, p_{\text{adapted}})\) over real
(non-padding) positions. Computing the frozen logits via `disabled_adapter`
temporarily zeros `lora_B` in place. Doing that *after* the adapted forward
pass mutates a tensor autograd still needs and raises a PyTorch version-counter
error.

**Mitigation:** `adapt_instance()` always computes `_frozen_logits()` before
the adapted forward pass and bills those tokens as forward-only
(`forward_tokens`), not `backward_tokens`.

---

## Seven failure modes tracked for Phase 8

| # | Failure mode | Mitigation / instrumentation |
| --- | --- | --- |
| 1 | Collapse past an LR / step threshold (accuracy drops below `frozen`) | `scripts/submit_matrix.sh stability` sweeps 6 LRs × 6 step counts |
| 2 | High-variance batch-of-one gradients on \(k\) demos | `--objective loo-aug` (`--aug-orders`), `--grad-clip`, model held in `eval()` (no dropout) |
| 3 | Context copying under `ctx-lm` (reciting the prompt instead of answering) | Compared against `loo` and `input-lm` in the `objectives` sweep |
| 4 | Optimizer state leakage across instances | Fresh `AdamW` per instance; verified by `tests/test_trainer.py` |
| 5 | Incomplete weight/buffer revert | `adapted()` `finally:` block + `RevertGuard` after every instance |
| 6 | Low-precision LoRA instability in `bfloat16` | Adapter parameters stay `float32` (`--param-dtype float32`) over a `bf16` base; losses reduced in `float32` |
| 7 | Label-word length bias under shifts | Default per-token mean log-prob (`--scoring mean`), with `--scoring sum` available as a check |

## Stabilisers available on the CLI

```bash
# KL anchor toward the frozen model (1 extra forward pass per step)
python -m ttt.run --arm ttt --anchor-weight 0.1 ...

# Hold out 4 demos as an early-stopping probe and restore the best step
python -m ttt.run --arm ttt --steps 16 --lr 3e-4 --probe-demos 4 ...

# Tighten or loosen the scale-free update norm guard
python -m ttt.run --arm ttt --max-delta-ratio 0.5 ...
```

# 03 · LoRA scope and the exact-revert guarantee

Per-instance test-time training requires that instance \(i+1\) see the exact
same base weights as instance \(i\). In `ttt/adapt/`, this is enforced by the
`adapted()` context manager, zero-initialised LoRA adapters (`B = 0`), and
SHA-256 weight fingerprinting.

## Adapt, verify revert, and trigger the divergence guard

```python
from ttt.adapt import adapted, fingerprint
from ttt.adapt.trainer import adapt_instance
from ttt.config import AdaptConfig
from ttt.data.build import build_synthetic_instances
from ttt.models import tiny_setup

model, tok = tiny_setup(seed=0)
for p in model.parameters():
    p.requires_grad_(False)

before_sha = fingerprint(model)
inst = build_synthetic_instances(
    n_instances=1, n_demos=6, n_labels=3, shift="symbol", seed=0
)[0]

# 1. Normal adaptation cycle
adapt_cfg = AdaptConfig(
    objective="loo", steps=6, lr=5e-3, scope="lora", lora_rank=4, max_delta_ratio=1e3
)
with adapted(model, adapt_cfg, seed=0) as adapter:
    desc = adapter.describe()
    print(
        "adapter:", desc["scope"],
        "sites:", desc["n_sites"],
        "trainable:", adapter.n_trainable(),
        "identity_at_step0:", adapter.is_identity,
    )
    res = adapt_instance(model, tok, inst, adapt_cfg, adapter)
    print(
        f"steps={res.steps_taken}  initial_loss={res.initial_loss:.4f}  "
        f"final_loss={res.final_loss:.4f}  delta_norm={res.final_delta_norm:.4f}"
    )
    print("diverged:", res.diverged)

after_sha = fingerprint(model)
print("before == after:", before_sha == after_sha, "sha256[:16]:", after_sha[:16])

# 2. Runaway learning rate caught by the scale-free divergence guard
bad_cfg = AdaptConfig(
    objective="loo", steps=4, lr=1e9, scope="lora", lora_rank=4, max_delta_ratio=1.0
)
with adapted(model, bad_cfg, seed=0) as adapter:
    bad_res = adapt_instance(model, tok, inst, bad_cfg, adapter)
    print("divergence guard triggered:", bad_res.diverged)
    print("reason:", bad_res.reason)
    print("delta_norm after fallback:", bad_res.final_delta_norm)
```

Output:

```text
adapter: lora sites: 8 trainable: 1792 identity_at_step0: True
steps=6  initial_loss=4.6316  final_loss=4.4897  delta_norm=1.4323
diverged: False
before == after: True sha256[:16]: e78bfd200b601f1b
divergence guard triggered: True
reason: adapter update reached 6.35e+10, over 1x the base weight norm (1.58) at step 0
delta_norm after fallback: 0.0
```

## What just happened

1. **Step 0 is bit-identical to frozen.** `identity_at_step0: True` confirms
   `lora_B == 0` across all 8 attention projection sites (`q/k/v/o_proj` across
   2 layers).
2. **Base weights never move.** After 6 AdamW steps (`delta_norm=1.4323`),
   exiting the `with adapted(...)` block removes the `LoRALinear` wrappers and
   leaves `fingerprint(model)` byte-identical (`e78bfd200b601f1b`).
3. **Divergence guard catches saturated blow-ups.** At `lr=1e9`, cross-entropy
   stays finite, yet the effective weight update hits `6.35e+10` against a base
   norm of `1.58`. `adapt_instance()` detects `delta > max_delta_ratio * base`,
   zeros the adapter back to `delta_norm = 0.0` (frozen fallback), and sets
   `diverged = True`.

## Trying other scopes

Swapping `scope="lora"` to `scope="last-k"` (with `last_k_layers=1`) or
`scope="full"` runs through the exact same `adapted()` block, backed by
`ParameterSnapshot.capture()` and `.restore()` instead of LoRA wrapper removal.

# Results

!!! warning "Phase 8 GPU sweep pending"
    No real `Qwen/Qwen2.5-0.5B-Instruct` sweep numbers are committed yet.
    Phases 0–7 are built and verified offline on CPU (**237 tests passing**),
    and the Phase 8 SLURM matrix (`scripts/submit_matrix.sh`) is ready to run.
    This page records what is verified today, the three stability findings
    already confirmed during Phase 4, and the exact tables the Phase 8 sweep
    will populate.

---

## Verified offline today (Phases 0–7)

| Verification | Result | Source |
| --- | --- | --- |
| Offline CPU test suite (`pytest`) | **237 passed, 0 failed** | `tests/` (10 modules) |
| Exact revert across 10 consecutive cycles + exception path | Byte-identical SHA-256 of every parameter & buffer | `tests/test_adapt_scope.py` |
| Zero gold-label leakage across all 5 objectives | Verified on token-level label tensors (`-100` mask) | `tests/test_objectives.py` |
| KV-cached vs naive continuation scoring | Exact agreement within float tolerance | `tests/test_evaluate.py` |
| Default LoRA footprint on `Qwen2.5-0.5B-Instruct` | 96 sites, 1.08M trainable params (0.22% of base) | `README.md`, `ttt/adapt/lora.py` |
| Offline 4-arm smoke run (`examples/offline_demo.py`) | `frozen` 1.00×, `ttt` 9.30× overhead, weights byte-identical | `examples/offline_demo.py` |

---

## Stability findings confirmed in Phase 4

Three failure modes were encountered and resolved while building and testing
the inner loop (`ttt/adapt/trainer.py`). Phase 9 will pair them with the full
`Qwen2.5` LR × steps heatmaps.

<div class="ag-verdict" markdown>

**1. A destroyed adapter does not produce a NaN.**
At `lr=1e9`, the effective LoRA weight update grew to \(\sim 10^{11}\) while
every cross-entropy loss printed by the loop stayed finite: cross-entropy
saturates once logits become large, plateauing instead of overflowing. An
`isfinite()` check alone reports a destroyed run as healthy. The fix is the
scale-free `max_delta_ratio` guard (`delta_norm / base_norm`), which triggers a
fallback to the frozen model and flags the instance as `diverged`.

</div>

**2. Gradient clipping does not bound an Adam update.**
Clipping the gradient norm from unbounded down to `1e-6` (five orders of
magnitude) shrank the resulting AdamW weight update by only ~2×. Because Adam
normalises by the gradient's own running magnitude, its step size is roughly
`lr` per parameter regardless of clipping. Clipping controls gradient spikes,
not an excessive learning rate — which is why the divergence guard monitors the
effective weight update directly.

**3. Anchor KL has an ordering constraint.**
Computing frozen-model logits for `anchor_kl` works by temporarily zeroing the
adapter in place (`disabled_adapter`). Doing that *after* the adapted forward
pass mutates a tensor autograd still needs and raises a PyTorch version-counter
error. The frozen forward pass must run before the adapted forward pass.

See the [Stability and divergence guards](guides/stability.md) guide for the
remaining failure modes instrumented for Phase 8.

---

## What Phase 8 will measure

`scripts/submit_matrix.sh` defines five sweeps on `Qwen/Qwen2.5-0.5B-Instruct`
(with `Qwen/Qwen2.5-1.5B-Instruct` planned as a scaling check):

| Suite | Grid | Question answered |
| --- | --- | --- |
| `main` | 4 arms × 4 ICL tasks (`sst2`, `agnews`, `trec`, `rte`) × 4 shifts (`none`, `symbol`, `permute`, `format`), 200 instances | Does TTT beat `frozen`, `frozen-more-demos`, and `frozen-sc` at equal FLOPs? |
| `objectives` | 5 objectives (`ctx-lm`, `input-lm`, `loo`, `loo-aug`, `ctx-lm+loo`) × 2 tasks × 2 shifts | Does TTT learn the task format (`loo`) or only the domain text (`input-lm`)? |
| `stability` | 6 learning rates (`1e-5` to `3e-3`) × 6 step counts (`1` to `32`) on `sst2`/`symbol` | Where is the collapse boundary where accuracy drops below `frozen`? |
| `scope` | LoRA ranks `{1, 4, 8, 16, 32}`, `last-k` (top 2 layers), `anchor_weight` `{0.1, 1.0}`, `probe_demos=4` | How do adapter capacity and stabilisers shift the accuracy–FLOPs trade-off? |
| `bbh` | 6 BIG-Bench Hard tasks × (`frozen`, `ttt`), 150 instances, `--shift none` | Does TTT help on natural distribution shift without synthetic transforms? |

Phase 9 will populate this page with accuracy-vs-shift curves, accuracy-vs-TFLOP
Pareto plots, and the LR × steps stability heatmap from the completed JSONL
summaries.

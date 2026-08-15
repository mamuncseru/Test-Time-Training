# test_time_training

**Adapt to the test instance, answer, revert.**

For every test instance this system builds a self-supervised objective out of
the context the model was already given, takes a few gradient steps on it,
produces an answer, and then restores the frozen weights exactly. It is
benchmarked against the same model held frozen, on a distribution-shift suite,
and reported as **accuracy gain against compute cost**.

The query's gold label is never used by the inner loop.

```
        ┌──────────────── one test instance ────────────────┐
        │  k demonstrations (shifted)   +   query           │
        └───────────────────────────────────────────────────┘
                   │                              │
     ┌─────────────┴───────────┐                  │
     │  build objective        │                  │
     │  (ctx-lm / loo / …)     │                  │
     └─────────────┬───────────┘                  │
                   ▼                              ▼
          N gradient steps  ──────────▶  answer  ──────▶  revert
          (LoRA, fresh per instance)                     (exact)
```

Project #10 in the **my_ten_agentic_ai** series. See [ROADMAP.md](ROADMAP.md)
for the design, the phase plan, and the stability failures being tracked.

## Status

Phase 2 complete — config, data layer, model layer, and the revert guarantee.

**Reverting is exact, and tested.** A fresh LoRA adapter has `B = 0`, so step 0
is bit-identical to the frozen model; adaptation only ever writes to modules
that did not exist a moment earlier; and removing them is the whole of the
undo. `tests/test_adapt_scope.py` asserts a full adapt→train→answer→revert cycle
leaves a byte-identical SHA-256 of every parameter and buffer — including after
ten consecutive cycles, and including when the instance raises mid-adaptation.
On `Qwen2.5-0.5B-Instruct` the default adapter is 96 sites and 1.08M trainable
parameters, 0.22% of the model.

**Tasks available** (14, all cached to `data/` by `materialise()`):

| Suite | Tasks | Shift |
| --- | --- | --- |
| ICL classification | `sst2`, `agnews`, `trec`, `rte` | controlled: `none` / `symbol` / `permute` / `format` |
| BIG-Bench Hard | 10 configs, e.g. `bbh_navigate`, `bbh_snarks`, `bbh_logical_deduction_five_objects` | natural — use `none` |
| Synthetic | `synth2`, `synth3`, `synth4` | any; needs no network |

## Setup

```bash
python3.11 -m venv .venv
.venv/bin/pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest
```

The test suite is CPU-only and needs no network — it uses tiny random-init
models and synthetic tasks. Real runs go to the SLURM `gpu` partition.

## Cluster notes

Compute nodes have **no outbound network**, so models and datasets must be
fetched from the login node first (`scripts/prefetch.py`, Phase 7) and jobs run
with `HF_HUB_OFFLINE=1`. `/tmp` is node-local; everything lives under `/home`.
Only `nedc_012` (4× A40) has native bfloat16 — `ttt/env.py` refuses to
silently downgrade precision anywhere else, because that difference has real
consequences for adapter stability.

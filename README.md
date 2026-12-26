# Test-Time Training

[![Docs](https://img.shields.io/badge/docs-mamuncseru.github.io-dc2626)](https://mamuncseru.github.io/Test-Time-Training/)
![Status](https://img.shields.io/badge/status-work%20in%20progress-f59e0b)
![Python](https://img.shields.io/badge/python-3.10%2B-3776ab)

**Adapt to the test instance, answer, revert.** For every test instance this
system builds a self-supervised objective out of the context the model was
already given, takes a few gradient steps on a fresh per-instance adapter,
produces an answer, and restores the frozen weights byte-for-byte. It is
benchmarked against the same model held frozen — and against compute-matched
frozen alternatives — on a distribution-shift suite, and reported as **accuracy
gain against compute cost**.

📖 **Documentation:** <https://mamuncseru.github.io/Test-Time-Training/>

## The question

> When the information needed to close a distribution-shift gap is already in
> the test-time context, does taking a few gradient steps on that context beat
> leaving the model frozen — and does it beat spending the same FLOPs on a
> longer prompt or self-consistency?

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

## Headline results

**Pending GPU sweep (Phase 8).** The entire pipeline — data layer, controlled
and natural shifts, LoRA and snapshot scopes, five self-supervised objectives,
the inner loop with divergence guards, KV-cached scoring, FLOP/memory
accounting, all four arms, and the resumable SLURM harness — is built and
verified offline on CPU (**237 tests passing**). No real `Qwen2.5-0.5B-Instruct`
sweep numbers are committed yet.

What is already verified and measured:

| Check | Verified value |
| --- | --- |
| Offline CPU test suite (`pytest`) | **237 passed** (tiny random-init Qwen2 + synthetic tasks) |
| Exact revert after 10 cycles + exception path | Byte-identical SHA-256 of every parameter and buffer |
| Default LoRA footprint on `Qwen2.5-0.5B-Instruct` | 96 sites, 1.08M trainable params (0.22% of the model) |
| Tasks implemented (cached by `scripts/prefetch.py`) | 17 (4 ICL + 10 BIG-Bench Hard + 3 synthetic) |

See [Results](https://mamuncseru.github.io/Test-Time-Training/results/) for what
the Phase 8 sweep will measure and the three stability findings already
confirmed during Phase 4.

## Quick start

```bash
git clone https://github.com/mamuncseru/Test-Time-Training.git
cd Test-Time-Training
python3.11 -m venv .venv
.venv/bin/pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
.venv/bin/pip install -r requirements.txt

.venv/bin/python -m pytest                    # 237 tests, CPU only, no network
.venv/bin/python examples/offline_demo.py     # all 4 arms on a tiny Qwen2
.venv/bin/python -m ttt.run --task synth3 --shift permute --n-demos 4 --show-prompt
```

## How the comparison is kept honest

| Contract | Enforced by |
| --- | --- |
| **No label leakage:** the query's gold label never enters any adaptation loss tensor | `tests/test_objectives.py` checks every objective |
| **Exact revert:** step 0 is bit-identical to frozen (`B = 0`); every cycle restores a byte-identical SHA-256 even on exceptions | `adapted()` context manager + `RevertGuard` + `tests/test_adapt_scope.py` |
| **Paired data:** instance `i` is a deterministic function of `(seed, i)` alone, so all four arms read byte-identical prompts | `ttt/data/build.py` (`demos` is a prefix of `frozen-more-demos`) |
| **Honest compute:** KV-cached scoring avoids inflating the frozen denominator; LoRA backward is billed at ~2× forward (input grads through frozen layers), not 1× | `ttt/cost.py` + `tests/test_cost_arms.py` |
| **No silent precision downgrade:** native `bfloat16` requires Ampere (`sm_80+`), checked via compute capability rather than `is_bf16_supported()` | `ttt/env.py` + `tests/test_environment.py` |

## Tasks available

All 17 tasks are cached to `data/` as JSONL by `scripts/prefetch.py` (or
`materialise()`):

| Suite | Tasks | Shift |
| --- | --- | --- |
| ICL classification | `sst2`, `agnews`, `trec`, `rte` | controlled: `none` / `symbol` / `permute` / `format` |
| BIG-Bench Hard | 10 configs, e.g. `bbh_navigate`, `bbh_snarks`, `bbh_logical_deduction_five_objects` | natural — use `none` |
| Synthetic | `synth2`, `synth3`, `synth4` | any; needs no network |

## Status

| Phase | State |
| --- | --- |
| 0–2: scaffold, data & shifts, model layer and exact revert | ✅ Done |
| 3–4: five adaptation objectives, inner loop, anchoring, divergence guard | ✅ Done |
| 5–7: KV-cached scoring, FLOP accounting, 4 arms, resumable CLI & SLURM harness | ✅ Done |
| 8: real GPU sweeps on `Qwen2.5-0.5B-Instruct` / `1.5B` | ⏳ Not started |
| 9: final report, Pareto figures, stability heatmaps | ⏳ Not started |

Project #10 in the **my_ten_agentic_ai** series. The full design, phase plan,
and tracked stability failure modes are in [ROADMAP.md](ROADMAP.md).

## Layout

```
ttt/
  config.py      frozen Config dataclasses + flat CLI parser
  env.py         device, native bf16 capability check, HF cache helpers
  rng.py         deterministic per-instance RNGs
  data/          Instance/Demo schema, 4 shift transforms, 17 task loaders, renderer
  models/        base model loader (eval + frozen), tiny random-init Qwen2 + CharTokenizer
  adapt/         in-repo LoRA, snapshot scopes, RevertGuard, 5 objectives, inner loop
  evaluate.py    KV-cached label-word ranking and self-consistency voting
  cost.py        analytic FLOPs (dense + attention), CUDA-synced timer, peak memory
  arms.py        frozen, ttt, frozen-more-demos, frozen-sc behind one interface
  experiment.py  resumable JSONL runner with per-instance RevertGuard
  run.py         CLI entry point (`python -m ttt.run`)
scripts/         prefetch.py (login node), slurm_run.sh, submit_matrix.sh
examples/        offline_demo.py (all 4 arms on CPU in seconds)
tests/           237 CPU-only tests across 10 test modules
docs/            this project's documentation site
```

## Documentation site

```bash
pip install -r requirements-docs.txt
mkdocs serve
```

It deploys to GitHub Pages automatically on every push to `main`.

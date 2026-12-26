# Getting Started

This page takes you from a fresh clone to running the test suite, inspecting
shifted prompts, and executing all four compute-matched arms locally. Nothing
here needs a GPU or a network connection.

!!! warning "Work in progress"
    Phases 0–7 (data layer, shifts, LoRA and snapshot scopes, five adaptation
    objectives, inner loop, KV-cached scoring, FLOP accounting, and the
    resumable CLI / SLURM harness) are complete and verified by 237 CPU tests.
    The real GPU sweeps on `Qwen/Qwen2.5-0.5B-Instruct` (Phase 8) and the final
    report (Phase 9) have not run yet. See the [roadmap](roadmap.md).

---

## Requirements

- **Python 3.10 or later** (developed and tested on Python 3.11).
- `torch==2.5.1`, `transformers==4.57.3`, `datasets==3.6.0`, `accelerate==1.14.0`,
  `numpy<2`, `matplotlib`, and `pytest`.
- A GPU is only needed for real `Qwen2.5` runs. Everything in this guide runs
  on CPU using the built-in tiny random-init Qwen2 (`--base-model tiny`) and
  synthetic tasks (`synth2`, `synth3`, `synth4`).

## Install

```bash
git clone https://github.com/mamuncseru/Test-Time-Training.git
cd Test-Time-Training

python3.11 -m venv .venv
source .venv/bin/activate
# For CUDA 12.1 GPUs, install torch from the CUDA index first:
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

!!! note "NumPy pin"
    `requirements.txt` pins `numpy<2` to match PyTorch 2.5 builds compiled
    against NumPy 1.x.

Run commands from the repository root so `ttt` is directly importable (or
invoke via `python -m ttt.run`).

---

## Step 1: Run the test suite

```bash
python -m pytest
```

You should see **237 passed** across 10 test modules. Two test suites enforce
the project's core invariants:

- `tests/test_adapt_scope.py` runs real forward, backward, and optimiser steps
  through `adapted()` and asserts a byte-identical SHA-256 of every parameter
  and buffer afterwards — across 10 consecutive cycles and when an exception is
  raised mid-adaptation.
- `tests/test_objectives.py` checks exact token-level loss masking for all five
  objectives and asserts that the query's gold label never appears in any label
  tensor.

## Step 2: Inspect a shifted prompt

Before running any model, inspect what the model will actually read with
`--show-prompt`:

```bash
python -m ttt.run --task synth3 --shift permute --n-demos 4 --show-prompt
```

Output:

```text
task=synth3 shift=permute labels=('c0', 'c1', 'c2')
label words: {'c0': 'beta', 'c1': 'gamma', 'c2': 'alpha'}
------------------------------------------------------------------------
Classify each item.

Item: this spindle every trestle
Class: alpha

Item: another plinth this mistral
Class: gamma

Item: each brack that brack
Class: beta

Item: the thrum a brack
Class: beta

Item: every mistral a sallow
Class:
------------------------------------------------------------------------
choices: [' beta', ' gamma', ' alpha']
gold:    ' gamma'
```

Notice that the query block stops right after `Class:` with no trailing space,
and each candidate continuation supplies the leading space (`' beta'`,
`' gamma'`, `' alpha'`). That keeps training and evaluation boundaries identical.

## Step 3: Run all four arms offline

```bash
python examples/offline_demo.py
```

This builds a tiny random-init Qwen2 (2 layers, hidden size 32) and runs all
four arms (`frozen`, `ttt`, `frozen-more-demos`, `frozen-sc`) over 12 `synth3`
instances under the `symbol` shift, then verifies the base weights with
`fingerprint()`:

```text
arm                     acc  TFLOP/inst  overhead   s/inst
----------------------------------------------------------
frozen                0.417    0.000041     1.00x    0.054
ttt                   0.250    0.000381     9.30x    0.845
frozen-more-demos     0.417    0.000109     1.00x    0.017
frozen-sc             0.417    0.000088     1.00x    0.418

frozen weights byte-identical after 4 arms x 12 instances: True
(accuracies are noise -- the model is randomly initialised)
```

## Step 4: Dry-run a real configuration

To inspect the resolved JSON config and the deterministic `run_id` directory
name without loading a model:

```bash
python -m ttt.run --task sst2 --shift symbol --arm ttt \
  --objective loo --steps 8 --lr 1e-4 --dry-run
```

---

## What next

- Follow the full pipeline from prefetch to SLURM sweeps in the
  [End-to-End Guide](end-to-end.md).
- Work through the CPU-only [Tutorials](tutorials/index.md) to see shifts,
  masking, revert hashes, and compute accounting in code.
- Read [Concepts](concepts.md) for the experimental design, objectives, and
  FLOP model.

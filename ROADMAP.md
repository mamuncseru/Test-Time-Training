# Roadmap — test_time_training

Project in the **my_ten_agentic_ai** series: **test-time training (TTT)** on a
small open-weights model.

For each test instance the model builds a *self-supervised objective out of the
context it was already given*, takes a handful of gradient steps on it, answers,
and then **reverts to exactly the frozen weights**. We benchmark that against
the frozen model on a distribution-shift suite and report **accuracy gain
against compute cost** — not just "does it help" but "does it help more than
spending the same FLOPs on the frozen model."

One commit per phase; every phase leaves the repo working and tested. Every
phase is verifiable **offline on CPU** (tiny random-init models, synthetic
tasks). Real runs go to the SLURM `gpu` partition (A40, `nedc_012`).

---

## The claim under test

TTT only makes sense when **the information needed to close the gap is already
in the test-time context, but the frozen model fails to use it.** So the
benchmark is built to make that literally true and measurable, rather than
hoping it holds.

Each instance is `k` demonstrations + a query, drawn from a *shifted*
distribution. The frozen model does ordinary in-context learning. The TTT model
gets the same prompt, plus `N` gradient steps on objectives derived from those
same demonstrations — **the query's gold label is never touched** — then answers
and reverts.

## Distribution shift, with a knob

A controlled shift lets us dial the frozen model's failure up and down, which is
what turns "TTT helped" into a curve instead of an anecdote. Applied to standard
ICL classification tasks (SST-2, AG News, TREC, RTE):

| Shift | Label words become | What breaks for the frozen model |
| --- | --- | --- |
| `none` | `positive` / `negative` | nothing — control arm, TTT should not *hurt* |
| `symbol` | `foo` / `bar` | the mapping exists **only** in the demos |
| `permute` | labels cyclically swapped | the model's priors are actively **wrong** |
| `format` | unusual delimiters/instructions | surface form is off-distribution |

Plus a **natural** shift suite — a BIG-Bench Hard subset (already in the shared
HF cache) — with no transform applied, so the headline number does not rest
entirely on a synthetic manipulation.

## Adaptation objectives (Phase 3 ablates all of them)

All are computed from the demos and the query *input*; none sees the gold label.

| Objective | Sequence built | What it isolates |
| --- | --- | --- |
| `ctx-lm` | causal-LM loss over the whole rendered prompt | pure dynamic evaluation — domain adaptation only |
| `loo` | leave-one-out: demo `i` is the target, the other `k-1` are its context, loss on demo `i`'s answer tokens only | task/format adaptation; matches the eval objective exactly |
| `loo-aug` | `loo` under several demo orderings / subsamples | order sensitivity, larger effective batch |
| `input-lm` | LM loss restricted to demo *inputs*; label words masked out | label-free control: is the gain domain or task? |
| `ctx-lm+loo` | weighted sum | interaction |

`ctx-lm`/`input-lm` versus `loo` is the experiment that says whether TTT is
learning *the domain* or *the task format*. That distinction is the point of the
objective write-up in Phase 9.

## Reverting, and why it is a correctness problem

Default trainable scope is **LoRA** on the attention projections, freshly
initialised per instance (`B = 0`, so step 0 is *bit-identical* to frozen) and
discarded afterwards. Reverting is therefore exact by construction, and Phase 2
proves it with a state-dict hash taken before and after a full adapt→answer
cycle. A full-finetune scope (last-`k` layers + parameter snapshot) exists for
comparison.

Leakage across instances is the failure this guards against: a run whose
accuracy depends on *evaluation order* is not measuring what it claims to.

## Compute cost, honestly

Per instance we record wall-clock, peak GPU memory, tokens processed, and an
analytic FLOP estimate for the adapt phase and the answer phase separately. TTT
is then plotted against **compute-matched frozen baselines** given the same
extra budget:

- `frozen` — one forward, the reference point
- `frozen-more-demos` — spend the budget on a longer prompt
- `frozen-sc` — spend it on self-consistency / majority vote

If TTT does not beat those at equal FLOPs, the honest conclusion is that it
doesn't pay, and the report will say so.

## Base models

`Qwen/Qwen2.5-0.5B-Instruct` (headline) and `Qwen/Qwen2.5-1.5B-Instruct`
(scaling check) — both already in the shared cache. `gpt2` for cheap sweeps. A
tiny random-init Qwen2 config backs the test suite so nothing offline needs a
download.

---

## Phases

- [x] **Phase 0 — scaffold.** Package layout, config dataclasses + CLI parsing,
      `.gitignore`, pytest config, environment smoke tests (torch imports, CUDA
      presence reported not required, HF cache reachable).
- [x] **Phase 1 — data layer.** `Instance`/`Demo` schema, prompt rendering,
      shift transforms (`none`/`symbol`/`permute`/`format`), synthetic tasks for
      offline tests, real loaders for the ICL suite and the BBH subset,
      deterministic per-instance demo sampling.
- [x] **Phase 2 — model layer and exact revert.** Model/tokenizer building,
      minimal in-repo LoRA (inject, train, remove), snapshot/restore for the
      full-finetune scope, and the state-hash test that proves a full cycle is a
      no-op on the base weights.
- [x] **Phase 3 — adaptation objectives.** `ctx-lm`, `loo`, `loo-aug`, `input-lm`
      and the weighted sum, each turning an `Instance` into a batch of
      `(input_ids, labels)` with correct loss masking. Tests assert the gold
      label is never in any label tensor.
- [x] **Phase 4 — the inner loop.** Per-instance trainer: fresh optimizer, LR
      schedule, gradient clipping, anchor regularisation toward the frozen
      model, optional probe-demo early stopping, and guaranteed revert on both
      success and exception paths.
- [x] **Phase 5 — evaluation.** Constrained label scoring (sum / length-mean),
      free-form generation scoring for BBH, and the frozen-vs-adapted comparison
      on a single instance.
- [x] **Phase 6 — compute accounting.** Wall-clock, peak memory, token counts,
      analytic FLOPs per phase, and the compute-matched frozen baselines
      (`frozen-more-demos`, `frozen-sc`).
- [ ] **Phase 7 — experiment harness.** Arm × task × shift sweep, per-instance
      JSONL records, resumable runs, CLI (`python -m ttt.run`), SLURM submission
      scripts, prefetch script for the login node.
- [ ] **Phase 8 — real runs.** Prefetch, then the A40 sweep: objectives ×
      steps × LR × rank × shift level, plus the stability grid that finds where
      adaptation collapses.
- [ ] **Phase 9 — report and docs.** Tables and figures (accuracy vs shift,
      accuracy vs FLOPs Pareto, stability heatmaps), `docs/adaptation-objective.md`,
      and `docs/stability.md` — the failure modes, what caused them, and what
      fixed them.

## Stability issues

Listed up front so the instrumentation exists before the failures do. Items
marked **confirmed** were hit during development and are already handled;
Phase 9 writes them up properly with the numbers from the real runs.

> **Confirmed (Phase 4) — a destroyed adapter does not produce a NaN.**
> At `lr=1e9` the effective weight update grew to ~1e11 while *every loss the
> loop printed stayed finite*: cross-entropy saturates once the logits are
> large, so it plateaus rather than overflowing. An `isfinite()` check alone
> reports this run as healthy. The fix is `max_delta_ratio`, which measures the
> update against the Frobenius norm of the weights it is added to — scale-free,
> so one threshold covers every model size and LoRA rank. On divergence the
> adapter is reset to the identity and the instance is answered by the frozen
> model, flagged rather than silently dropped.

> **Confirmed (Phase 4) — gradient clipping does not bound an Adam update.**
> Clipping the gradient norm from unbounded to `1e-6`, five orders of
> magnitude, shrank the resulting weight update by roughly 2×. Adam normalises
> by the gradient's own running magnitude, so its step is about `lr` per
> parameter almost regardless of clipping. Clipping controls gradient *spikes*;
> it is not a defence against a learning rate that is too large, which is
> precisely why the divergence guard watches the update instead.

> **Confirmed (Phase 4) — the anchor term has an ordering constraint.**
> Computing the frozen-model logits works by zeroing the adapter in place. Done
> *after* the adapted forward pass, that mutates a tensor autograd still needs
> and torch raises a version-counter error. The frozen forward has to come
> first.

1. **Collapse past a LR/step threshold** — accuracy falls *below* frozen. The
   LR × steps heatmap is the deliverable.
2. **Batch-of-one gradients** — `k` LOO sequences is a tiny, high-variance
   batch; augmentation and clipping are the mitigations under test.
3. **Context copying** — after `ctx-lm` adaptation the model starts reciting the
   prompt instead of answering. Classic dynamic-evaluation failure.
4. **Optimizer state leakage** — reusing Adam moments across instances makes
   results order-dependent. Fresh optimizer per instance, and a test for it.
5. **Incomplete revert** — buffers, RNG state, or dropout masks surviving the
   cycle. Caught by the Phase 2 hash test, and by shuffling evaluation order.
6. **Precision** — LoRA parameters in bf16 with a high LR go NaN; fp32 adapter
   params over a bf16 base is the fix.
7. **Label-word length bias** — sum vs length-normalised scoring changes which
   arm wins if the shifted label words tokenize to different lengths.

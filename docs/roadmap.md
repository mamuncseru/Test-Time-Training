# Roadmap

The project is built one phase per commit, with every phase verified offline on
CPU before moving on. The full living plan and stability checklist live in
[`ROADMAP.md`](https://github.com/mamuncseru/Test-Time-Training/blob/main/ROADMAP.md)
in the repository.

| Phase | Scope | Status |
| --- | --- | --- |
| 0 | Package layout, frozen `Config` dataclasses, CLI parser, environment checks | ✅ Done |
| 1 | `Instance`/`Example` schema, prompt rendering, 4 shift transforms, 17 task loaders | ✅ Done |
| 2 | Base model loader, in-repo LoRA, snapshot scopes, SHA-256 revert tests | ✅ Done |
| 3 | Five self-supervised objectives (`ctx-lm`, `input-lm`, `loo`, `loo-aug`, `ctx-lm+loo`) and exact loss masking | ✅ Done |
| 4 | Per-instance inner loop, AdamW, LR schedules, anchor KL, probe early stopping, `max_delta_ratio` divergence guard | ✅ Done |
| 5 | KV-cached label-word ranking, self-consistency voting, `Prediction` records | ✅ Done |
| 6 | Analytic FLOPs (dense + attention), CUDA-synced timer, peak memory, all 4 compute-matched arms | ✅ Done |
| 7 | Resumable JSONL harness, `python -m ttt.run` CLI, `scripts/prefetch.py`, SLURM submission matrix | ✅ Done |
| 8 | Real GPU sweeps on `Qwen/Qwen2.5-0.5B-Instruct` (and `1.5B` scaling check) | ⏳ Not started |
| 9 | Report tables, accuracy-vs-FLOPs Pareto plots, LR × steps stability heatmaps | ⏳ Not started |

## Engineering catches already resolved

- **Emulated `bfloat16` on pre-Ampere GPUs (`ttt/env.py`).**
  `torch.cuda.is_bf16_supported()` returns `True` on Maxwell (`sm_52`) and
  Pascal (`sm_61`, Tesla P40) cards because it counts software emulation as
  support. `supports_bfloat16()` now checks compute capability (`major >= 8`,
  Ampere or newer) directly and refuses silent downgrades, with regression
  tests in `tests/test_environment.py`.
- **Saturated cross-entropy hides adapter blow-up (Phase 4).**
  Replaced naive `isfinite()`-only checking with the scale-free
  `max_delta_ratio` guard (`delta_norm / base_norm`), falling back to the
  frozen model loudly on divergence.
- **Resumable JSONL newline safety (Phase 7).**
  A job killed mid-write can leave a truncated final line without a newline.
  `_ensure_newline_terminated()` closes any partial trailing record before
  appending on resume so the next instance is never glued onto a corrupt line.

## Next milestones

1. Prefetch `Qwen/Qwen2.5-0.5B-Instruct` and all 17 tasks on the login node
   with `scripts/prefetch.py` and verify offline loading on a compute node.
2. Run the five Phase 8 suites (`main`, `objectives`, `stability`, `scope`,
   `bbh`) via `scripts/submit_matrix.sh`.
3. Generate the Phase 9 analysis: accuracy-vs-shift tables, FLOPs Pareto
   frontiers, objective decomposition (`loo` vs `input-lm`), and the LR × steps
   stability heatmap.

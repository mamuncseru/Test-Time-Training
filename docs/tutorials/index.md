# Tutorials

Four hands-on walkthroughs following the pipeline from data to evaluation.
Every tutorial runs offline on a laptop CPU using the built-in synthetic tasks
(`synth3`) and tiny random-init Qwen2 (`tiny_setup()`), with no GPU and no
network required.

| # | Tutorial | You will learn | Time |
| --- | --- | --- | --- |
| 01 | [Distribution shifts and prompts](shifts-and-prompts.md) | Canonical vs. surface labels, the four shift transforms, and prompt continuation boundaries | 10 min |
| 02 | [Adaptation objectives and loss masking](objectives-and-masking.md) | Building `TrainingSequence` batches for all five objectives and verifying `-100` masks | 15 min |
| 03 | [LoRA scope and the exact-revert guarantee](revert-guarantee.md) | Running `adapted()` + `adapt_instance()`, SHA-256 weight verification, and the divergence guard | 15 min |
| 04 | [Running all four compute-matched arms](compute-matched-arms.md) | Executing `frozen`, `ttt`, `frozen-more-demos`, and `frozen-sc` and reading FLOP records | 15 min |

Run all snippets from the repository root using your project environment
(e.g. `.venv/bin/python`).

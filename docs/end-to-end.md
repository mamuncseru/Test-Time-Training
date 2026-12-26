# End-to-End Guide

Every experiment runs through one entry point (`python -m ttt.run`) and writes
a self-contained directory under `results/<run_id>/`. Because compute nodes
have no outbound network, data and weights are fetched first on a machine with
internet access, and every run appends per-instance JSONL records so it can be
resumed safely after a queue eviction.

```mermaid
flowchart LR
  A["scripts/prefetch.py<br/>Cache 17 tasks + HF model"] --> B["ttt.run --show-prompt<br/>Verify shift & prompt"]
  B --> C["ttt.run --arm frozen<br/>Reference baseline"]
  B --> D["ttt.run --arm ttt<br/>Adapt -> answer -> revert"]
  B --> E["ttt.run --arm frozen-more-demos<br/>Compute-matched longer prompt"]
  B --> F["ttt.run --arm frozen-sc<br/>Compute-matched majority vote"]
  C & D & E & F --> G["results/&lt;run_id&gt;/<br/>config, env, instances.jsonl, summary.json"]
```

| Stage | Command / Script | Output | Needs |
| --- | --- | --- | --- |
| Offline verification | `python -m pytest` | 237 passing tests | CPU, ~1 min |
| Offline 4-arm demo | `python examples/offline_demo.py` | Console table + SHA-256 check | CPU, ~40 s |
| Prefetch tasks & weights | `python scripts/prefetch.py` | `data/<task>/*.jsonl`, `~/.cache/huggingface` | Network (login node) |
| Single run (any arm) | `python -m ttt.run --task ... --arm ...` | `results/<run_id>/` | GPU for `Qwen2.5`, CPU for `tiny` |
| Full Phase 8 matrix | `scripts/submit_matrix.sh <suite>` | SLURM jobs + `results/<run_id>/` | SLURM GPU cluster |

---

## 1. Prefetch datasets and base model

On a login node (or any machine with network access):

```bash
python scripts/prefetch.py --base-model Qwen/Qwen2.5-0.5B-Instruct
```

This materialises all 17 tasks (4 ICL classification datasets, 10 BIG-Bench
Hard configs, and 3 synthetic tasks) as JSONL files under `data/<task>/`, and
downloads the Hugging Face tokenizer and model weights into the shared cache
(`~/.cache/huggingface`). You can also prefetch a subset:

```bash
python scripts/prefetch.py --tasks sst2 agnews --base-model gpt2
```

At run time, `ttt/data/sources.py` reads the local JSONL files directly and
never imports `datasets`.

## 2. Check the prompt and resolved config

Before launching a GPU job, verify the exact prompt surface and the resolved
run directory:

```bash
python -m ttt.run --task sst2 --shift symbol --n-demos 16 --show-prompt
python -m ttt.run --task sst2 --shift symbol --arm ttt \
  --objective loo --steps 8 --lr 1e-4 --dry-run
```

`Config.run_id` hashes every field of `Config` into an 8-character suffix
(e.g. `sst2_symbol_ttt_loo-s8_<hash>`), so two runs that differ only in
`lora_rank` or `lr` cannot accidentally write into the same directory.

## 3. Run the four arms on a task and shift

All four arms share the same `(task, shift, seed, n_instances)` draw so every
instance is paired:

```bash
COMMON="--task sst2 --shift symbol --n-instances 200 --n-demos 16 --max-length 2048"

# 1. Reference frozen baseline
python -m ttt.run $COMMON --arm frozen

# 2. Test-time training (LoRA rank 8, leave-one-out objective)
python -m ttt.run $COMMON --arm ttt --objective loo --steps 8 --lr 1e-4

# 3. Compute-matched baseline: spend the budget on more demos
python -m ttt.run $COMMON --arm frozen-more-demos --more-demos 32

# 4. Compute-matched baseline: spend the budget on self-consistency voting
python -m ttt.run $COMMON --arm frozen-sc --sc-samples 8
```

To test the exact same commands on CPU with no model download, add
`--base-model tiny --task synth3 --n-instances 12 --n-demos 6 --more-demos 12`.

## 4. What each run directory contains

Every run writes four files to `results/<run_id>/`:

| File | Contents |
| --- | --- |
| `config.json` | Full serialised `Config` (`data`, `model`, `adapt`, `eval`, `arm`, `tag`) |
| `environment.json` | Hostname, Python/PyTorch versions, GPU name, compute capability, `bf16` flag, `HF_HUB_OFFLINE`, model summary |
| `instances.jsonl` | One JSON line per instance: prediction, scores, margin, phase-split FLOPs/seconds, adaptation trace (step losses, grad norms, delta norms, `diverged`) |
| `summary.json` | Aggregated accuracy, divergence count, mean margin, cost summary (TFLOP/inst, overhead ratio, peak memory), and adaptation stats |

Runs are **resumable by default**. Restarting the exact same command skips
indices already recorded in `instances.jsonl` (safely closing any truncated
final line left by a killed job) and recomputes `summary.json` over all
completed records. Pass `--no-resume` to start over.

By default, `RevertGuard` runs a fast on-device statistics fingerprint after
every instance (`--check-revert fast`). You can switch to byte-exact SHA-256
after every instance (`--check-revert full`) or disable it (`--check-revert none`).

## 5. Submit the Phase 8 sweep on SLURM

`scripts/submit_matrix.sh` submits five pre-defined suites via
`scripts/slurm_run.sh`:

```bash
scripts/submit_matrix.sh main        # 4 arms x 4 ICL tasks x 4 shifts (64 jobs)
scripts/submit_matrix.sh objectives  # 5 objectives x 2 tasks x 2 shifts (20 jobs)
scripts/submit_matrix.sh stability   # 6 LRs x 6 step counts on sst2/symbol (36 jobs)
scripts/submit_matrix.sh scope       # LoRA ranks, last-k, anchor KL, probe demos (9 jobs)
scripts/submit_matrix.sh bbh         # 6 BIG-Bench Hard tasks x (frozen, ttt) (12 jobs)
```

See the [SLURM cluster guide](guides/cluster.md) for node selection, precision
rules (`bfloat16` vs `float32`), and offline cache setup.

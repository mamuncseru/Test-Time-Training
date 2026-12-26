# Running on a SLURM cluster

The scripts under `scripts/` were written for an academic SLURM cluster where
**compute nodes have no outbound network** and only a subset of GPUs support
native `bfloat16`. Adapt the partition, node list, and GRES flags for your own
cluster.

## Three cluster constraints encoded in `scripts/slurm_run.sh`

1. **No outbound network on compute nodes.** `slurm_run.sh` exports
   `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` so missing caches fail
   immediately rather than hanging on retries. Always run `scripts/prefetch.py`
   on the login node first:

   ```bash
   .venv/bin/python scripts/prefetch.py --base-model Qwen/Qwen2.5-0.5B-Instruct
   ```

   Task JSONL files are cached under `data/` inside the repo; model weights
   land in the shared `~/.cache/huggingface` on `/home`.

2. **Node-local `/tmp`.** Everything a job reads or writes lives under `/home`
   so every node sees the same files.

3. **SLURM script spooling.** `sbatch` copies `slurm_run.sh` into a spool
   directory before running it, so `BASH_SOURCE` does not point at the repo.
   `slurm_run.sh` uses `SLURM_SUBMIT_DIR` when set.

## Native `bfloat16` vs. `float32`

`ttt/env.py` checks CUDA compute capability directly (`major >= 8`, Ampere or
newer) rather than `torch.cuda.is_bf16_supported()`, because PyTorch reports
software-emulated `bfloat16` as supported on Maxwell (`sm_52`) and Pascal
(`sm_61`, Tesla P40) GPUs.

- On Ampere or newer GPUs (e.g. A40, `sm_86`): `--dtype auto` selects
  `bfloat16` for the base model while keeping LoRA parameters in `float32`.
- On pre-Ampere GPUs (e.g. Tesla P40, `sm_61`): `--dtype auto` selects
  `float32`, and requesting `--dtype bfloat16` raises a `ValueError` instead of
  silently crawling through emulation.

## Submitting single jobs and sweeps

Submit any `python -m ttt.run` command through `scripts/slurm_run.sh`:

```bash
sbatch --nodelist=nedc_008 --gres=gpu:tesla:1 \
  scripts/slurm_run.sh --task sst2 --shift symbol --arm ttt \
  --objective loo --steps 8 --lr 1e-4 --dtype float32
```

Or launch one of the five Phase 8 suites with `scripts/submit_matrix.sh`
(override `NODELIST`, `GRES`, `DTYPE`, `BASE_MODEL`, or `N_INSTANCES` via
environment variables):

```bash
# Default: Tesla P40s in float32
scripts/submit_matrix.sh main

# Example: run on an Ampere A40 node in bfloat16
NODELIST=nedc_012 GRES=gpu:a40:1 DTYPE=bfloat16 scripts/submit_matrix.sh stability
```

Every run writes to `results/<run_id>/instances.jsonl` one line per instance
and resumes automatically if resubmitted after a timeout or eviction.

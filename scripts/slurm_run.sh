#!/bin/bash
# Submit one ttt run to the GPU partition.
#
#   sbatch scripts/slurm_run.sh --task sst2 --shift symbol --arm ttt --steps 8
#
# Everything after the script name is passed straight to `python -m ttt.run`.
#
# Three cluster facts this encodes, each of which has cost a debugging cycle:
#   * compute nodes have no outbound network, so HF must run offline and the
#     model/tokenizer must already be in the shared ~/.cache/huggingface;
#   * /tmp is node-local, so everything the job touches must live under /home;
#   * sbatch copies this script to a spool directory, so BASH_SOURCE points at
#     the copy -- SLURM_SUBMIT_DIR is the only reliable way back to the repo.
#
# Node selection is NOT baked in. The A40 is the only card here with native
# bfloat16, but it is also the one most often busy; the other four nodes have
# twelve idle GPUs between them and run this model perfectly well in float32.
# Override at submit time:
#
#   sbatch --nodelist=nedc_008 --gres=gpu:tesla:1 scripts/slurm_run.sh ... --dtype float32
#
#SBATCH --job-name=ttt
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=24:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.out

set -euo pipefail

if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
  PROJECT_DIR="$SLURM_SUBMIT_DIR"
else
  PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fi
cd "$PROJECT_DIR"
mkdir -p slurm_logs

# No egress on the compute nodes; fail loudly rather than hang on retries.
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

echo "host=$(hostname) job=${SLURM_JOB_ID:-none}"
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader || true

exec .venv/bin/python -m ttt.run "$@"

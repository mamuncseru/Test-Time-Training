#!/bin/bash
# Submit the Phase 8 sweep.
#
#   scripts/submit_matrix.sh main        # arms x tasks x shifts (the headline)
#   scripts/submit_matrix.sh objectives  # which adaptation objective wins
#   scripts/submit_matrix.sh stability   # the lr x steps collapse boundary
#   scripts/submit_matrix.sh scope       # lora rank / last-k / anchor / probe
#   scripts/submit_matrix.sh bbh         # natural-shift suite
#
# Each line is one sbatch job. Four fit concurrently on nedc_012, so SLURM
# queues the rest; every run is resumable, so an evicted job costs minutes.

set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p slurm_logs

SUITE="${1:-main}"
N=${N_INSTANCES:-200}
MODEL=${BASE_MODEL:-Qwen/Qwen2.5-0.5B-Instruct}
COMMON="--n-instances $N --n-demos 16 --base-model $MODEL --max-length 2048"

# Where to run. Defaults to the four idle Tesla P40s (22 GB each, sm_61); the
# A40 is usually busy with other work and is the only node whose bfloat16 is
# real, so anything not on it must run float32.
NODELIST=${NODELIST:-nedc_008}
GRES=${GRES:-gpu:tesla:1}
DTYPE=${DTYPE:-float32}
COMMON="$COMMON --dtype $DTYPE"

submit () {
  local name="$1"; shift
  sbatch --job-name="ttt-$name" --nodelist="$NODELIST" --gres="$GRES" \
         scripts/slurm_run.sh "$@" | sed "s/^/[$name] /"
}

case "$SUITE" in
  main)
    # The headline table: does TTT beat frozen, and does it beat spending the
    # same compute on a longer prompt or on self-consistency?
    for task in sst2 agnews trec rte; do
      for shift in none symbol permute format; do
        submit "$task-$shift-frozen"  $COMMON --task "$task" --shift "$shift" --arm frozen
        submit "$task-$shift-ttt"     $COMMON --task "$task" --shift "$shift" --arm ttt \
                                      --objective loo --steps 8 --lr 1e-4
        submit "$task-$shift-more"    $COMMON --task "$task" --shift "$shift" \
                                      --arm frozen-more-demos --more-demos 32
        submit "$task-$shift-sc"      $COMMON --task "$task" --shift "$shift" \
                                      --arm frozen-sc --sc-samples 8
      done
    done
    ;;
  objectives)
    # Does TTT learn the domain or the task format? `input-lm` is the control.
    for task in sst2 agnews; do
      for shift in symbol permute; do
        for obj in ctx-lm input-lm loo loo-aug ctx-lm+loo; do
          submit "$task-$shift-$obj" $COMMON --task "$task" --shift "$shift" --arm ttt \
                                     --objective "$obj" --steps 8 --lr 1e-4 --tag obj
        done
      done
    done
    ;;
  stability)
    # Where adaptation stops helping and starts destroying the model.
    for lr in 1e-5 3e-5 1e-4 3e-4 1e-3 3e-3; do
      for steps in 1 2 4 8 16 32; do
        submit "grid-lr${lr}-s${steps}" $COMMON --task sst2 --shift symbol --arm ttt \
                                        --objective loo --lr "$lr" --steps "$steps" --tag grid
      done
    done
    ;;
  scope)
    for rank in 1 4 8 16 32; do
      submit "rank$rank" $COMMON --task sst2 --shift symbol --arm ttt \
                         --objective loo --steps 8 --lr 1e-4 --lora-rank "$rank" --tag scope
    done
    submit "lastk" $COMMON --task sst2 --shift symbol --arm ttt --objective loo \
                   --steps 8 --lr 1e-5 --scope last-k --last-k-layers 2 --tag scope
    for anchor in 0.1 1.0; do
      submit "anchor$anchor" $COMMON --task sst2 --shift symbol --arm ttt --objective loo \
                             --steps 8 --lr 1e-4 --anchor-weight "$anchor" --tag scope
    done
    submit "probe" $COMMON --task sst2 --shift symbol --arm ttt --objective loo \
                   --steps 16 --lr 3e-4 --probe-demos 4 --tag scope
    ;;
  bbh)
    # Natural shift: no transform, so the headline does not rest entirely on a
    # synthetic manipulation. BBH pools hold ~100 demos, hence the smaller k.
    for task in bbh_navigate bbh_snarks bbh_hyperbaton bbh_disambiguation_qa \
                bbh_logical_deduction_three_objects bbh_temporal_sequences; do
      for arm in frozen ttt; do
        submit "$task-$arm" --n-instances 150 --n-demos 8 --more-demos 16 \
               --base-model "$MODEL" --max-length 3072 \
               --task "$task" --shift none --arm "$arm" --objective loo --steps 8 --lr 1e-4
      done
    done
    ;;
  *)
    echo "unknown suite: $SUITE" >&2; exit 1 ;;
esac

#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
case "${1:-}" in
  policy|tokenizer)
    kind=$1
    shift
    exec bash "$root/scripts/train_$kind.sh" "$@"
    ;;
esac
case "${1:-}" in
  RoboTwin|robotwin) bench=RoboTwin ;;
  EmbodiBench|embodibench) bench=EmbodiBench ;;
  *) echo "Usage: bash scripts/train.sh <bench> [<ckpt_name> [<action_type> [<seed> [<gpu_ids>]]]] [key=value ...]" >&2; exit 2 ;;
esac
shift
ckpt_name=vla_robomorpher
action_type=joint
seed=0
gpu_ids=0
for arg in ckpt_name action_type seed gpu_ids; do
  if (( $# == 0 )) || [[ "$1" == *=* ]]; then break; fi
  printf -v "$arg" '%s' "$1"
  shift
done
if [[ ! "$ckpt_name" =~ ^[[:alnum:]_.-]+$ || "$action_type" != joint || ! "$seed" =~ ^[0-9]+$ || ! "$gpu_ids" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
  echo "Expected a run name, joint, non-negative seed and comma-separated GPU IDs." >&2
  exit 2
fi
IFS=, read -r -a devices <<< "$gpu_ids"
export CUDA_VISIBLE_DEVICES="$gpu_ids" NUM_GPUS="${#devices[@]}"
setting="$bench-$ckpt_name-$action_type"
exec bash "$root/scripts/train_policy.sh" vla_robomorpher \
  "data.root=$root/data/$setting" "data.seed=$seed" "trainer.seed=$seed" \
  "trainer.output_dir=$root/checkpoints/$setting-$seed" "$@"

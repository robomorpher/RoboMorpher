#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: bash scripts/process_data.sh <bench> [<ckpt_name> [<action_type>]]
  bench        RoboTwin or EmbodiBench
  ckpt_name    Dataset and policy run name (default: vla_robomorpher)
  action_type  joint (default)
Converts all episodes in the selected input to data/<bench>-<ckpt_name>-<action_type>/.
EOF
}
if (( $# == 1 )) && [[ $1 == -h || $1 == --help ]]; then usage; exit 0; fi
if (( $# < 1 || $# > 3 )); then usage >&2; exit 2; fi
case "${1,,}" in
  robotwin) bench=RoboTwin ;;
  embodibench) bench=EmbodiBench ;;
  *) echo "Unsupported benchmark: $1" >&2; usage >&2; exit 2 ;;
esac

ckpt_name=${2-vla_robomorpher}
action_type=${3-joint}
if [[ ! $ckpt_name =~ ^[[:alnum:]_.-]+$ || $ckpt_name == --* || $action_type != joint ]]; then
  usage >&2
  exit 2
fi
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
output=$(realpath -m -- "${EXPORT_DATA_PATH:-$root/data/$bench-$ckpt_name-$action_type}")
options=()
if [[ -n "${ROBOMORPHER_RAW_DATA:-}" ]]; then
  [[ -d "$ROBOMORPHER_RAW_DATA" ]] || { echo "Missing input directory: $ROBOMORPHER_RAW_DATA" >&2; exit 1; }
  # Keep the collection's data/ entry when multiple collections link to shared episode files.
  raw_parent=$(realpath -e -- "$(dirname -- "$ROBOMORPHER_RAW_DATA")")
  options+=(--input-dir "$raw_parent/$(basename -- "$ROBOMORPHER_RAW_DATA")")
fi
echo "Converting all $bench episodes in the selected input to $output." >&2
cd "$root"
export PYTHONPATH="$root/robomorpher${PYTHONPATH:+:$PYTHONPATH}"
exec "${TRAIN_PYTHON:-python3}" -m "utils.data.process_data.convert_${bench,,}_hdf5_to_lerobot" \
  --output-dir "$output" "${options[@]}"

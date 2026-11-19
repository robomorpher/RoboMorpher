#!/bin/bash
# Serve a RoboMorpher checkpoint over websocket (deployment.server).
#
# bash scripts/serve.sh [<ckpt>] [--bench RoboTwin|EmbodiBench] [--seed N] [--gpu ID] [--port 8000] [--dry-run]
#
# <ckpt> is a weight file, a run directory, or a YAML or a run name under checkpoints/.
# bash scripts/serve.sh vla_robomorpher --bench RoboTwin --gpu 0 --port 8000
# Run `python -m deployment.server --help` for the full list.
set -euo pipefail

if [[ $# -lt 1 || "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  sed -n '2,8p' "$0" | sed 's/^# \{0,1\}//'
  exit 0
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ckpt=vla_robomorpher
if [[ $1 != --* ]]; then
  ckpt=$1
  shift
fi

args=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu)
      export CUDA_VISIBLE_DEVICES="$2"
      shift 2
      ;;
    *)
      args+=("$1")
      shift
      ;;
  esac
done

cd "${REPO_ROOT}"
exec "${TRAIN_PYTHON:-python}" -m deployment.server --ckpt "${ckpt}" ${args[@]+"${args[@]}"}

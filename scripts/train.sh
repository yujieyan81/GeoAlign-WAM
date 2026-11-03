#!/usr/bin/env bash
set -euo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"
export PYTHONPATH="$REPO_DIR/src:$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"
TASK="${TASK:-geoalign_ws2c_s2}"
NPROC="${NPROC:-1}"
PORT="${PORT:-29501}"
if [[ -n "${LATENT_CACHE_DIR:-}" ]]; then
  echo 'Unset LATENT_CACHE_DIR for this portable launcher; historical caches require exact split/index validation.' >&2
  exit 2
fi
LAUNCH_ARGS=()
if [[ -n "${ACCELERATE_CONFIG:-}" ]]; then
  LAUNCH_ARGS+=(--config_file "$ACCELERATE_CONFIG")
elif [[ "$NPROC" -gt 1 ]]; then
  LAUNCH_ARGS+=(--multi_gpu)
fi
accelerate launch "${LAUNCH_ARGS[@]}" --num_processes "$NPROC" --main_process_port "$PORT" \
  scripts/train.py task="$TASK" wandb.enabled=false "$@"

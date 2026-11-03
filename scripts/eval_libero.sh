#!/usr/bin/env bash
set -euo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"
export PYTHONPATH="$REPO_DIR/src:$REPO_DIR:$REPO_DIR/experiments/libero:$REPO_DIR/data_preparation/common${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
: "${CKPT:?Set CKPT to the trained checkpoint}"
: "${STATS:?Set STATS to the matching dataset_stats.json}"
# This fixed workspace recipe matches the documented LIBERO 4D export.
export PM_CENTER_MODE="${PM_CENTER_MODE:-wsbound}"
export PM_WS_MIN="${PM_WS_MIN:--0.0483,-0.5163,-0.3653}"
export PM_WS_MAX="${PM_WS_MAX:-1.1103,0.6423,0.7933}"
export PM_INPUT_SCALE="${PM_INPUT_SCALE:-0.5793}"
python experiments/libero/eval_libero_single.py \
  task="${TASK:-geoalign_ws2c_s2}" ckpt="$CKPT" \
  EVALUATION.dataset_stats_path="$STATS" EVALUATION.num_trials="${NUM_TRIALS:-1}" "$@"

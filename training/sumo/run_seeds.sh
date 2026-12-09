#!/usr/bin/env bash
# Sequentially executes 1.5M-step PPO v2 training runs for non-overlapping seeds 100 and 200.
set -euo pipefail

REPO_ROOT="/home/fabinsunny/Projects/AIML/kochi-twin"
PY_BIN="$REPO_ROOT/training/.venv/bin/python"
TRAIN_PY="$REPO_ROOT/training/sumo/train.py"
RUNS_DIR="$REPO_ROOT/training/sumo/runs"
WRAPPER_LOG="$RUNS_DIR/run_seeds.log"

mkdir -p "$RUNS_DIR"
echo "$$" > "$RUNS_DIR/run_seeds.pid"

run_one() {
  local seed="$1"
  local out_dir="$2"
  mkdir -p "$out_dir"
  local t_start
  t_start="$(date -Is)"
  echo "[$t_start] START seed=$seed -> $out_dir" | tee -a "$WRAPPER_LOG" "$out_dir/train.log"
  "$PY_BIN" -u "$TRAIN_PY" \
    --algo ppo \
    --obs-version 2 \
    --total-steps 1500000 \
    --n-envs 3 \
    --seed "$seed" \
    --val-freq 50000 \
    --output-dir "$out_dir" >> "$out_dir/train.log" 2>&1
  local t_end
  t_end="$(date -Is)"
  echo "[$t_end] END seed=$seed -> $out_dir" | tee -a "$WRAPPER_LOG" "$out_dir/train.log"
}

run_one 100 "$RUNS_DIR/ppo_v2_1p5m_s100"
run_one 200 "$RUNS_DIR/ppo_v2_1p5m_s200"

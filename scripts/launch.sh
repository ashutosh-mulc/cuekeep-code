#!/usr/bin/env bash
# Start a single run experiment (scripts/run.py) or a dump on the GPU server, detached, with its logs captured.
# Experiments with conditions (E010-E012) use ./ck run instead, which can resume (see RUNNING.md).
# GPUS=0 bash scripts/launch.sh experiments/E000-env-smoke/config.gate.yaml [key=value ...] [--tag t]
# GPUS=0 SCRIPT=scripts/dump_visual_kv.py bash scripts/launch.sh configs/dump/gate.yaml
# On a SLURM cluster use scripts/slurm_template.sbatch instead.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
[[ $# -ge 1 ]] || { echo "usage: GPUS=0 $0 <config.yaml> [overrides...]" >&2; exit 1; }
CFG="$1"; shift
SCRIPT="${SCRIPT:-scripts/run.py}"
EXP="$(basename "$(dirname "$CFG")")"
[[ "$SCRIPT" == *dump_visual_kv.py ]] && EXP="DUMP-$(basename "$CFG" .yaml)"
mkdir -p "runs/$EXP/_launch"
LOG="runs/$EXP/_launch/$(date +%Y%m%d-%H%M%S).log"

if [[ -n "$(git status --porcelain 2>/dev/null)" ]]; then
  echo "note: local changes in the checkout; the run records git_dirty. Say what changed in the report." >&2
fi

export CUDA_VISIBLE_DEVICES="${GPUS:-0}"
export PYTHONUNBUFFERED=1
[[ -f .venv/bin/activate ]] && source .venv/bin/activate

nohup python "$SCRIPT" "$CFG" "$@" >"$LOG" 2>&1 &
echo "pid $!  GPUs=$CUDA_VISIBLE_DEVICES  log=$LOG"
echo "follow: tail -f $LOG"

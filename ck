#!/usr/bin/env bash
# CueKeep's one command: ./ck check | run | status | log | stop | analyze | report | dryrun.  ./ck -h for help,
# RUNNING.md for the walkthrough. Uses the repo's .venv (made by `uv sync`) when no environment is active.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -z "${VIRTUAL_ENV:-}" && -f "$ROOT/.venv/bin/activate" ]]; then
  source "$ROOT/.venv/bin/activate"
fi
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
cd "$ROOT"
exec python -m cuekeep.cli "$@"

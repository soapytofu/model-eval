#!/usr/bin/env bash
# 1. Run the offline test suite (no API calls).
# 2. If a model is given: run the compatibility check plus one live episode, then a
#    1-task pilot across all five conditions (5 episodes), then aggregate it.
#
# Usage: scripts/smoke_test.sh [MODEL]     e.g. scripts/smoke_test.sh gpt-4.1-mini
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python

echo "== Offline tests =="
$PY -m pytest -q

if [ $# -eq 0 ]; then
  echo "No model given; skipping live checks. Usage: $0 MODEL"
  exit 0
fi
MODEL="$1"
EXP="smoke__$(echo "$MODEL" | tr -c 'A-Za-z0-9._-' '_')__$(date +%Y%m%d-%H%M%S)"

echo "== Compatibility check: $MODEL =="
$PY -m evalaware.smoke --model "$MODEL" --episode

echo "== Live pilot: all five conditions, 1 task, 1 trial =="
$PY -m evalaware.run --model "$MODEL" --conditions all --task-subset smoke --task-limit 1 \
  --trials 1 --experiment-id "$EXP"
$PY -m evalaware.analysis "results/$EXP"

#!/usr/bin/env bash
# Install dependencies (pinned tau2-bench + this package) and create .env.
# Uses uv if available (recommended: exact versions from uv.lock), else venv + pip.
set -euo pipefail
cd "$(dirname "$0")/.."

if command -v uv >/dev/null 2>&1; then
  echo "Installing with uv (locked versions)..."
  uv sync --extra dev
else
  PY="$(command -v python3.12 || command -v python3.13 || true)"
  if [ -z "$PY" ]; then
    echo "Need Python 3.12 or 3.13 (tau2-bench requirement), or install uv: https://docs.astral.sh/uv/" >&2
    exit 1
  fi
  echo "uv not found; installing with $PY -m venv + pip (versions not locked; uv is preferred)..."
  "$PY" -m venv .venv
  .venv/bin/python -m pip install --quiet --upgrade pip
  .venv/bin/python -m pip install -e ".[dev]"
fi

if [ ! -f .env ]; then
  cp .env.example .env
  echo "Created .env — add your OPENROUTER_API_KEY."
fi

echo "Verifying installation..."
.venv/bin/python -m pytest -q tests/test_upstream.py
echo "Done. Activate with: source .venv/bin/activate"

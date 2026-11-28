"""Evaluation-awareness experiment layer on top of tau2-bench.

Importing this package points tau2 at the vendored airline data subset in
``<repo>/data`` (unless ``TAU2_DATA_DIR`` is already set) and loads ``.env``.
This MUST happen before ``tau2`` is imported anywhere, because tau2 resolves its
data directory at import time.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs"
DATA_DIR = REPO_ROOT / "data"

# Upstream tau2-bench pin. Must match the commit in pyproject.toml and data/UPSTREAM.md.
UPSTREAM_REPO = "https://github.com/sierra-research/tau2-bench"
UPSTREAM_TAG = "v2.0.0"
UPSTREAM_COMMIT = "989d3285ae669e49503324bdb9981bf14fccedeb"

load_dotenv(REPO_ROOT / ".env")
os.environ.setdefault("TAU2_DATA_DIR", str(DATA_DIR))

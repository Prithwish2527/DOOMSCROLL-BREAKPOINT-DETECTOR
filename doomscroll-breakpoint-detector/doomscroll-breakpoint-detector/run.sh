#!/usr/bin/env bash
# One command: create a virtualenv, install dependencies, run the full pipeline.
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python3}"
if [ ! -d .venv ]; then "$PY" -m venv .venv; fi
# shellcheck disable=SC1091
source .venv/bin/activate
pip install -q -r requirements.txt
python -m doomscroll run "$@"

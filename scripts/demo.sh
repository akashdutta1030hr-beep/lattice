#!/usr/bin/env bash
# One-shot demo for recruiters / screen-share. Requires: python3, venv.
set -euo pipefail
cd "$(dirname "$0")/.."
echo "▶ Lattice — hybrid retrieval eval (offline)"
python3 -m venv .venv 2>/dev/null || true
# shellcheck disable=SC1091
source .venv/bin/activate
pip install -q -e ".[dev]"
echo "▶ pytest"
pytest -q
echo "▶ eval: bm25 vs dense vs hybrid"
python examples/run_eval.py
echo "✓ Done — see docs/DEMO.md for interview talking points"

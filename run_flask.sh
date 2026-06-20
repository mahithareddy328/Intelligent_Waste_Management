#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
if [ -f "$ROOT_DIR/.venv/bin/activate" ]; then
	# Activate venv if available
	# shellcheck source=/dev/null
	source "$ROOT_DIR/.venv/bin/activate"
fi
exec "$ROOT_DIR/.venv/bin/python" "$ROOT_DIR/app/app.py"

#!/usr/bin/env bash
# Run the CogniOS dashboard. The daemon runs as a user service (see ./install.sh).
set -euo pipefail

[[ "$(uname -s)" == "Linux" ]] || { echo "CogniOS error: CogniOS supports Linux only; macOS and Windows are not supported." >&2; exit 1; }

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_PYTHON="$SCRIPT_DIR/.venv/bin/python"
[[ -x "$VENV_PYTHON" ]] || { echo "CogniOS error: run ./install.sh first." >&2; exit 1; }

if ! systemctl --user is-active --quiet cognios.service 2>/dev/null; then
    echo "CogniOS: the daemon is not running (systemctl --user start cognios.service)." >&2
fi

cd "$SCRIPT_DIR"
export PYTHONPATH="$SCRIPT_DIR"
exec "$VENV_PYTHON" -m streamlit run dashboard/app.py \
    --server.headless=true --server.address=127.0.0.1 --browser.gatherUsageStats=false "$@"

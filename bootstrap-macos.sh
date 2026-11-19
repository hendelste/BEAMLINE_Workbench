#!/bin/zsh
set -euo pipefail

# Bootstrap the local environment and launch the desktop application.
# Usage: ./bootstrap-macos.sh [--setup-only] [application arguments...]

ROOT="$(cd "$(dirname "$0")" && pwd)"
VENV="$ROOT/.venv"
SETUP_ONLY=0

if [[ "${1:-}" == "--setup-only" ]]; then
    SETUP_ONLY=1
    shift
fi

has_tk() {
    "$1" -c 'import tkinter; tkinter.Tcl()' >/dev/null 2>&1
}

if [[ -x "$VENV/bin/python" ]] && has_tk "$VENV/bin/python"; then
    PYTHON="$VENV/bin/python"
else
    PYTHON=""
    for candidate in /opt/homebrew/bin/python3.12 /usr/local/bin/python3.12 python3.12 python3; do
        if command -v "$candidate" >/dev/null 2>&1 && has_tk "$(command -v "$candidate")"; then
            PYTHON="$(command -v "$candidate")"
            break
        fi
    done

    if [[ -z "$PYTHON" ]]; then
        print -u2 "No Python with working Tk support was found. Install a Tk-enabled Python 3.12, then rerun this script."
        exit 1
    fi

    if [[ -e "$VENV" ]]; then
        mv "$VENV" "$VENV.without-tk.$(date +%Y%m%d%H%M%S)"
        print "The previous environment was kept beside .venv because its Python has no Tk support."
    fi
    "$PYTHON" -m venv "$VENV"
fi

if ! has_tk "$VENV/bin/python"; then
    print -u2 "The project environment still cannot import Tkinter. Check the selected Python installation."
    exit 1
fi

"$VENV/bin/python" -m pip install -e "${ROOT}[all]"

if (( SETUP_ONLY )); then
    print "Environment ready. Activate it with: source .venv/bin/activate"
else
    exec "$VENV/bin/beamline-workbench" "$@"
fi

#!/usr/bin/env bash
set -euo pipefail

installer=/input/rayui-installer
if [[ ! -r "$installer" ]]; then
    printf 'Mount the Ray-UI installer read-only at %s.\n' "$installer" >&2
    exit 2
fi

work="$(mktemp -d)"
trap 'rm -rf -- "$work"' EXIT
install -m 755 "$installer" "$work/RayUI-installer"
timeout 300s xvfb-run -a "$work/RayUI-installer" --root "$work/rayui" \
    --accept-licenses --default-answer --confirm-command install
launcher="$(find "$work/rayui" -type f -name rayui.sh -print -quit)"
if [[ -z "$launcher" ]]; then
    printf 'Ray-UI installation completed without a rayui.sh launcher.\n' >&2
    exit 1
fi
chmod u+x "$launcher"

python -m unittest discover -s tests -v
xvfb-run -a python -u tools/validation/validate_workbench.py --ray "$launcher" --gui --cooling "$@"

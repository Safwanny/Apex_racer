#!/usr/bin/env bash
set -eu
unset PYTHONPATH PYTHONHOME
cd -- "$(dirname -- "$0")"
if [[ ! -x .runtime/venv/bin/python ]]; then
    bash setup.sh
fi
exec .runtime/venv/bin/python -m apex.dashboard

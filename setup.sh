#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export UV_CACHE_DIR="$PWD/.runtime/cache" UV_PYTHON_INSTALL_DIR="$PWD/.runtime/python"
export UV_PROJECT_ENVIRONMENT="$PWD/.runtime/venv" UV_MANAGED_PYTHON=1
export UV_CONCURRENT_DOWNLOADS=2 UV_CONCURRENT_INSTALLS=2
export RAYON_NUM_THREADS=2 UV_CONCURRENT_BUILDS=1
uv python install 3.12.14 --no-bin
uv sync --locked --python 3.12.14

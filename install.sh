#!/bin/sh
cd "$(dirname "$0")" || exit 1
export UV_PYTHON_INSTALL_DIR="$PWD/.python-runtime"
test -x .venv/bin/python || uv venv --managed-python --python 3.12 .venv || exit 1
uv pip install --python .venv/bin/python -r requirements.txt

#!/usr/bin/env bash
set -eu
script_dir=$(cd -- "$(dirname -- "$0")" && pwd)
runtime=${LISA_COMPUTE_PYTHON:-"$HOME/.cache/quantification-llm/rocm/bin/python"}
if [[ -z "${LISA_COMPUTE_PYTHON:-}" && ! -x "$runtime" ]]; then
    runtime=python3
fi
exec "$runtime" -B "$script_dir/probe.py" "$@"

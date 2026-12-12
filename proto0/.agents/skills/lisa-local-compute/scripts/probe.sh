#!/usr/bin/env bash
set -eu
script_dir=$(cd -- "$(dirname -- "$0")" && pwd)
if [[ -n ${LISA_COMPUTE_PYTHON:-} ]]; then
    runtime=$LISA_COMPUTE_PYTHON
elif [[ -n ${VIRTUAL_ENV:-} && -x "$VIRTUAL_ENV/bin/python" ]]; then
    runtime="$VIRTUAL_ENV/bin/python"
elif [[ -x "$HOME/venvs/lisa/bin/python" ]]; then
    runtime="$HOME/venvs/lisa/bin/python"
else
    runtime=python3
fi
exec "$runtime" -B "$script_dir/probe.py" "$@"

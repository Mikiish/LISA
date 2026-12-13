#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
repo_root=$(cd -- "$script_dir/../../../.." && pwd -P)
runner="$script_dir/run.sh"

inside=''
outside=''
cleanup() {
    if [[ -n $inside ]]; then
        rm -f -- "$inside/allowed"
        rmdir -- "$inside"
    fi
    if [[ -n $outside ]]; then
        rm -f -- "$outside/denied"
        rmdir -- "$outside"
    fi
}
trap cleanup EXIT

inside=$(mktemp -d -- "$repo_root/lisa sandbox inside.XXXXXXXX")
outside=$(mktemp -d -- "$HOME/lisa sandbox outside.XXXXXXXX")

bash "$runner" /bin/sh -eu -c '
    test -r AGENTS.md
    test "$3" = "argument avec espaces"
    test -z "$4"
    printf "sandbox\n" > "$1"
    if /usr/bin/touch -- "$2"; then
        printf "Écriture externe autorisée à tort\n" >&2
        exit 1
    fi
' lisa "$inside/allowed" "$outside/denied" 'argument avec espaces' ''
test "$(cat -- "$inside/allowed")" = sandbox
test ! -e "$outside/denied"

status=0
bash "$runner" /bin/sh -c 'exit 37' || status=$?
if (( status != 37 )); then
    printf 'Code attendu 37, code reçu %d\n' "$status" >&2
    exit 1
fi

printf 'Confinement Linux et propagation du code de sortie vérifiés.\n'

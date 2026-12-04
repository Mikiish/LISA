#!/usr/bin/env bash
set -euo pipefail

if (( $# == 0 )); then
    printf 'Usage: %s [--budget CPU-PERCENT MEMORY-MIB] COMMAND [ARG ...]\n' "$0" >&2
    exit 2
fi

repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../.." && pwd -P)
codex_path=$(PATH="$HOME/.local/bin:$PATH" type -P codex) || codex_path=''
if [[ -z $codex_path || $codex_path == /mnt/[a-zA-Z]/* ]]; then
    printf 'Codex Linux est introuvable dans WSL. Cherchez une installation dans ~/.local/bin ou dans le PATH Linux.\n' >&2
    exit 127
fi

if [[ $1 == --budget ]]; then
    if (( $# < 4 )) || [[ ! $2 =~ ^[1-9][0-9]{0,9}$ || ! $3 =~ ^[1-9][0-9]{0,11}$ ]]; then
        printf 'Usage: %s --budget CPU-PERCENT MEMORY-MIB COMMAND [ARG ...]\n' "$0" >&2
        exit 2
    fi

    cpu_percent=$2
    memory_mib=$3
    shift 3
    if [[ $1 == -- ]]; then
        shift
    fi
    if (( $# == 0 )); then
        printf 'La commande est obligatoire en mode borné.\n' >&2
        exit 2
    fi
    verifier="$repo_root/.agents/skills/lisa-wsl-sandbox/scripts/verify-budget.sh"

    # A new scope must keep any pre-existing hard CPU or memory cap in its ancestry.
    if ! IFS= read -r entry < /proc/self/cgroup || [[ $entry != 0::/* ]]; then
        printf 'Le budget nécessite une hiérarchie cgroup v2 accessible dans WSL.\n' >&2
        exit 125
    fi
    group=${entry#0::}
    bounded_ancestor=''
    while [[ -n $group && $group != / ]]; do
        directory="/sys/fs/cgroup$group"
        quota=max
        limit=max
        if [[ -r $directory/cpu.max ]]; then
            read -r quota _ < "$directory/cpu.max"
        fi
        if [[ -r $directory/memory.max ]]; then
            read -r limit < "$directory/memory.max"
        fi
        if [[ $quota != max || $limit != max ]]; then
            bounded_ancestor=$group
            break
        fi
        group=${group%/*}
    done

    scope="lisa-budget-$BASHPID-$RANDOM-$RANDOM.scope"
    TMPDIR=/tmp exec systemd-run --user --scope --unit="$scope" \
        --quiet --collect --expand-environment=no \
        --property="CPUQuota=$cpu_percent%" --property="MemoryMax=${memory_mib}M" \
        -- "$codex_path" sandbox -P :workspace -C "$repo_root" -- \
        /bin/bash "$verifier" "$cpu_percent" "$memory_mib" "$bounded_ancestor" "$@"
fi

TMPDIR=/tmp exec "$codex_path" sandbox -P :workspace -C "$repo_root" -- "$@"

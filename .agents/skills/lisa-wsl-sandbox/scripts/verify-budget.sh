#!/usr/bin/env bash
set -euo pipefail

# Called by run.sh in the sandbox before the requested command starts.
cpu_percent=$1
memory_bytes=$(( $2 * 1048576 ))
bounded_ancestor=$3
shift 3

if ! IFS= read -r entry < /proc/self/cgroup || [[ $entry != 0::/* ]]; then
    printf 'Le budget nécessite une hiérarchie cgroup v2 accessible dans le sandbox.\n' >&2
    exit 125
fi

group=${entry#0::}
if [[ -n $bounded_ancestor && $group != "$bounded_ancestor" && $group != "$bounded_ancestor/"* ]]; then
    printf 'La commande sortirait du cgroup CPU/RAM borné du terminal.\n' >&2
    exit 125
fi

cpu_enforced=0
memory_enforced=0
while :; do
    directory="/sys/fs/cgroup${group%/}"
    if [[ -r $directory/cpu.max ]] && read -r quota period < "$directory/cpu.max" &&
        [[ $quota =~ ^[0-9]+$ && $period =~ ^[1-9][0-9]*$ ]] &&
        (( quota <= cpu_percent * period / 100 )); then
        cpu_enforced=1
    fi
    if [[ -r $directory/memory.max ]] && read -r limit < "$directory/memory.max" &&
        [[ $limit =~ ^[0-9]+$ ]] && (( limit <= memory_bytes )); then
        memory_enforced=1
    fi
    if (( cpu_enforced && memory_enforced )); then
        exec -- "$@"
    fi
    [[ $group == / ]] && break
    group=${group%/*}
    group=${group:-/}
done

printf 'Budget cgroup non confirmé dans le sandbox (CPU=%d, RAM=%d).\n' \
    "$cpu_enforced" "$memory_enforced" >&2
exit 125

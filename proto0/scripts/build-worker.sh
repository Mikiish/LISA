#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd -- "$root"

revision=017c3a785bf2118947b3593f5f7696d4225f0306
upstream="build/llama.cpp-$revision"
mkdir -p build
if [[ ! -d "$upstream/.git" ]]; then
    git init -q "$upstream"
    git -C "$upstream" sparse-checkout set --no-cone /ggml/
fi
if [[ $(git -C "$upstream" rev-parse --verify HEAD 2>/dev/null || true) != "$revision" ]]; then
    git -C "$upstream" fetch --quiet --depth=1 https://github.com/ggml-org/llama.cpp.git "$revision"
    git -C "$upstream" checkout --quiet --detach "$revision"
fi
git -C "$upstream" diff --quiet "$revision" -- ggml

if command -v cmake >/dev/null; then
    cmake=cmake
else
    # Kitware's x86-64 Linux distribution for hosts without system CMake.
    version=3.31.8
    archive="cmake-$version-linux-x86_64"
    checksum=630615d8e98ac33eba7fbe472626dff5c899c85af3c024585ae109166a6909d0
    cmake="build/$archive/bin/cmake"
    if [[ ! -x "$cmake" ]]; then
        if [[ $(uname -m) != x86_64 ]]; then
            echo 'Install CMake 3.14+ for your Linux architecture.' >&2
            exit 1
        fi
        curl --fail --silent --show-error --location \
            "https://github.com/Kitware/CMake/releases/download/v$version/$archive.tar.gz" \
            --output "build/$archive.tar.gz"
        printf '%s  %s\n' "$checksum" "build/$archive.tar.gz" | sha256sum --check
        tar -xzf "build/$archive.tar.gz" -C build
    fi
fi

"$cmake" -S native -B build/native \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
    -DLISA_GGML_DIR="$root/$upstream/ggml" \
    -DCMAKE_RUNTIME_OUTPUT_DIRECTORY="$root/build"
"$cmake" --build build/native --target lisa-worker --parallel 4

#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
out=../../.runtime/a05
mkdir -p "$out"
for program in train score; do
    g++ -O3 -march=native -std=c++17 -Wall -Wextra -Werror "src/$program.cpp" -o "$out/$program"
done

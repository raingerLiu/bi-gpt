#!/bin/bash
set -eu
cd "$(dirname "$0")"
out=../../.runtime/a07
mkdir -p "$out"
for name in fit score generate; do
    g++ -O3 -std=c++17 -march=native -Wall -Wextra -Werror -I../a06-byte-gates/src src/$name.cpp -o "$out/$name"
done

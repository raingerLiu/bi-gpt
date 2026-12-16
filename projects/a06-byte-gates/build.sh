#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
mkdir -p ../../.runtime/a06
for unit in train evaluate decode; do
  g++ -O3 -march=native -std=c++17 -Wall -Wextra -Werror src/"$unit".cpp -o ../../.runtime/a06/"$unit"
done

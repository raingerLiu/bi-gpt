#!/usr/bin/env bash
# Usage: bash tools/verify_codec.sh BINARY CORPUS CPU OUTPUT_DIR [MODEL OPTIONS...]
set -euo pipefail
if (($# < 4)); then
    printf '%s\n' 'Usage: verify_codec.sh BINARY CORPUS CPU NEW_OUTPUT_DIR [MODEL OPTIONS...]' >&2
    exit 2
fi
binary=$1 corpus=$2 cpu=$3 work=$4
shift 4
if [[ ! $cpu =~ ^[0-9]+$ ]]; then
    printf '%s\n' 'Specify exactly one CPU index' >&2
    exit 2
fi
mkdir -- "$work"
run() {
    printf '$'
    printf ' %q' "$@"
    printf '\n'
    /usr/bin/time -f 'wall_s=%e maxrss_kib=%M' taskset -c "$cpu" "$@"
}
printf 'time=%s cpu=%s\n' "$(date -Iseconds)" "$cpu"
sha256sum -- "$binary" "$corpus"
run "$binary" -f "$corpus" "$@" --encode "$work/archive.bgq"
run "$binary" -f "$work/archive.bgq" --decode "$work/decoded"
cmp -- "$corpus" "$work/decoded"
bytes=$(stat -c %s -- "$corpus")
coded=$(stat -c %s -- "$work/archive.bgq")
printf 'source_bytes=%s archive_bytes=%s cmp=PASS\n' "$bytes" "$coded"
awk -v source="$bytes" -v coded="$coded" 'BEGIN { if (source) printf "archive_bpb=%.9f\n", 8 * coded / source }'
sha256sum -- "$work/archive.bgq"

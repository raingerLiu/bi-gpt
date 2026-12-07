#!/usr/bin/env bash
# Compare with tools/verify_codec.sh on the same input, CPU and q3 settings.
set -euo pipefail
if (($# < 6)); then
    printf '%s\n' 'Usage: verify_transform.sh Q3 TRANSFORM MODE CORPUS CPU NEW_OUTPUT_DIR [MODEL OPTIONS...]' >&2
    exit 2
fi
q3=$1 transform=$2 mode=$3 corpus=$4 cpu=$5 work=$6
shift 6
# This script times whole files; pass a prepared slice, not q3's -n.
for arg in "$@"; do
    case $arg in -n|--encode|--decode|-f) printf 'Not a model option: %s\n' "$arg" >&2; exit 2;; esac
done
case $mode in xml|word|both|none) ;; *) printf 'Invalid transform mode: %s\n' "$mode" >&2; exit 2;; esac
if [[ ! $cpu =~ ^[0-9]+$ ]]; then
    printf '%s\n' 'Specify exactly one CPU index' >&2
    exit 2
fi
mkdir -- "$work"
printf 'time=%s cpu=%s transform_mode=%s\n' "$(date -Iseconds)" "$cpu" "$mode"
sha256sum -- "$q3" "$transform" "$corpus"
printf 'model options:'; printf ' %q' "$@"; printf '\n'
# Time each full pass (including temporary I/O). On Linux the shell's
# children contribute their maximum RSS; the two workers run serially.
/usr/bin/time -f 'encode wall_s=%e maxrss_kib=%M' taskset -c "$cpu" bash -c '
    set -euo pipefail
    q3=$1 transform=$2 mode=$3 corpus=$4 work=$5
    shift 5
    "$transform" encode "$mode" "$corpus" "$work/transform"
    "$q3" -f "$work/transform" "$@" --encode "$work/archive.bgq"
' bash "$q3" "$transform" "$mode" "$corpus" "$work" "$@"
/usr/bin/time -f 'decode wall_s=%e maxrss_kib=%M' taskset -c "$cpu" bash -c '
    set -euo pipefail
    "$1" -f "$3/archive.bgq" --decode "$3/transform.decoded"
    "$2" decode "$3/transform.decoded" "$3/decoded"
' bash "$q3" "$transform" "$work"
cmp -- "$corpus" "$work/decoded"
bytes=$(stat -c %s -- "$corpus")
transformed=$(stat -c %s -- "$work/transform")
coded=$(stat -c %s -- "$work/archive.bgq")
printf 'source_bytes=%s transformed_bytes=%s archive_bytes=%s cmp=PASS\n' "$bytes" "$transformed" "$coded"
awk -v source="$bytes" -v transformed="$transformed" -v coded="$coded" 'BEGIN {
    if (source) printf "transform_ratio=%.9f\nsource_bpb=%.9f\n", transformed / source, 8 * coded / source
}'
sha256sum -- "$work/archive.bgq"

#!/usr/bin/env bash
# Every schedule (hw8_schedule) gives the bits of the plain run: one core, two halves one after the other (second
# first), two threads. usage: check_schedules.sh WEIGHTS.bin [CFLAGS...]
set -eu
cd "$(dirname "$0")"
W=$1; shift
if [ -n "${SIZE:-}" ]; then SIZES=("$SIZE"); else SIZES=("224 288" "96 96" "384 480"); fi   # height width
export ASAN_OPTIONS=detect_leaks=0
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
gcc -std=gnu99 -O2 -g -ffp-contract=off -Wall -Wextra -DHW8_THREADS "$@" hw8.c hw8_selftest.c -lpthread -o "$T/t"
{
for size in "${SIZES[@]}"; do
    echo "$size one 0 0 0 0 0 0"
    for s in "1 0 0 0 0 0" "1 0 1 0 0 0" "1 0 1 0 3400 0"; do echo "$size split $s"; done
    for load in 1 2; do for buf in 3500 6640 9000; do echo "$size one 0 0 1 $load 0 $buf"; echo "$size one 0 0 0 $load 0 $buf"; done; done
    for whole in 0 1; do
        for win in 1 4; do echo "$size threads 1 $win $whole 0 0 0"; done
        for load in 1 2; do for buf in 1000 6640 8192; do echo "$size threads 1 2 $whole $load 0 $buf"; done; done
    done
done
} > "$T/cases"
nice -n 10 xargs -a "$T/cases" -P "${JOBS:-2}" -I{} sh -c "timeout 120 \"$T/t\" \"$W\" {} > \"$T/\$(echo {} | tr ' ' _)\" || echo 'FAILED {}'"
bad=0
for size in "${SIZES[@]// /_}"; do
    ref=$T/${size}_one_0_0_0_0_0_0
    for f in "$T/$size"_*; do cmp -s "$f" "$ref" || { echo "DIFFERENT ${f##*/}"; bad=1; }; done
    echo "$size: $(ls "$T/$size"_* | wc -l) runs, $(tail -1 "$ref")"
done
exit $bad

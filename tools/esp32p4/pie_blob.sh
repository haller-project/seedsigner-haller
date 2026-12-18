#!/bin/bash
# The weights blob of the ESP32-P4 with the reordered copies of its vector path (pie_blob.c, entry "pie.packs"),
# written on the host from the engine of the board, its PIE instructions emulated in C (pie_x86.py). Without changing any bit of a reading: the copies are those the board writes at each reading.
#   pie_blob.sh ENGINE HALLER.bin OUT.bin
set -euo pipefail
N=$(realpath "$1"); M=$(realpath "$2"); OUT=$(realpath -m "$3")
D=$(cd "$(dirname "$0")" && pwd)
P=$D/pie_x86.py
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
python3 "$P" "$N" "$TMP/pie" >/dev/null
S="haller.c handwriting.c harness.c hw_read.c hw_search.c hw_maps.c hw_layout.c hw_numbers.c hw_find.c hw_words.c hw_reading.c
   hw_bip39.c hw_verify.c hw_seed.c hw_settings_default.c hw_math.c hw_exp.c hw_log.c hw_hypot.c hw_atan2.c hw_sin.c
   hw_cos.c"
gcc -O1 -std=c99 -D_ISOC11_SOURCE -D_POSIX_C_SOURCE=200112L -w -DHW_HOST_CRYPTO=1 -DHW_PARALLEL=1 -I"$TMP/pie" \
    -o "$TMP/pie_blob" "$D/pie_blob.c" $(for s in $S; do echo "$TMP/pie/$s"; done) "$TMP/pie/pie_parallel.c" -lm -lpthread
"$TMP/pie_blob" "$M" "$OUT"

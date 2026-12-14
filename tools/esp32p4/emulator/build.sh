#!/bin/bash
# PC emulator of the SeedSigner MicroPython application of the ESP32-P4 board (x86-64 Linux): the unix port of
# MicroPython v1.27.0 (the version of the board) with the sources of the board built on top of a layer that imitates
# ESP-IDF and the board (shim/, CMakeLists.txt).
#
#   bash tools/esp32p4/emulator/build.sh BUILDER MICROPYTHON [OUT]
#     BUILDER      the builder after install.sh and build_firmware.sh (its sdkconfig gives the LVGL configuration of
#                  the board; its frozen_app, the application)
#     MICROPYTHON  a clone of MicroPython at v1.27.0:
#                  git clone -b v1.27.0 https://github.com/micropython/micropython
#     OUT          default: emulator-build in the current directory; the binary is OUT/micropython-esp32
#   BOARD (default WAVESHARE_ESP32_P4_WIFI6_TOUCH_LCD_43), JOBS (default: number of processors).
# Host requirements: gcc, g++, make, cmake, python3, zlib (zlib1g-dev).
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd)
B=$(realpath "${1:?BUILDER}")
MP=$(realpath "${2:?MICROPYTHON}")
OUT=$(realpath -m "${3:-emulator-build}")
BOARD=${BOARD:-WAVESHARE_ESP32_P4_WIFI6_TOUCH_LCD_43}
J=${JOBS:-$(nproc)}
SDKCONFIG=$B/build/$BOARD/sdkconfig
[ -f "$SDKCONFIG" ] || { echo "$SDKCONFIG missing: run install.sh and build_firmware.sh first"; exit 1; }
[ -d "$B/ports/esp32/haller_esp" ] || { echo "$B: no haller_esp component: run install.sh first"; exit 1; }
git -C "$MP" describe --tags --exact-match 2>/dev/null | grep -qx v1.27.0 || echo "warning: $MP is not at v1.27.0"
mkdir -p "$OUT/lvconf"
# LVGL and camera configuration of the board: the CONFIG_LV_* and CONFIG_CAM_PIPELINE_* lines of its sdkconfig
python3 - "$SDKCONFIG" "$OUT/lvconf/lv_sdkconfig.h" <<'PY'
import re, sys
out = ["/* Written by build.sh: CONFIG_LV_* and CONFIG_CAM_PIPELINE_* of the sdkconfig of the board. */"]
for line in open(sys.argv[1]):
    m = re.match(r'(CONFIG_(?:LV|CAM_PIPELINE)_\w+)=(.*)$', line.strip())
    if m:
        k, v = m.groups()
        out.append("#define %s %s" % (k, "1" if v == "y" else v))
open(sys.argv[2], "w").write("\n".join(out) + "\n")
PY
make -C "$MP/ports/unix" VARIANT_DIR="$D/mp/variant" submodules > /dev/null
git -C "$MP" submodule update --init --depth 1 lib/mbedtls > /dev/null   # SHA-256 of the board code (SSL is off)
cmake -S "$D" -B "$OUT/build-lib" -DCMAKE_BUILD_TYPE=Release -DBUILDER="$B" -DMBEDTLS="$MP/lib/mbedtls" \
    -DLV_SDKCONFIG_DIR="$OUT/lvconf" > /dev/null
cmake --build "$OUT/build-lib" -j"$J"
make -C "$MP/mpy-cross" -j"$J" > /dev/null
BUILDER="$B" make -C "$MP/ports/unix" -j"$J" VARIANT_DIR="$D/mp/variant" BUILD="$OUT/build-mp" \
    USER_C_MODULES="$D/mp" EMU_LIB="$OUT/build-lib/libemuesp.a" EMU_SRC="$D" EMU_LVCONF="$OUT/lvconf" \
    CFLAGS_EXTRA=-Wno-error PROG=micropython
cp "$OUT/build-mp/micropython" "$OUT/micropython-esp32"
echo "$OUT/micropython-esp32"

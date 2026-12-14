#!/bin/bash
# Firmware of the Waveshare ESP32-P4-WIFI6-Touch-LCD-4.3 with the reading of a handwritten seed, built by ESP-IDF
# v5.5.5 without Docker, from a builder prepared by install.sh.
#
#   bash tools/esp32p4/build_firmware.sh BUILDER
#     IDF_PATH         ESP-IDF v5.5.5 (git clone -b v5.5.5 --recursive https://github.com/espressif/esp-idf,
#                      then ./install.sh esp32p4)
#     IDF_TOOLS_PATH   its tools (default ~/.espressif)
#     BOARD            default WAVESHARE_ESP32_P4_WIFI6_TOUCH_LCD_43
# Image: BUILDER/build/$BOARD/ (flash it with the command printed at the end of the build).
set -euo pipefail
B=$(realpath "${1:?BUILDER}")
: "${IDF_PATH:?IDF_PATH: the ESP-IDF v5.5.5 directory}"
export IDF_DIR=$IDF_PATH IDF_TOOLS_PATH=${IDF_TOOLS_PATH:-$HOME/.espressif}
export BOARD=${BOARD:-WAVESHARE_ESP32_P4_WIFI6_TOUCH_LCD_43} PROFILE=${PROFILE:-release} MP_ALLOW_DIRTY=1
cd "$B"
export SS_APP_DIR=$PWD/deps/seedsigner SS_EMBIT_DIR=$PWD/deps/embit
python3 tools/stage_frozen_app.py --board "$BOARD"
git -C deps/micropython/upstream log --oneline -1 | grep -q "seedsigner-builder: applied patch" \
  || ./scripts/apply_micropython_mods.sh "$PWD/deps"
./scripts/build_firmware.sh "$PWD/deps"

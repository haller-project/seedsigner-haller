#!/bin/bash
# Adds the reading of a handwritten seed to a clone of the SeedSigner MicroPython builder for the ESP32-P4
# (https://github.com/kdmukai/seedsigner-micropython-builder, commit a9f865c, with its submodules). Idempotent.
#
#   bash tools/esp32p4/install.sh BUILDER [ENGINE] [HALLER.bin]
#     BUILDER     the clone of the builder
#     ENGINE      native/ directory of an engine with the PIE path of the ESP32-P4; default:
#                 src/seedsigner/helpers/haller/native of this checkout
#     HALLER.bin  weights blob; default: src/seedsigner/resources/haller/haller-2.bin of this checkout
#
# - component ports/esp32/haller_esp: the engine without its cryptography (the fingerprint is computed by embit and
#   given to the engine), the memory of the board, the screens, the weights; MicroPython module _haller
#   (bindings/modhaller_esp.c);
# - the weights: haller_pie.bin for the board, with the reordered copies of the weights of its vector path, written
#   on the host by pie_blob.sh (gcc and python3); haller.bin, the plain blob, for an emulator of the board;
# - camera (patch_camera.py): a still of 960 x 1280 for one session, a stop that keeps the still;
# - application (patch_app.py and app/): setting "Handwritten seeds", entry "Scan written seed", the views, the
#   module seedsigner.helpers.haller and the screens seedsigner.gui.handwritten_screens.
# Host requirements: bash, git, python3, gcc.
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$D/../.." && pwd)
B=$(realpath "${1:?BUILDER}")
N=$(realpath "${2:-$ROOT/src/seedsigner/helpers/haller/native}")
M=$(realpath "${3:-$ROOT/src/seedsigner/resources/haller/haller-2.bin}")
grep -q "__riscv_xespv" "$N/handwriting.c" || { echo "$N: engine without the PIE path of the ESP32-P4"; exit 1; }
C="$B/ports/esp32/haller_esp"
mkdir -p "$C/engine"
rm -f "$C"/engine/*
cp -p "$D"/haller_esp/* "$C/"   # (cp -p: dates kept, incremental builds)
for f in "$N"/*.c "$N"/*.h; do
  case "$(basename "$f")" in hw_fingerprint.c) ;; *) cp -p "$f" "$C/engine/" ;; esac
done
cp "$M" "$C/haller.bin"
bash "$D/pie_blob.sh" "$N" "$M" "$C/haller_pie.bin"
cp "$D/modhaller_esp.c" "$B/bindings/modhaller_esp.c"
python3 - "$B/bindings/micropython.cmake" <<'PY'
import sys
p = sys.argv[1]; s = open(p).read()
if "modhaller_esp.c" not in s:
    for old, new in (
        ("    ${CMAKE_CURRENT_LIST_DIR}/modhashlibext.c\n)",
         "    ${CMAKE_CURRENT_LIST_DIR}/modhashlibext.c\n    # handwritten seed (module _haller)\n"
         "    ${CMAKE_CURRENT_LIST_DIR}/modhaller_esp.c\n)"),
        ("    ${CMAKE_CURRENT_LIST_DIR}/../ports/esp32/camera_entropy\n",
         "    ${CMAKE_CURRENT_LIST_DIR}/../ports/esp32/camera_entropy\n"
         "    ${CMAKE_CURRENT_LIST_DIR}/../ports/esp32/haller_esp\n"
         "    ${CMAKE_CURRENT_LIST_DIR}/../ports/esp32/haller_esp/engine\n"),
        ("    __idf_camera_entropy\n", "    __idf_camera_entropy\n    __idf_haller_esp\n")):
        assert s.count(old) == 1, "micropython.cmake: anchor not found"
        s = s.replace(old, new, 1)
    open(p, "w").write(s)
PY
# patched files of the builder: back to their commit first, so that the patches apply in full
git -C "$B" checkout -- ports/esp32/camera_entropy/camera_entropy.cpp
git -C "$B/ports/esp32/board_common/components/esp-camera-pipeline" checkout -- \
  components/cam_pipeline_entropy/include/cam_pipeline_entropy.h components/cam_pipeline_entropy/src/cam_pipeline_entropy.c
git -C "$B/deps/seedsigner" checkout -- src/seedsigner/views/seed_views.py src/seedsigner/models/settings_definition.py
python3 "$D/patch_camera.py" "$B"
S="$B/deps/seedsigner/src/seedsigner"
python3 "$D/patch_app.py" "$S"
cp "$D/app/seedsigner/helpers/haller.py" "$S/helpers/haller.py"
cp "$D/app/seedsigner/gui/handwritten_screens.py" "$S/gui/handwritten_screens.py"
cp "$D/app/seedsigner/views/handwritten_views.py" "$S/views/handwritten_views.py"
echo "reading of handwritten seeds installed in $B"

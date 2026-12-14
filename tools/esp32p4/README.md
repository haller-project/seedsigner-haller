# Handwritten seeds on the ESP32-P4

These files add the reading of handwritten seeds to the SeedSigner MicroPython
application for the Waveshare ESP32-P4-WIFI6-Touch-LCD-4.3 board, and run that
application in an emulator on a PC.

They build on the SeedSigner MicroPython builder by Keith Mukai:
<https://github.com/kdmukai/seedsigner-micropython-builder>, commit `a9f865c`,
with its submodules. The builder is not copied here. `install.sh` adds our
files to a clone of it; `patch_app.py` and `patch_camera.py` locate their
changes by short anchors taken from its source files. The emulator compiles
some of its source files, unchanged, on top of our imitation layer.

| Path | Role |
|---|---|
| `install.sh`, `build_firmware.sh` | install the reader into a clone of the builder, build the firmware with ESP-IDF v5.5.5 |
| `haller_esp/`, `modhaller_esp.c` | ESP-IDF component (engine, memory of the board, screens, weights read in place) and MicroPython module `_haller` |
| `app/seedsigner/` | views, screens and `seedsigner.helpers.haller` of the MicroPython application |
| `patch_app.py`, `patch_camera.py` | additions to the application and to the camera of the builder |
| `pie_blob.sh`, `pie_blob.c`, `pie_x86.py` | weights blob of the board, with the reordered copies used by its vector path |
| `emulator/` | PC emulator of the application (x86-64 Linux) |

Recipes: [Build recipes](../../docs/haller_build_recipes.md#4-esp32-p4) for
the firmware, [Headless emulator](../../docs/emulator.md#8-esp32-p4-board) for
the emulator.

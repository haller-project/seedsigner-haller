# Headless emulator

Run SeedSigner on a development machine, without a Raspberry Pi, a screen or
a camera, and drive it from the command line: press its keys, put an image in
front of its camera, take screenshots, and follow its views and the readings
of handwritten seeds. Use it to try a branch, to reproduce a bug, or to
script a walk through the screens.

What the emulator replaces, and what it keeps:

| Device part | In the emulator |
|---|---|
| ST7789 screen, 240 × 240 | each new frame is written to `screen.png` in the session directory (20 frames per second at most) |
| Joystick and keys 1 to 3 | `RPi.GPIO` is replaced by pin levels; a key press holds its pin low for 150 ms |
| OV5647 camera | the preview and the still come from the image you give, fitted to the 4:3 field of the sensor |
| QR decoding, microSD, screensaver | switched off |
| SeedSigner code, engine of the handwritten seed reader | unchanged: the code of the source tree you choose |

Three tools are in `tools/`:

- `tools/emulator/emulator.py`: the emulator itself (one process per session);
- `tools/emulator/drive.py`: the client that starts it and sends commands;
- `tools/read_image.py`, for the engine alone: reads images and prints the
  result of each reading, without the screens.

## 1. Setup

Linux (tested on Debian and Ubuntu), Python 3.10 or later, a C compiler and `make`, from the root
of a clone of this repository:

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

libzbar is not needed: the emulator does not decode QR codes. The emulator
builds the engine library (`make libhaller.so`) when it is missing.

## 2. A walk to a loaded seed

The pages of the regression set (`tests/handwriting_regression/images/`)
are synthetic pages of test seeds. This one holds 12 words, their
fingerprint and their Word Check Code (WCC):

```bash
E="python tools/emulator/drive.py --session /tmp/emu"
PAGE=tests/handwriting_regression/images/s-code-printed-label.jpg

$E start --image $PAGE --record /tmp/emu-frames   # prints the pid and the first view
$E keys right press        # Seeds, Load a seed
$E keys down press         # Scan written seed: the camera preview shows the page
$E keys press              # take the still; the reading starts
$E wait HandwrittenStatusView
$E screenshot result.png --scale 2
$E state                   # view, last reading: status, checks, time
$E keys press              # Load seed (the review is optional here, and still recommended)
$E wait SeedFinalizeView
$E keys press              # Done
$E wait SeedOptionsView    # the seed is loaded
$E stop
```

`result.png` shows the scan result: confidence High, checksum valid,
fingerprint `e3e13082` and Word Check `YKY GNU` in green, then "Load seed"
and "Check words". `--record` keeps every distinct frame, named by its
number and its view (`0015-HandwrittenStatusView.png`). The reading takes
less than a second on a desktop processor, several seconds on a Raspberry Pi
Zero.

Unless the checksum, the fingerprint and the WCC all agree, the result screen
offers only "Check 12 words": the review of each word, with `up`, `down` and
`press`.

## 3. Commands

| Command | Effect |
|---|---|
| `start [--source TREE \| --ref REF] [--image P] [--record DIR] [--idle S]` | starts the emulator in the background and waits for the main menu |
| `keys K [K ...]` | presses the keys one after the other: `up down left right press key1 key2 key3` |
| `image [P]` | puts another image in front of the camera (none without a path) |
| `wait VIEW [--timeout S]` | waits until a view of that class runs |
| `screenshot OUT.png [--scale N]` | copies the screen, enlarged with sharp pixels |
| `state` | JSON: `view`, `image` (the file in front of the camera), `reading` (never the words): `status` (`verified`, `high`, `medium`, `low`, `not_found`), `verified`, `failure` (`null` when a seed is found), `count`, `checksum_valid`, `fingerprint` and `check_code` (`absent`, `unreadable`, `match`, `mismatch`), `review_optional`, `to_review` (list of word numbers), `seconds`; the same keys and value types in the ESP32-P4 emulator |
| `stop` | stops the emulator |

Every command takes `--session DIR` (default
`~/.cache/seedsigner-emulator/session`, or `$SEEDSIGNER_EMULATOR_SESSION`).
The session directory holds `screen.png`, `state.json`, `events.jsonl` (views,
images, readings), `emulator.log`, and `settings.json`: the SeedSigner
settings, kept from one start to the next. Handwritten seeds are enabled in a
new session (they are disabled by default in SeedSigner). The emulator stops
by itself after 20 minutes without a command (`--idle`).

The emulator also takes commands on the Unix socket `ctl.sock` of the
session, one JSON line per connection: `{"cmd": "press", "key": "down"}`,
`{"cmd": "image", "path": "/abs/page.jpg"}`, `{"cmd": "state"}`,
`{"cmd": "quit"}`.

## 4. Which code runs

- By default, the source tree of the clone that holds the tool.
- `--source TREE`: another clone or work tree, for example
  `git worktree add ../other some-branch`.
- `--ref REF`: any branch or commit of this repository. Its `src/` is
  extracted by `git archive` into `~/.cache/seedsigner-emulator/trees/<commit>`
  and its engine library is built there; your work tree is not touched.

`state` gives the commit that runs (`commit`, none for a tree outside git).

## 5. Images

- The image keeps its own resolution, padded to the 4:3 format of the sensor
  with its mean color. It is reduced only when larger than 2592 × 1944. It is
  never enlarged: an enlargement adds no detail and would change the reading.
- The EXIF orientation is applied, as a phone shows the image.
- The padding to 4:3 can change the reading of a page: `tools/read_image.py`
  reads the image as given, so the two tools may give different trust levels
  for the same file. Pad the image to 4:3 yourself to compare them.
- Use test seeds only, never a real seed: the screens of the review show the
  words, and `screen.png` and the recorded frames keep them.

## 6. Differences from the device

- Time: the reading and the screens run at the speed of your machine.
  Measure times on a Raspberry Pi Zero. A reading of a fraction of a second
  can end before the reading screen is drawn again: the recorded frames may
  then show "Finding the words" without the still, which a Pi Zero shows.
- Camera: no blur, noise, exposure or focus of the sensor. The still is the
  image given, saved as JPEG at quality 95.
- QR codes are not decoded; the screensaver is off; long presses (key
  repeat) are not emulated.
- The readings are those of the Raspberry Pi, bit for bit: the engine is the
  same C code (see [Build recipes](haller_build_recipes.md)).

## 7. Tests

`tests/test_emulator.py` checks the virtual camera and buttons, then runs
the walk of section 2 in a child process.

## 8. ESP32-P4 board

`tools/esp32p4/emulator/` runs the SeedSigner MicroPython application of the
Waveshare ESP32-P4-WIFI6-Touch-LCD-4.3, with the reading of handwritten
seeds, on an x86-64 Linux machine. It emulates the application, not the
chip: MicroPython v1.27.0 (the version of the board) in its unix port, with
the sources of the board built unchanged on top of a layer that imitates
ESP-IDF and the board.

| Board part | In the emulator |
|---|---|
| ST7701 display, 800 × 480 | LVGL draws into a frame buffer written to `screen.png` (20 frames per second at most) |
| GT911 touch screen | `tap` and `swipe` commands |
| OV5647 camera and its pipeline | the image you give, fitted to the 960 × 1280 field of the sensor, in RGB565 |
| FreeRTOS, esp_lvgl_port, heap of the board | threads, mutexes and a simulated PSRAM of 18.2 MB: an allocation the board would refuse fails |
| QR decoding | absent |
| The application, LVGL, the screens, the bindings, the engine and its weights | built from the builder prepared by `install.sh`, unchanged |

### Build

The emulator is built from a builder prepared and built for the board
([Build recipes](haller_build_recipes.md#4-esp32-p4)): its `sdkconfig` gives
the LVGL configuration of the board. Then, with `cmake`, `zlib1g-dev`, `gcc`
and `g++`:

```bash
git clone -b v1.27.0 https://github.com/micropython/micropython /tmp/micropython
bash tools/esp32p4/emulator/build.sh /tmp/builder /tmp/micropython /tmp/esp32-emulator
```

The binary is `/tmp/esp32-emulator/micropython-esp32` (about 7 MB), built after the
firmware. The client needs
Python 3.10 or later with Pillow and numpy.

### A walk to a loaded seed

```bash
E="python3 tools/esp32p4/emulator/emulator.py --session /tmp/esp32-session"
PAGE=tests/handwriting_regression/images/s-code-printed-label.jpg

$E start --binary /tmp/esp32-emulator/micropython-esp32 --image $PAGE
$E tap 555 190 && $E wait --view LoadSeedView           # Seeds (no seed loaded: Load a seed)
$E tap 400 200 && $E wait --view HandwrittenScanView    # Scan written seed: the preview shows the page
$E tap 400 400 && $E wait --view HandwrittenStatusView  # shutter; the reading follows
$E screenshot result.png
$E state                                                # view, reading, simulated PSRAM (peak read with the reading)
$E tap 400 360 && $E wait --view SeedFinalizeView       # Load seed
$E tap 400 360 && $E wait --view SeedOptionsView        # Done: the seed is loaded
$E stop
```

The scan result gives the values of the Raspberry Pi emulator above:
confidence High, checksum valid, fingerprint `e3e13082` and Word Check
`YKY GNU` matching. The colors follow the theme of the board application:
the fingerprint and the Word Check Code are not shown in green, and "Load
seed" is not highlighted. The engine in the emulator and on x86 gives the same
readings, bit for bit; for the board, see
[Build recipes](haller_build_recipes.md#4-esp32-p4).

Commands: `start`, `tap X Y [X Y ...] [--then EVENT]`, `swipe X0 Y0 X1 Y1`,
`image [PAGE]`, `wait (--view NAME | --event KIND)`, `screenshot OUT.png
[--scale N]`, `state`, `stop`; each takes `--session DIR`. The session
directory holds `flash/` (internal file system of the board), `sd/` (the
microSD card, with the SeedSigner settings: handwritten seeds enabled),
`screen.png`, `state.json`, `events.jsonl` (views, camera, readings without
the words) and `console.log` (output of MicroPython).

### Differences from the board

- Time: the reading takes one or two seconds on a desktop processor; the
  board takes several seconds. Measure times on the board.
- Memory: the Python heap of the emulator is 64-bit; its blocks are counted
  at half their size (`EMU_PY_HEAP_SCALE`), an estimate of their size on the
  32-bit board. The pressure on the memory of Python is approximate.
- The engine runs its portable C code (two halves of each layer on two
  threads), not the vector path of the board, which is written to give the
  same bits.
- Camera: no blur, noise, exposure or focus; QR codes are not decoded.

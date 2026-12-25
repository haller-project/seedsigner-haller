# Handwritten seeds: build recipes

How to build and check the engine of the handwritten seed reader from a
fresh clone of this repository: on a development machine, for the Raspberry
Pi Zero and for the ESP32-P4, and how to rebuild its weights blob. The engine
is Haller, an offline reader of handwritten BIP39 words; this repository
ships its second version, Haller-2. How it works:
[handwritten_seeds.md](handwritten_seeds.md).

Every recipe starts from the root of a clone of this repository, with its
submodules:

```bash
git clone --recurse-submodules -b handwritten-seed https://github.com/haller-project/seedsigner-haller
cd seedsigner-haller
```

## 1. Engine and tests on a development machine

Linux, Python 3.10 or later, a C compiler (gcc or clang) and `make`.
On Debian or Ubuntu:

```bash
sudo apt-get install libzbar0 build-essential
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt -r tests/requirements.txt -r l10n/requirements-l10n.txt
pip install -e .
python setup.py compile_catalog
make -C src/seedsigner/helpers/haller/native libhaller.so tools
pytest
```

Expected: every test passes, except the expected failures (`xfail`): the
pages of the regression set marked `pending` in
`tests/handwriting_regression/cases.json` (2 in this release). `pytest` runs
in one process. The engine tests (`tests/haller_internal`) take most of the
time; they build the tools library when it is missing.

The readings are bit-identical on x86 and ARM: the frozen reference
`tests/haller_internal/haller_reference.json` (SHA-256 of every reading of the
regression set) holds whatever the compiler, gcc or clang. The library file
itself depends on the compiler.

To read your own images of test seeds without a device:
[Trying it on a development machine](handwritten_seeds.md#trying-it-on-a-development-machine).

## 2. Weights blob from the trained weights

`src/seedsigner/resources/haller/haller-2.bin` is packed from the two int16
weight files of the training, `haller-2-detector.npz` and
`haller-2-reader.npz`. They are attached to the
[Haller-2.1 release](https://github.com/haller-project/haller/releases/tag/haller-2.1)
of the Haller repository. Their SHA-256 are listed in
`src/seedsigner/resources/haller/haller-weights.json` (under `sources`, with
their download addresses under `downloads`) and in
`releases/haller-2.1/weights.sha256` of the Haller repository.

`tools/fetch_weights.py` downloads both files and checks their SHA-256; a file
that does not match is removed. With `--from DIR` (or the environment
variable `HALLER_WEIGHTS_DIR`), it takes them from a local directory instead,
for example a copy of the release assets.

In the environment of section 1 (Pillow and the other requirements installed),
with the optional extra `tools`:

```bash
python3 tools/fetch_weights.py --out haller-2-weights      # or: --from DIR
pip install -r requirements.txt    # if this is a new environment
pip install -e ".[tools]"          # numpy, needed by the packing only
mkdir -p /tmp/blob
python -m seedsigner.helpers.haller.bench pack \
    haller-2-weights/haller-2-detector.npz haller-2-weights/haller-2-reader.npz \
    src/seedsigner/resources/haller/haller-weights.json /tmp/blob/haller-2.bin
cmp /tmp/blob/haller-2.bin src/seedsigner/resources/haller/haller-2.bin && echo identical
```

To check the files by hand: `sha256sum haller-2-weights/*.npz` and compare
with the manifest, or run `sha256sum -c weights.sha256` in a directory that
holds the release assets.

`pack` reads the channels and the height factor of the detector from the
shipped manifest, prints the SHA-256 of each source and of the blob with
`as listed` when it is the one the manifest names, and writes a
`haller-weights.json` beside the blob. The blob is identical, bit for bit:
the packing is deterministic (format HWB1, see
[The Haller-2 model](handwritten_seeds.md#the-haller-2-model)).

Weights trained again by the recipes of the Haller repository are not
bit-identical to the released ones (training on a GPU is not deterministic):
`pack` then reports `DIFFERS`, and the reference vectors and the frozen
readings no longer apply.

## 3. Raspberry Pi Zero

The Pi Zero (ARMv6, ARM1176JZF-S, VFPv2, no NEON) runs the same C library,
built for its CPU.

### On the Pi

On Raspberry Pi OS 10 "buster" with `build-essential`:

```bash
make -C src/seedsigner/helpers/haller/native CFLAGS_ARCH="-mcpu=arm1176jzf-s -mfpu=vfp -mfloat-abi=hard"
```

### Cross build on an x86-64 Linux host

`tools/pi-zero/build.sh` builds the same file on an x86-64 Linux host: it runs the compiler of the Pi itself (Raspbian
gcc 8.3.0-6+rpi1, binutils 2.31.1-16+rpi2) under `qemu-arm-static`, with a
sysroot of Raspbian buster packages. A cross gcc of Debian or Ubuntu does not
fit: it targets ARMv7 and Thumb-2.

Host requirements: `bash`, `curl`, `dpkg-deb` (Debian or Ubuntu; `dpkg` on
other distributions), `python3`, `make`, `readelf` (binutils); `llvm-objdump`
is optional and adds a check of every instruction.

```bash
bash tools/pi-zero/build.sh /tmp/libhaller-pi.so
```

The first run installs the toolchain without root in
`~/.cache/haller-pi-toolchain` (`PI_TOOLCHAIN` to change it): 19 packages,
about 300 MB, each checked against the SHA-256 fixed in
`tools/pi-zero/toolchain.sh` (Raspbian packages from legacy.raspbian.org,
qemu from the Ubuntu 24.04 archive); `dpkg-deb -x` runs no package script.
To take the packages from a local copy, set `HALLER_SOURCES_MIRROR=DIR`: each
package is taken from `DIR/pi-zero-toolchain/raspbian-buster-gcc8.3/` when its
SHA-256 matches, and downloaded from its source otherwise.
Then the script checks the library: ARMv6, VFPv2, floats in VFP registers, no
Thumb-2 nor NEON, needs libc and libm only, glibc symbols no newer than 2.28
(the glibc of Raspbian buster), and no instruction outside ARMv6 + VFPv2 in
the disassembly when `llvm-objdump` is available. It prints the SHA-256 of the
library.

The result is the file the Pi builds itself, bit for bit. For the engine of
this release (`src/seedsigner/helpers/haller/native` unchanged), the SHA-256 is
`314d9986ad0389b0f63d49be56282ccc23953f676ce2bc7c2b2b8123cf3be548`
(`b4c22a1474811f5f0042c05b7bc008095706ac7245a4c110cc11ddebffbd84bf` after
`llvm-objcopy --strip-all`). The Pi build does not compile the ESP32-P4
vector code, so its code and data are those of an engine without that vector
code. Only the numbering of a few local static symbols in the symbol table
differs. Copy it to
`src/seedsigner/helpers/haller/native/libhaller.so` on the Pi.

`bash tools/pi-zero/build.sh /tmp/libhaller_tools-pi.so libhaller_tools.so`
builds the tools library for the tests the same way.

### SeedSigner OS

The official SeedSigner OS images do not include Haller. The
[Haller fork of SeedSigner OS](https://github.com/haller-project/seedsigner-os)
(branch `haller-2`, recipe in its README) builds an image with it. Its
Buildroot package `seedsigner-handwriting` builds the library with the
Buildroot toolchain: the toolchain wrapper adds the CPU flags of the board,
the other flags are those of the Makefile, and the package installs
`libhaller.so` next to the Python sources of the app. The readings are the
same bits. The library file differs from the one built above (another gcc),
and its speed on the Pi Zero has not been measured.

## 4. ESP32-P4

The reader also runs in the MicroPython SeedSigner application of the
[seedsigner-micropython-builder](https://github.com/kdmukai/seedsigner-micropython-builder)
on the Waveshare ESP32-P4-WIFI6-Touch-LCD-4.3. The engine is the one of this
repository: when the compiler targets the ESP32-P4, it takes its vector path
(PIE, the SIMD extension of the ESP32-P4 RISC-V cores, on both cores), written to
give the same results as the scalar code.
The files of the integration
are in `tools/esp32p4/`:

| File | Role |
|---|---|
| `haller_esp/` | ESP-IDF component: engine, memory of the board, screens, weights read in place from the flash; build options in `haller_config.cmake` |
| `modhaller_esp.c` | MicroPython module `_haller` |
| `app/seedsigner/` | views, screens and `seedsigner.helpers.haller` of the MicroPython application |
| `patch_app.py`, `patch_camera.py` | additions to the application (setting, menu entry) and to the camera (still of 960 × 1280, stop that keeps the still) |
| `pie_blob.sh`, `pie_blob.c`, `pie_x86.py` | the weights blob of the board: the blob plus the reordered copies of the weights for the vector path, written on the host by the engine with its PIE instructions emulated in C |
| `install.sh`, `build_firmware.sh` | installation into a clone of the builder, build of the firmware |

Host: x86-64 Linux with `git`, `python3`, `gcc`, the
[ESP-IDF prerequisites](https://docs.espressif.com/projects/esp-idf/en/v5.5.5/esp32p4/get-started/linux-macos-setup.html#step-1-install-prerequisites)
(among them `cmake` and `ninja-build`, which ESP-IDF takes from the host on
Linux), and ESP-IDF v5.5.5 installed for the ESP32-P4. Plan about 12 GB of
disk (ESP-IDF 4.7 GB, its tools 2.7 GB, the builder and its submodules
4.3 GB), most of it downloaded.

```bash
sudo apt-get install cmake ninja-build      # Debian or Ubuntu
git clone -b v5.5.5 --recursive https://github.com/espressif/esp-idf ~/esp-idf
~/esp-idf/install.sh esp32p4
```

If `idf.py` reports that `cmake` must be available on the PATH, check that
the first `cmake` of the PATH runs (`cmake --version`). If it does not (for
example a broken copy left in `/usr/local/bin` by pip), put a working one
first: `export PATH=/usr/bin:$PATH`.

Then, in a clone of this repository:

```bash
git clone https://github.com/kdmukai/seedsigner-micropython-builder /tmp/builder
git -C /tmp/builder checkout a9f865c
git -C /tmp/builder submodule update --init --recursive
bash tools/esp32p4/install.sh /tmp/builder
IDF_PATH=~/esp-idf bash tools/esp32p4/build_firmware.sh /tmp/builder
```

`install.sh` takes the engine and the weights of the clone (or the paths given
as its second and third arguments) and stops if the engine has no vector path
(an engine older than this release). The image is in
`/tmp/builder/build/WAVESHARE_ESP32_P4_WIFI6_TOUCH_LCD_43/`; the build prints
the `esptool` command that flashes it. The firmware of this recipe read the 16
demonstration pages with the same status and number of words as x86, in 5.17 s
per page on average (5.24 s with the engine of release 0.8.7-haller.1).

Up to release 0.8.7-haller.1, the vector code of the engine could read a
stale value on this chip (measured on revision v3.2): an ordinary load that
closely follows a vector store can return what the memory held before the
store. Some outputs of the reader network then differ from those of x86. In
repeated readings of the 16 demonstration pages, with one FreeRTOS setting
changed to make the fault frequent, internal values differed on four pages, and
no word, status, fingerprint or Word Check Code changed; this is no bound for
other pages. How often it happens depends on the compiled image. The engine now
reads these values through registers. A firmware built from an earlier version
should be built again.

What can be compared without a board: the weights blob of the board,
`haller_pie.bin` (the blob plus the reordered weights of the vector path,
written by `install.sh` into `BUILDER/ports/esp32/haller_esp/`),
is the same file on every host, SHA-256
`41a76d1b7d3830724b85967e595bbdfe58851f32a291f46f9fce9dccf95cac01`.
The firmware image is not reproducible bit for bit: the configuration of the
builder writes the build date and time into it (`CONFIG_APP_COMPILE_TIME_DATE`,
without `CONFIG_APP_REPRODUCIBLE_BUILD`). The files and their origin: `tools/esp32p4/README.md`; the
same application on a PC: [ESP32-P4 board](emulator.md#8-esp32-p4-board).

## 5. What is not here

- An emulator of the device: see [Headless emulator](emulator.md), which runs
  the screens and the engine of a clone, of another work tree or of any branch,
  with an image in front of the camera, and the MicroPython application of the
  ESP32-P4 board on a PC.
- The training and the weights: the Haller repository and its recipes.
- The reference vectors of the networks (`tests/haller_vectors/`) are checked
  here and written by the Haller repository (see
  [Reference vectors](handwritten_seeds.md#reference-vectors)).

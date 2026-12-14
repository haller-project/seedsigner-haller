# PC emulator of the ESP32-P4 application. Single-precision floats (esp32 port: MICROPY_FLOAT_IMPL_FLOAT), threads
# with a GIL (esp32 port: MICROPY_PY_THREAD_GIL), without ffi, ssl or btree.
MICROPY_FLOAT_IMPL = float
MICROPY_PY_THREAD = 1
MICROPY_PY_THREAD_GIL = 1
MICROPY_PY_FFI = 0
MICROPY_PY_SSL = 0
MICROPY_PY_BTREE = 0
MICROPY_USE_READLINE = 0
FROZEN_MANIFEST ?= $(VARIANT_DIR)/manifest.py
# native code (@micropython.native / viper) of the frozen modules: x64 emitter (rv32imc on the board)
MPY_CROSS_FLAGS += -march=x64

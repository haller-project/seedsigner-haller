// PC emulator of the ESP32-P4 application: unix port of MicroPython v1.27.0 set up as the board (esp32 port).
#define MICROPY_CONFIG_ROM_LEVEL (MICROPY_CONFIG_ROM_LEVEL_EXTRA_FEATURES)

// Python heap that grows in the simulated PSRAM (esp32 port: MICROPY_GC_SPLIT_HEAP_AUTO, initial heap of 64 KB)
#define MICROPY_GC_SPLIT_HEAP               (1)
#define MICROPY_GC_SPLIT_HEAP_AUTO          (1)
#include <stddef.h>
void *emu_py_heap_alloc(size_t size);
void emu_py_heap_free(void *p);
#define MP_PLAT_ALLOC_HEAP(size)            emu_py_heap_alloc(size)
#define MP_PLAT_FREE_HEAP(ptr)              emu_py_heap_free(ptr)

// os.uname() and sys.platform of the board (SeedSigner reads os.uname()[1])
#define MICROPY_PY_OS_UNAME                 (1)
#define MICROPY_PY_SYS_PLATFORM             "esp32"
#define MICROPY_HW_BOARD_NAME               "Waveshare ESP32-P4 WiFi6 Touch LCD 4.3 (PC emulator)"
#define MICROPY_HW_MCU_NAME                 "ESP32P4"

#include "variants/mpconfigvariant_common.h"

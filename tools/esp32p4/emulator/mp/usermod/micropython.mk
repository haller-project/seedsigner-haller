# PC emulator of the ESP32-P4 application: the MicroPython bindings of the board (bindings/ of the builder, unchanged)
# and the module _emu; the code they call is in libemuesp.a (CMakeLists.txt).
# Variables: BUILDER (the builder), EMU_LIB (libemuesp.a), EMU_SRC (this directory tools/esp32p4/emulator),
# EMU_LVCONF (directory of lv_sdkconfig.h).
EMU_MOD_DIR := $(USERMOD_DIR)
BB := $(BUILDER)/bindings

SRC_USERMOD_C += $(BB)/modseedsigner_bindings.c $(BB)/modcamera_scanner.c $(BB)/modcamera_entropy.c \
    $(BB)/modhashlibext.c $(BUILDER)/deps/cUR/uUR.c \
    $(BUILDER)/deps/esp-secp256k1/mpy/modsecp256k1.c $(BB)/modhaller_esp.c $(EMU_MOD_DIR)/emu_mod.c

CFLAGS_USERMOD += -I$(BB) -I$(BUILDER)/ports/esp32/display_manager -I$(BUILDER)/ports/esp32/camera_scanner \
    -I$(BUILDER)/ports/esp32/camera_entropy \
    -I$(BUILDER)/ports/esp32/haller_esp -I$(BUILDER)/ports/esp32/haller_esp/engine \
    -I$(BUILDER)/deps/seedsigner-lvgl-screens/components/seedsigner \
    -I$(BUILDER)/deps/cUR -I$(BUILDER)/deps/cUR/src \
    -I$(BUILDER)/deps/esp-secp256k1/secp256k1-zkp/include -I$(BUILDER)/deps/esp-hashlib-ext \
    -I$(EMU_SRC)/shim/include -I$(EMU_SRC)/shim/src -Wno-unused-parameter \
    -I$(BUILDER)/deps/micropython/upstream/ports/esp32/managed_components/lvgl__lvgl -I$(EMU_LVCONF) \
    '-DLV_CONF_KCONFIG_EXTERNAL_INCLUDE="lv_sdkconfig.h"' -DLV_LVGL_H_INCLUDE_SIMPLE \
    -DSUPPORT_DISPLAY_HEIGHT_480 -DSEEDSIGNER_TTF_CACHE_SIZE=256 -Wno-error  # warnings of the bindings: not fatal

LDFLAGS_USERMOD += -Wl,--start-group $(EMU_LIB) -Wl,--end-group -lstdc++ -lz -lm -lpthread

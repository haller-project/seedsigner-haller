# PC emulator of the SeedSigner MicroPython application of the ESP32-P4 board: static library libemuesp.a, linked
# into the unix port of MicroPython (mp/usermod/micropython.mk). It holds, built from the builder without changes:
# LVGL (the managed component of the board, with its patches), the screens of seedsigner-lvgl-screens,
# display_manager.cpp and camera_entropy.cpp of the builder, the entropy consumer of esp-camera-pipeline, the
# component haller_esp installed by install.sh (engine, memory of the board, screens, weights), secp256k1, cUR,
# hashlib_ext (mbedtls); and the layer that imitates ESP-IDF and the board (shim/).
#   cmake -S . -B BUILD -DBUILDER=... -DMBEDTLS=... -DLV_SDKCONFIG_DIR=...
cmake_minimum_required(VERSION 3.16)
project(emuesp LANGUAGES C CXX ASM)
set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE OFF)

set(B ${BUILDER})
set(LVGL ${B}/deps/micropython/upstream/ports/esp32/managed_components/lvgl__lvgl)
set(SS ${B}/deps/seedsigner-lvgl-screens/components/seedsigner)
set(CP ${B}/ports/esp32/board_common/components/esp-camera-pipeline)
set(HE ${B}/ports/esp32/haller_esp)
set(SHIM ${CMAKE_CURRENT_LIST_DIR}/shim)

# ---- LVGL: configuration of the board (CONFIG_LV_* of its sdkconfig), as the managed component under ESP-IDF
file(GLOB_RECURSE LVGL_SRCS ${LVGL}/src/*.c)
add_library(emu_lvgl OBJECT ${LVGL_SRCS})
target_include_directories(emu_lvgl PUBLIC ${LVGL} ${LVGL}/src ${LV_SDKCONFIG_DIR})
target_compile_definitions(emu_lvgl PUBLIC "LV_CONF_KCONFIG_EXTERNAL_INCLUDE=\"lv_sdkconfig.h\"" LV_LVGL_H_INCLUDE_SIMPLE)
target_compile_options(emu_lvgl PRIVATE -O2 -w)

# ---- screens of seedsigner-lvgl-screens (list of the ESP-IDF CMakeLists of the component)
set(SS_SRCS
  fonts/opensans_western_regular.c fonts/opensans_western_semibold.c
  fonts/seedsigner_icons_24_4bpp.c fonts/seedsigner_icons_48_4bpp.c fonts/seedsigner_icons_36_4bpp.c
  fonts/seedsigner_icons_24_4bpp_133x.c fonts/seedsigner_icons_36_4bpp_133x.c fonts/seedsigner_icons_48_4bpp_133x.c
  fonts/seedsigner_icons_24_4bpp_200x.c fonts/seedsigner_icons_36_4bpp_200x.c fonts/seedsigner_icons_48_4bpp_200x.c
  fonts/seedsigner_icons_26_4bpp.c fonts/seedsigner_icons_26_4bpp_133x.c fonts/seedsigner_icons_26_4bpp_200x.c
  fonts/inconsolata_semibold_24_4bpp.c fonts/inconsolata_semibold_22_4bpp.c
  fonts/inconsolata_semibold_24_4bpp_133x.c fonts/inconsolata_semibold_22_4bpp_133x.c
  fonts/inconsolata_semibold_24_4bpp_200x.c fonts/inconsolata_semibold_22_4bpp_200x.c
  gui_constants.cpp locale_fonts.cpp font_registry.cpp locale_loader.cpp glyph_runs.cpp stb_glyph_metrics.c
  locale_picker.cpp qr_core.cpp screen_scaffold.cpp screen_helpers.cpp keyboard_core.cpp overlay_manager.cpp
  toast_overlay.cpp components.cpp camera_preview_overlay.cpp camera_preview_pillarboxed.cpp
  camera_entropy_overlay.cpp image_entropy.cpp input_profile.cpp navigation.cpp
  images/seedsigner_logo_img.c images/seedsigner_logo_img_133x.c images/seedsigner_logo_img_200x.c
  images/hrf_logo_img.c images/hrf_logo_img_133x.c images/hrf_logo_img_200x.c
  images/btc_logo_img.c images/btc_logo_img_133x.c images/btc_logo_img_200x.c)
list(TRANSFORM SS_SRCS PREPEND ${SS}/)
file(GLOB SS_SCREENS ${SS}/screens/*_screen.cpp)
add_library(emu_screens OBJECT ${SS_SRCS} ${SS_SCREENS})
target_include_directories(emu_screens PUBLIC ${SS} ${B}/deps/seedsigner-lvgl-screens/components/nlohmann_json/include)
target_link_libraries(emu_screens PUBLIC emu_lvgl)
# options of the firmware of the board (scripts/build_firmware.sh and display_manager/CMakeLists.txt of the builder)
target_compile_definitions(emu_screens PUBLIC SUPPORT_DISPLAY_HEIGHT_480 SEEDSIGNER_TTF_CACHE_SIZE=256)
target_compile_options(emu_screens PRIVATE -O2 $<$<COMPILE_LANGUAGE:CXX>:-fexceptions>)

# ---- mbedtls (the copy of MicroPython, default configuration): hashlib_ext and SHA-256 of the entropy consumer
file(GLOB MBED_SRCS ${MBEDTLS}/library/*.c)
add_library(emu_mbedtls OBJECT ${MBED_SRCS})
target_include_directories(emu_mbedtls PUBLIC ${MBEDTLS}/include)
target_compile_options(emu_mbedtls PRIVATE -O2 -w)

# ---- sources of the builder, unchanged, on the imitation layer
add_library(emu_board OBJECT
  ${B}/ports/esp32/display_manager/display_manager.cpp
  ${B}/ports/esp32/camera_entropy/camera_entropy.cpp
  ${CP}/components/cam_pipeline_entropy/src/cam_pipeline_entropy.c
  ${B}/deps/esp-hashlib-ext/hashlib_ext.c
  ${SHIM}/src/emu_heap.c ${SHIM}/src/emu_rtos.c ${SHIM}/src/emu_board.c ${SHIM}/src/emu_camera.c
  ${SHIM}/src/emu_scanner.c ${SHIM}/src/emu_haller.c)
target_include_directories(emu_board PUBLIC ${SHIM}/include ${SHIM}/src
  ${B}/ports/esp32/display_manager ${B}/ports/esp32/camera_entropy ${B}/ports/esp32/camera_scanner
  ${CP}/components/cam_pipeline_entropy/include ${B}/deps/esp-hashlib-ext)
target_link_libraries(emu_board PUBLIC emu_screens emu_mbedtls)
target_compile_options(emu_board PRIVATE -include lv_sdkconfig.h)
target_compile_definitions(emu_board PRIVATE SEEDSIGNER_DEBUG=1)
target_compile_options(emu_board PRIVATE -O2 -Wall -Wno-unused-parameter $<$<COMPILE_LANGUAGE:CXX>:-fexceptions>)

# ---- reading of a handwritten seed: the engine without its cryptography (the fingerprint is computed by embit),
# the memory of the board, the screens, the weights read in place (haller_blob.S); the options of the engine on the
# board (haller_config.cmake: HALLER_ESP_EMULATOR_DEFINITIONS, portable C), -ffp-contract=off as on the board
file(GLOB HE_ENGINE ${HE}/engine/*.c)
add_library(emu_haller_esp OBJECT ${HE}/haller_board.c ${HE}/haller_screens.cpp ${HE}/haller_blob.S ${HE_ENGINE})
target_include_directories(emu_haller_esp PRIVATE ${HE} ${HE}/engine ${SHIM}/include ${SHIM}/src
  ${B}/ports/esp32/camera_entropy)
target_link_libraries(emu_haller_esp PRIVATE emu_screens)
include(${HE}/haller_config.cmake)
target_compile_definitions(emu_haller_esp PRIVATE ${HALLER_ESP_EMULATOR_DEFINITIONS})
target_compile_options(emu_haller_esp PRIVATE -O3 -funroll-loops -ffp-contract=off -Wno-unused-parameter
  $<$<COMPILE_LANGUAGE:CXX>:-fexceptions> -include lv_sdkconfig.h)
set_source_files_properties(${HE}/haller_blob.S PROPERTIES COMPILE_DEFINITIONS "HALLER_BLOB_PATH=\"${HE}/haller.bin\""
  OBJECT_DEPENDS ${HE}/haller.bin)

# ---- secp256k1 (amalgamation, configuration of esp-secp256k1) and cUR (its own SHA-256)
set(SECP ${B}/deps/esp-secp256k1)
add_library(emu_secp OBJECT ${SECP}/secp256k1-zkp/src/secp256k1.c)
target_include_directories(emu_secp PRIVATE ${SECP}/config ${SECP}/generated ${SECP}/secp256k1-zkp
  ${SECP}/secp256k1-zkp/src ${SECP}/secp256k1-zkp/include)
target_compile_definitions(emu_secp PRIVATE HAVE_CONFIG_H=1)
target_compile_options(emu_secp PRIVATE -O2 -w)

set(CUR ${B}/deps/cUR/src)
file(GLOB CUR_SRCS ${CUR}/*.c ${CUR}/types/*.c ${CUR}/sha256/sha256.c)
add_library(emu_cur OBJECT ${CUR_SRCS})
target_include_directories(emu_cur PRIVATE ${CUR})
target_compile_definitions(emu_cur PRIVATE UR_CRC32_SLICE_BY_8)
target_compile_options(emu_cur PRIVATE -O2 -w)

add_library(emuesp STATIC $<TARGET_OBJECTS:emu_lvgl> $<TARGET_OBJECTS:emu_screens> $<TARGET_OBJECTS:emu_mbedtls>
  $<TARGET_OBJECTS:emu_board> $<TARGET_OBJECTS:emu_secp> $<TARGET_OBJECTS:emu_cur> $<TARGET_OBJECTS:emu_haller_esp>)
set_target_properties(emuesp PROPERTIES LINKER_LANGUAGE CXX)

# Reading of a handwritten seed in the SeedSigner application: the engine Haller in C (engine/, copied by
# install.sh from the fork, without its own cryptography: HW_HOST_CRYPTO), the memory of
# the board (haller_board.c), the screens (haller_screens.cpp) and the weights blob read in place from the flash
# (haller_blob.S, haller_pie.bin: haller.bin with the reordered copies of the weights of the vector path, read in place,
# written by pie_blob.sh). The MicroPython module _haller is bindings/modhaller_esp.c.
# -ffp-contract=off: no fused multiply-add, the results of x86 bit for bit. Options: haller_config.cmake.
file(GLOB ENGINE_SRCS "${CMAKE_CURRENT_LIST_DIR}/engine/*.c")
idf_component_register(
    SRCS "haller_board.c" "haller_screens.cpp" "haller_blob.S" ${ENGINE_SRCS}
    INCLUDE_DIRS "." "engine"
    REQUIRES camera_entropy display_manager esp_lvgl_port esp_timer lvgl seedsigner
)
# -Wno-error: the warnings of ESP-IDF are errors, and gcc for RISC-V at -O3 warns on the engine where it cannot follow
# the code (out parameters set on every path that succeeds, bounds of the unrolled pairwise sums); they stay shown.
# The engine builds without warning under -Wall -Wextra on x86 and passes ASan and UBSan.
set_source_files_properties(${ENGINE_SRCS} PROPERTIES COMPILE_OPTIONS "-O3;-funroll-loops;-Wno-unused-parameter;-Wno-error;-Wno-error=maybe-uninitialized;-Wno-error=array-bounds")
set_source_files_properties(haller_blob.S PROPERTIES
    COMPILE_DEFINITIONS "HALLER_BLOB_PATH=\"${CMAKE_CURRENT_LIST_DIR}/haller_pie.bin\""
    OBJECT_DEPENDS "${CMAKE_CURRENT_LIST_DIR}/haller_pie.bin")
target_compile_options(${COMPONENT_LIB} PRIVATE -ffp-contract=off $<$<COMPILE_LANGUAGE:CXX>:-fexceptions>)
include(${CMAKE_CURRENT_LIST_DIR}/haller_config.cmake)
target_compile_definitions(${COMPONENT_LIB} PRIVATE ${HALLER_ESP_BOARD_DEFINITIONS})

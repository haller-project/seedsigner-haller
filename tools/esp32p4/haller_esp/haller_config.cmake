# Build options of the engine Haller on the ESP32-P4, shared by the
# firmware (CMakeLists.txt of the component) and an emulator of the board on a PC (MicroPython unix port). None changes a
# result: the readings are meant to be those of x86 bit for bit (compared on the demo pages); a photo that needs more
# memory fails to read (HallerError), it is never read otherwise.
# Board (HALLER_ESP_BOARD_DEFINITIONS): the vector path of the ESP32-P4 (PIE, chosen by the compiler flag
# __riscv_xespv) on the two cores (HW_PARALLEL: hw_parallel2 of haller_board.c); its reordered copies of the
# weights (1.72 MB) are written once into the blob of the firmware (haller_pie.bin, pie_blob.sh) and read there in place
# (HW_PIE_PACKS of the engine). The FPU of the
# ESP32-P4 has no double: HW_FLOAT_BOX (box means on an integral image in integers) and HW_FLOAT_CROP=2 (rectified
# crops in float with a bound on the error and a fallback to double) avoid most of the double arithmetic left,
# with the same bits (2026-12-11); not on the Raspberry Pi, whose FPU has double (HW_FLOAT_CROP slows it down).
# Emulator (HALLER_ESP_EMULATOR_DEFINITIONS, x86 and WebAssembly):
#   HW_GENERIC              portable C (no x86 vector code, no ARM instructions)
#   HW_UNPACKED             the weights read in place, no reordered copy (1.5 MB)
# Both:
#   HW_HOST_CRYPTO          no cryptography of its own: the fingerprint comes from embit (haller_set_fingerprint);
#                           without effect since the engine holds no cryptography (2026-12-04), kept for older trees
#   HW_DETECTOR_BAND_ROWS   the detector by bands of 32 rows: 3.7 MB of work instead of 10.1 MB
#   HW_BOX_CAPACITY         4096 boxes per photo (at most 1 710 measured at 960 x 1280 on 203 pages)
#   MEMO_BYTES              cache of the outputs of the networks: 640 KiB (smaller only slows down)
#   SCRATCH_BYTES           work of one call: 4 MiB (detector by bands 3.64 MB; the ink of a line, up to 4 MiB)
#   SEARCH_BYTES            objects of the photo besides 4 bytes per pixel, at least (the check of haller_read on the
#                           size of the block): 3 MiB
#   HALLER_MEMORY_BYTES     the block of a reading: 13 MiB (13.6 MB), so 8.4 MiB for the objects of the photo; at most
#                           6.85 MiB measured on 203 pages at 960 x 1280 since the objects are given back or made
#                           compact once dead (up to 15 MiB before); held only during
#                           the reading, with the photo (1.2 MB)
set(HALLER_ESP_DEFINITIONS
    HW_HOST_CRYPTO=1 HW_DETECTOR_BAND_ROWS=32 HW_BOX_CAPACITY=4096
    MEMO_BYTES=655360 SCRATCH_BYTES=4194304 SEARCH_BYTES=3145728 HALLER_MEMORY_BYTES=13631488)
set(HALLER_ESP_BOARD_DEFINITIONS ${HALLER_ESP_DEFINITIONS} HW_PARALLEL=1 HW_FLOAT_BOX=1 HW_FLOAT_CROP=2)
set(HALLER_ESP_EMULATOR_DEFINITIONS ${HALLER_ESP_DEFINITIONS} HW_GENERIC=1 HW_UNPACKED=1)

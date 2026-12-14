/* Weights blob of the engine Haller (haller.bin, seedsigner.helpers.haller.blob), embedded in the firmware and read
 * in place: haller_model_open requires 16-byte alignment, which EMBED_FILES does not give. */
    .section .rodata.haller_blob, "a"
    .balign 16
    .global haller_blob
haller_blob:
    .incbin HALLER_BLOB_PATH
    .global haller_blob_end
haller_blob_end:
    .section .note.GNU-stack, "", %progbits

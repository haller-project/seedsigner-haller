/* Emulator: bounded "PSRAM" heap (emu_heap.c). MALLOC_CAP_SPIRAM allocations, and by default all
 * heap_caps_* allocations, are counted against a budget that reproduces the free PSRAM of the board
 * (EMU_PSRAM_BYTES, 18.2 MB by default: measured at idle on 2026-12-02). MALLOC_CAP_INTERNAL: malloc, not counted. */
#pragma once
#include <stddef.h>
#include <stdint.h>
#define MALLOC_CAP_EXEC     (1 << 0)
#define MALLOC_CAP_32BIT    (1 << 1)
#define MALLOC_CAP_8BIT     (1 << 2)
#define MALLOC_CAP_DMA      (1 << 3)
#define MALLOC_CAP_SPIRAM   (1 << 10)
#define MALLOC_CAP_INTERNAL (1 << 11)
#define MALLOC_CAP_DEFAULT  (1 << 12)
#ifdef __cplusplus
extern "C" {
#endif
void *heap_caps_malloc(size_t size, uint32_t caps);
void *heap_caps_calloc(size_t n, size_t size, uint32_t caps);
void *heap_caps_aligned_alloc(size_t align, size_t size, uint32_t caps);
void *heap_caps_aligned_calloc(size_t align, size_t n, size_t size, uint32_t caps);
void *heap_caps_realloc(void *p, size_t size, uint32_t caps);
void heap_caps_free(void *p);
void heap_caps_aligned_free(void *p);
size_t heap_caps_get_free_size(uint32_t caps);
size_t heap_caps_get_minimum_free_size(uint32_t caps);
size_t heap_caps_get_largest_free_block(uint32_t caps);
size_t heap_caps_get_total_size(uint32_t caps);
#ifdef __cplusplus
}
#endif

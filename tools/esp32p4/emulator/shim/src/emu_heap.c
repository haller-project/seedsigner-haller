/*
 * PC emulator of the ESP32-P4 application: bounded "PSRAM" heap.
 *
 * heap_caps_* allocations requested with MALLOC_CAP_SPIRAM or MALLOC_CAP_DEFAULT, and the areas added to the
 * MicroPython heap (MP_PLAT_ALLOC_HEAP, a growable heap as on the board), are counted against a budget:
 * EMU_PSRAM_BYTES (default 18 200 000 bytes, free PSRAM measured at idle on the board on 2026-12-02). An
 * allocation that would exceed the budget fails (NULL), as heap_caps_malloc does on the board. No fragmentation:
 * the largest free block is the rest of the budget.
 *
 * The MicroPython heap of the emulator is 64-bit (objects twice as large as on 32-bit RISC-V): its areas
 * are counted multiplied by EMU_PY_HEAP_SCALE (default 0.5), an estimate of their size on the board.
 * MALLOC_CAP_INTERNAL: plain malloc, not counted (the internal RAM of the board is not simulated).
 */
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "esp_heap_caps.h"
#include "emu.h"

typedef struct {
    void *base;       /* pointer returned by malloc */
    size_t counted;   /* bytes counted in the budget */
    uint64_t magic;
} hdr_t;
#define MAGIC 0x50535241u   /* "PSRA" */

static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
static size_t budget, used, peak;
static int ready;
static double py_scale = 0.5;

static void init_budget(void)
{
    if (ready)
        return;
    const char *b = getenv("EMU_PSRAM_BYTES");
    budget = b ? (size_t)strtoull(b, NULL, 10) : 18200000u;
    const char *s = getenv("EMU_PY_HEAP_SCALE");
    if (s)
        py_scale = atof(s);
    ready = 1;
}

static int counted_caps(uint32_t caps)
{
    return !(caps & MALLOC_CAP_INTERNAL) || (caps & MALLOC_CAP_SPIRAM);
}

static void *alloc_counted(size_t align, size_t size, size_t counted, int zero)
{
    if (align < 16)
        align = 16;
    pthread_mutex_lock(&mu);
    init_budget();
    if (used + counted > budget) {
        pthread_mutex_unlock(&mu);
        emu_log('W', "emu_heap", "simulated PSRAM exhausted: %zu bytes requested, %zu free of %zu", counted,
                budget - used, budget);
        return NULL;
    }
    used += counted;
    if (used > peak)
        peak = used;
    pthread_mutex_unlock(&mu);
    const size_t pad = sizeof(hdr_t) + align;
    uint8_t *raw = zero ? calloc(1, size + pad) : malloc(size + pad);
    if (!raw) {
        pthread_mutex_lock(&mu);
        used -= counted;
        pthread_mutex_unlock(&mu);
        return NULL;
    }
    uintptr_t p = ((uintptr_t)raw + sizeof(hdr_t) + align - 1) & ~(uintptr_t)(align - 1);
    hdr_t *h = (hdr_t *)p - 1;
    h->base = raw;
    h->counted = counted;
    h->magic = MAGIC;
    return (void *)p;
}

static void *alloc_caps(size_t align, size_t size, uint32_t caps, int zero)
{
    if (!counted_caps(caps))
        return alloc_counted(align, size, 0, zero);
    return alloc_counted(align, size, size, zero);
}

void *heap_caps_malloc(size_t size, uint32_t caps) { return alloc_caps(16, size, caps, 0); }
void *heap_caps_calloc(size_t n, size_t size, uint32_t caps) { return alloc_caps(16, n * size, caps, 1); }
void *heap_caps_aligned_alloc(size_t align, size_t size, uint32_t caps) { return alloc_caps(align, size, caps, 0); }
void *heap_caps_aligned_calloc(size_t align, size_t n, size_t size, uint32_t caps)
{
    return alloc_caps(align, n * size, caps, 1);
}

void heap_caps_free(void *p)
{
    if (!p)
        return;
    hdr_t *h = (hdr_t *)p - 1;
    if (h->magic != MAGIC)
        abort();   /* pointer not returned by heap_caps_*: caller error */
    h->magic = 0;
    pthread_mutex_lock(&mu);
    used -= h->counted;
    pthread_mutex_unlock(&mu);
    free(h->base);
}
void heap_caps_aligned_free(void *p) { heap_caps_free(p); }

void *heap_caps_realloc(void *p, size_t size, uint32_t caps)
{
    if (!p)
        return heap_caps_malloc(size, caps);
    hdr_t *h = (hdr_t *)p - 1;
    if (h->counted && size <= h->counted) {
        /* shrink in place, as the ESP-IDF heap (TLSF) does: the end of the block is returned to the budget */
        pthread_mutex_lock(&mu);
        used -= h->counted - size;
        pthread_mutex_unlock(&mu);
        h->counted = size;
        return p;
    }
    void *q = heap_caps_malloc(size, caps);
    if (!q)
        return NULL;
    /* the original size is unknown if not counted: copy at most the new size, bounded by the old one
     * when it is known */
    size_t old = h->counted ? h->counted : size;
    memcpy(q, p, old < size ? old : size);
    heap_caps_free(p);
    return q;
}

size_t heap_caps_get_free_size(uint32_t caps)
{
    (void)caps;
    pthread_mutex_lock(&mu);
    init_budget();
    size_t f = budget - used;
    pthread_mutex_unlock(&mu);
    return f;
}
size_t heap_caps_get_largest_free_block(uint32_t caps) { return heap_caps_get_free_size(caps); }
size_t heap_caps_get_minimum_free_size(uint32_t caps)
{
    (void)caps;
    pthread_mutex_lock(&mu);
    init_budget();
    size_t f = budget - peak;
    pthread_mutex_unlock(&mu);
    return f;
}
size_t heap_caps_get_total_size(uint32_t caps)
{
    (void)caps;
    pthread_mutex_lock(&mu);
    init_budget();
    pthread_mutex_unlock(&mu);
    return budget;
}

/* ---------- MicroPython heap (MP_PLAT_ALLOC_HEAP, gc_get_max_new_split) */

void *emu_py_heap_alloc(size_t size)
{
    pthread_mutex_lock(&mu);
    init_budget();
    const double sc = py_scale;
    pthread_mutex_unlock(&mu);
    return alloc_counted(16, size, (size_t)(size * sc), 0);
}

void emu_py_heap_free(void *p) { heap_caps_free(p); }

size_t emu_py_max_new_split(void)
{
    pthread_mutex_lock(&mu);
    init_budget();
    const size_t f = budget - used;
    const double sc = py_scale > 0 ? py_scale : 1.0;
    pthread_mutex_unlock(&mu);
    return (size_t)(f / sc);
}

void emu_heap_stats(size_t *total, size_t *in_use, size_t *peak_use)
{
    pthread_mutex_lock(&mu);
    init_budget();
    *total = budget;
    *in_use = used;
    *peak_use = peak;
    pthread_mutex_unlock(&mu);
}

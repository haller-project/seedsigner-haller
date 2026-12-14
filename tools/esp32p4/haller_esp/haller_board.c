/*
 * Reading of a handwritten seed in the SeedSigner application of the ESP32-P4: memory of the board
 * (haller_board.h). The weights are read in place from the blob of the firmware (haller_blob.S, haller_pie.bin),
 * their copies reordered for the vector path included (entry "pie.packs"): the memory of the model holds
 * its storage only (1.72 MB before, when the copies were written at each reading). It is taken for one reading or
 * one correction and given back after it. HW_PARALLEL: the second core computes half of the rows of the networks
 * during a reading (hw_parallel2).
 *
 * Order of the allocations (PSRAM, about 20 MB free out of 26 MB, the block of a reading 13.6 MB in one piece): the
 * gray photo is taken before the camera starts, and the still of the camera is copied into it then freed with the
 * other buffers of the camera. The still is allocated among the buffers of the preview, anywhere in the free memory:
 * kept as the photo, it split the largest free block, and from the second reading of a start the block of the
 * reading no longer fitted (9.7 MB for 13.6 MB, with 19 MB free). A reading takes the whole largest free block (its
 * block, then the memory of the model at its end), but READING_RESERVE bytes (4 MiB) left elsewhere when the largest
 * free block allows it (1 MiB before, 0.6 to 0.8 MB left to the application): what the application
 * allocates during the reading goes to the other free blocks, not next to the block of the reading, and the largest
 * free block is whole again once the reading is wiped. Taking only the bytes needed left the rest of that free block
 * to these allocations, which then bounded it to the size of the block of the reading. The memory of the reading is
 * taken as soon as the camera is stopped (hb_take_photo), before the reading screen is drawn.
 */
#include <math.h>
#include <string.h>

#include "camera_entropy.h"
#include "esp_heap_caps.h"
#include "haller_board.h"
#include "harness.h"   /* hw_homography */
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "freertos/task.h"

/* camera_entropy.cpp, additions of patch_camera.py */
void cam_entropy_set_still_size(uint32_t w, uint32_t h);
uint8_t *cam_entropy_stop_keep_still(size_t *len, uint32_t *w, uint32_t *h);
bool cam_entropy_still_latched(void);

extern const uint8_t haller_blob[], haller_blob_end[];

#define CROP_MAX_WIDTH 640     /* a crop larger than this is scaled down, for the memory of the review */
#define CROP_MAX_HEIGHT 200

static haller_model *model;
static void *model_memory;
static size_t model_size;
static int model_owned;         /* model_memory was taken by open_model (else: the end of the memory of a reading) */

/* free bytes left outside the memory of a reading when the largest free block allows it (the application allocates
   there during the reading: tables of MicroPython, LVGL, crops of the words); never at the cost of the reading */
#define READING_RESERVE ((size_t)4 << 20)
static uint8_t *photo;          /* gray, HB_PHOTO_WIDTH x HB_PHOTO_HEIGHT, or NULL */
static uint8_t *target;         /* the gray photo of the next capture, taken before the camera starts, or NULL */

static void *take(size_t size)
{
    return heap_caps_aligned_alloc(16, size, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
}

static void clear_and_free(void *p, size_t size)
{
    if (!p)
        return;
    /* wide stores (memset), kept by the barrier although the memory is not read again */
    memset(p, 0, size);
    __asm__ __volatile__("" : : "r"(p) : "memory");
    heap_caps_free(p);
}

static size_t model_bytes(void)
{
    return haller_model_memory_size(haller_blob, (size_t)(haller_blob_end - haller_blob));
}

/* the model on `memory` (model_bytes(), 16-byte aligned), or on memory of its own when NULL */
static int open_model(void *memory)
{
    if (model)
        return HALLER_OK;
    const size_t blob = (size_t)(haller_blob_end - haller_blob);
    model_size = haller_model_memory_size(haller_blob, blob);
    if (!model_size)
        return HALLER_ERR_MODEL;
    model_owned = !memory;
    model_memory = memory ? memory : take(model_size);
    if (!model_memory)
        return HALLER_ERR_MEMORY;
    const int e = haller_model_open(&model, haller_blob, blob, model_memory, model_size);
    if (e) {
        if (model_owned)
            heap_caps_free(model_memory);
        model_memory = NULL;
        model = NULL;
    }
    return e;
}

/* nothing of the model is kept between two calls: its memory cleared (and freed when it is its own) */
static void close_model(void)
{
    if (model_memory) {
        memset(model_memory, 0, model_size);
        __asm__ __volatile__("" : : "r"(model_memory) : "memory");
        if (model_owned)
            heap_caps_free(model_memory);
    }
    model_memory = NULL;
    model = NULL;
}

#if defined(HW_PARALLEL)
/* the second core: fn(ctx, 1) on the other core while the caller runs fn(ctx, 0); a task of its own for a reading
 * (WORKER_STACK bytes in the internal RAM), at the priority of the reading, deleted after it */
#define WORKER_STACK 8192
static TaskHandle_t worker;
static SemaphoreHandle_t job_go, job_done;
static void (*job_fn)(void *, int);
static void *job_ctx;
static volatile int worker_quit;

static void worker_task(void *arg)
{
    (void)arg;
    for (;;) {
        xSemaphoreTake(job_go, portMAX_DELAY);
        if (worker_quit)
            break;
        job_fn(job_ctx, 1);
        xSemaphoreGive(job_done);
    }
    xSemaphoreGive(job_done);
    for (;;)   /* deleted by stop_worker */
        vTaskSuspend(NULL);
}

void hw_parallel2(void (*fn)(void *, int), void *ctx)
{
    if (!worker) {   /* no second core: both halves here */
        fn(ctx, 0);
        fn(ctx, 1);
        return;
    }
    job_fn = fn;
    job_ctx = ctx;
    xSemaphoreGive(job_go);
    fn(ctx, 0);
    xSemaphoreTake(job_done, portMAX_DELAY);
}

static void start_worker(void)
{
    if (worker)
        return;
    if (!job_go)
        job_go = xSemaphoreCreateBinary();
    if (!job_done)
        job_done = xSemaphoreCreateBinary();
    if (!job_go || !job_done)
        return;
    worker_quit = 0;
    if (xTaskCreatePinnedToCore(worker_task, "haller_core2", WORKER_STACK, NULL, uxTaskPriorityGet(NULL), &worker,
                                xPortGetCoreID() ? 0 : 1) != pdPASS)
        worker = NULL;
}

static void stop_worker(void)
{
    if (!worker)
        return;
    worker_quit = 1;
    xSemaphoreGive(job_go);
    xSemaphoreTake(job_done, portMAX_DELAY);
    vTaskDelete(worker);
    worker = NULL;
}
#else
static void start_worker(void) {}
static void stop_worker(void) {}
#endif

void hb_second_core(int on)
{
    if (on)
        start_worker();
    else
        stop_worker();
}

/* The memory of the next reading, taken by hb_take_photo as soon as the buffers of the camera are freed, before the
 * application draws the reading screen: drawn first, its small objects (LVGL, a few hundred bytes each) went to the
 * start of the free memory the buffers left and split it (largest free block 4.8 MB for 13.6 MB needed).
 * Used by hb_read, else given back by hb_drop_photo (nothing written). */
static uint8_t *reserved;
static size_t reserved_size;
static int wipe_running(void);

/* the whole largest free block but READING_RESERVE bytes left elsewhere, at least the bytes a reading needs (its block,
   16-byte aligned, then the memory of the model: its storage only, the reordered weights being read in place in the
   blob, entry "pie.packs"); NULL if the largest free block is too small */
static uint8_t *take_reading_memory(size_t *taken)
{
    const uint32_t caps = MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT;
    const size_t size = hb_read_memory(), need = ((size + 15) & ~(size_t)15) + model_bytes() + 16;
    const size_t free_bytes = heap_caps_get_free_size(caps), largest = heap_caps_get_largest_free_block(caps);
    const size_t others = free_bytes - largest;
    size_t whole = largest;
    if (others < READING_RESERVE)
        whole = largest > READING_RESERVE - others ? largest - (READING_RESERVE - others) : 0;
    if (whole < need)
        whole = need;   /* less left outside: still read */
    uint8_t *memory = largest >= need ? heap_caps_malloc(whole, caps) : NULL;
    *taken = memory ? whole : 0;
    return memory;
}

static void reserve_reading(void)
{
    if (!reserved && !wipe_running())
        reserved = take_reading_memory(&reserved_size);
}

static void unreserve_reading(void)
{
    heap_caps_free(reserved);   /* nothing written */
    reserved = NULL;
    reserved_size = 0;
}

/* Small free blocks for the small objects of the preview. The buffers of the camera are aligned
 * (heap_caps_aligned_alloc, 64 or 128 bytes): the heap leaves a free block of 16 to 144 bytes before each of them.
 * The small objects allocated while the camera starts and runs (LVGL, 20 to 900 bytes, kept after it) go to the
 * smallest free block that holds them: these gaps, between the buffers. Once the camera stopped, they stayed in the
 * middle of the memory it freed and split it (largest free block 4.8 to 9.7 MB for 13.6 MB; the layout of
 * the production happened to keep smaller free blocks elsewhere). Before the camera starts, hb_request_still makes
 * free blocks of every small size (SMALL_SIZES, FRAGMENTS of each), kept apart by pins, in the nursery: these small
 * objects then go there, whatever the moment of their allocation. The pins are freed at the next request. */
#define NURSERY ((size_t)128 << 10)
#define FRAGMENTS 4
#define SMALL_STEP 8
#define SMALL_SIZES 20      /* 8 to 160 bytes */
static void *pins[FRAGMENTS * SMALL_SIZES];

static void make_small_blocks(void)
{
    void *frag[FRAGMENTS * SMALL_SIZES];
    for (int i = 0; i < FRAGMENTS * SMALL_SIZES; i++) {
        heap_caps_free(pins[i]);
        pins[i] = NULL;
    }
    for (int i = 0; i < FRAGMENTS * SMALL_SIZES; i++) {
        frag[i] = heap_caps_malloc((size_t)(i % SMALL_SIZES + 1) * SMALL_STEP, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
        pins[i] = heap_caps_malloc(4, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    }
    for (int i = 0; i < FRAGMENTS * SMALL_SIZES; i++)
        heap_caps_free(frag[i]);
}

void hb_request_still(void)
{
    cam_entropy_set_still_size(HB_PHOTO_WIDTH, HB_PHOTO_HEIGHT);
    /* before the buffers of the camera: at the start of a free block, not between them (NULL: the still is kept);
       before it, a free block of NURSERY bytes holding the small free blocks of make_small_blocks, where the small
       objects allocated while the camera runs or stops go, and the objects of the reading screen */
    if (!target) {
        void *nursery = take(NURSERY);
        target = take((size_t)HB_PHOTO_WIDTH * HB_PHOTO_HEIGHT);
        heap_caps_free(nursery);
        make_small_blocks();   /* in the nursery, the smallest free block */
    }
}

int hb_photo_ready(void)
{
    return cam_entropy_still_latched() ? 1 : 0;
}

int hb_take_photo(void)
{
    clear_and_free(photo, (size_t)HB_PHOTO_WIDTH * HB_PHOTO_HEIGHT);   /* the photo before, not the target */
    photo = NULL;
    size_t len = 0;
    uint32_t w = 0, h = 0;
    uint8_t *still = cam_entropy_stop_keep_still(&len, &w, &h);
    const size_t pixels = (size_t)HB_PHOTO_WIDTH * HB_PHOTO_HEIGHT;
    if (!still)
        return -1;
    if (w != HB_PHOTO_WIDTH || h != HB_PHOTO_HEIGHT || len < 2 * pixels) {
        clear_and_free(still, len);
        return -1;
    }
    /* RGB565 to gray, into the photo taken before the camera, or in place (pixel i, bytes 2i and 2i + 1, is read
       before byte i <= 2i is written), as Pillow's convert("L") of the 8-bit components: the gray the engine was
       measured on */
    uint8_t *gray = target ? target : still;
    target = NULL;
    const uint16_t *p = (const uint16_t *)still;
    for (size_t i = 0; i < pixels; i++) {
        const uint16_t v = p[i];
        const uint32_t r5 = (v >> 11) & 0x1F, g6 = (v >> 5) & 0x3F, b5 = v & 0x1F;
        const uint32_t r = (r5 << 3) | (r5 >> 2), g = (g6 << 2) | (g6 >> 4), b = (b5 << 3) | (b5 >> 2);
        gray[i] = (uint8_t)((r * 19595 + g * 38470 + b * 7471 + 0x8000) >> 16);
    }
    if (gray != still) {
        clear_and_free(still, len);
        photo = gray;
        reserve_reading();
        return 0;
    }
    memset(still + pixels, 0, len - pixels);
    /* the second half released (in place: the heap of ESP-IDF shrinks a block where it is) */
    uint8_t *shrunk = heap_caps_realloc(still, pixels, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    photo = shrunk ? shrunk : still;
    reserve_reading();
    return 0;
}

const uint8_t *hb_photo(int *width, int *height)
{
    if (width)
        *width = HB_PHOTO_WIDTH;
    if (height)
        *height = HB_PHOTO_HEIGHT;
    return photo;
}

uint8_t *hb_new_photo(void)
{
    hb_drop_photo();
    photo = take((size_t)HB_PHOTO_WIDTH * HB_PHOTO_HEIGHT);
    return photo;
}

void hb_drop_photo(void)
{
    clear_and_free(photo, (size_t)HB_PHOTO_WIDTH * HB_PHOTO_HEIGHT);
    photo = NULL;
    heap_caps_free(target);   /* never written */
    target = NULL;
    unreserve_reading();
}

size_t hb_read_memory(void)
{
#ifdef HALLER_MEMORY_BYTES
    return HALLER_MEMORY_BYTES;
#else
    return haller_memory_size(HB_PHOTO_WIDTH, HB_PHOTO_HEIGHT);
#endif
}

/* the size of a word on the photo (mean of its opposite sides), as the reader read it, bounded for the display */
static void crop_size(const haller_word *w, int *width, int *height)
{
    const haller_point *q = w->outline;
    const float cw = (hypotf(q[1].x - q[0].x, q[1].y - q[0].y) + hypotf(q[2].x - q[3].x, q[2].y - q[3].y)) / 2;
    const float ch = (hypotf(q[3].x - q[0].x, q[3].y - q[0].y) + hypotf(q[2].x - q[1].x, q[2].y - q[1].y)) / 2;
    float s = 1;
    if (cw > CROP_MAX_WIDTH)
        s = CROP_MAX_WIDTH / cw;
    if (ch * s > CROP_MAX_HEIGHT)
        s = CROP_MAX_HEIGHT / ch;
    *width = cw * s < 4 ? 4 : (int)lroundf(cw * s);
    *height = ch * s < 4 ? 4 : (int)lroundf(ch * s);
}

/* The crop of a word for the screen: the transform of haller_word_image (perspective, bilinear, the paper outside the
 * photo) in single precision. haller_word_image computes it in double, as Pillow does, which the ESP32-P4 emulates
 * (about 0.2 s per word); a crop is only displayed, the reading does not depend on it. */
static int display_crop(const haller_word *word, uint8_t *out, int ow, int oh)
{
    double src[8], dst[8] = {0, 0, ow, 0, ow, oh, 0, oh}, d[8];
    for (int j = 0; j < 4; j++)
        src[2 * j] = word->outline[j].x, src[2 * j + 1] = word->outline[j].y;
    if (hw_homography(src, dst, d))
        return HALLER_ERR_ARGUMENT;
    float a[8];
    for (int j = 0; j < 8; j++)
        a[j] = (float)d[j];
    const int w = HB_PHOTO_WIDTH, h = HB_PHOTO_HEIGHT;
    for (int y = 0; y < oh; y++) {
        const float yi = y + 0.5f;
        for (int x = 0; x < ow; x++) {
            const float xi = x + 0.5f, q = a[6] * xi + a[7] * yi + 1.0f;
            float xin = (a[0] * xi + a[1] * yi + a[2]) / q, yin = (a[3] * xi + a[4] * yi + a[5]) / q;
            uint8_t *o = out + (size_t)y * ow + x;
            if (!(xin >= 0.0f && xin < w && yin >= 0.0f && yin < h)) {
                *o = word->paper;
                continue;
            }
            xin -= 0.5f;
            yin -= 0.5f;
            const int xx = (int)floorf(xin), yy = (int)floorf(yin);
            const float dx = xin - xx, dy = yin - yy;
            const int x0 = xx < 0 ? 0 : xx, x1 = xx + 1 < w ? xx + 1 : w - 1;
            const int y0 = yy < 0 ? 0 : yy, y1 = yy + 1 < h ? yy + 1 : h - 1;
            const uint8_t *r0 = photo + (size_t)y0 * w, *r1 = photo + (size_t)y1 * w;
            const float v1 = r0[x0] + (r0[x1] - r0[x0]) * dx, v2 = r1[x0] + (r1[x1] - r1[x0]) * dx;
            *o = (uint8_t)(v1 + (v2 - v1) * dy);
        }
    }
    return HALLER_OK;
}

/* The wipe of the block of a reading, after it, off its time: a task of the lowest priority on the other core clears
 * what the reading wrote (haller_wipe) and frees the block, while the crops are made and the result is shown. The
 * semaphore `no_block` is given while no block of a reading is held: hb_read and hb_settle take it first, so that a
 * reading or the end of the flow waits for the wipe of the reading before. */
#define WIPE_STACK 3072
static SemaphoreHandle_t no_block;
static haller_ctx *wipe_ctx;
static uint8_t *wipe_block;

static void wipe_now(void)
{
    if (wipe_ctx)
        haller_wipe(wipe_ctx);
    heap_caps_free(wipe_block);   /* cleared by haller_wipe */
    wipe_ctx = NULL;
    wipe_block = NULL;
    xSemaphoreGive(no_block);
}

static void wipe_task(void *arg)
{
    (void)arg;
    wipe_now();
    vTaskDelete(NULL);
}

static int wait_for_wipe(void)
{
    if (!no_block) {
        no_block = xSemaphoreCreateBinary();
        if (!no_block)
            return HALLER_ERR_MEMORY;
        xSemaphoreGive(no_block);
    }
    xSemaphoreTake(no_block, portMAX_DELAY);
    return HALLER_OK;
}

/* a wipe still running (the block of the reading before not given back yet) */
static int wipe_running(void)
{
    if (!no_block)
        return 0;
    if (xSemaphoreTake(no_block, 0) != pdTRUE)
        return 1;
    xSemaphoreGive(no_block);
    return 0;
}

static void wipe_later(haller_ctx *ctx, uint8_t *block)
{
    wipe_ctx = ctx;
    wipe_block = block;
    if (xTaskCreatePinnedToCore(wipe_task, "haller_wipe", WIPE_STACK, NULL, tskIDLE_PRIORITY + 1, NULL,
                                xPortGetCoreID() ? 0 : 1) != pdPASS)
        wipe_now();   /* no task: the wipe now, in the time of the reading */
}

void hb_settle(void)
{
    if (wait_for_wipe() == HALLER_OK)
        xSemaphoreGive(no_block);
}

int hb_read(haller_progress_fn progress, void *progress_user, haller_fingerprint_fn fingerprint,
            void *fingerprint_user, hb_crop_fn crops, void *crops_user, haller_result *out)
{
    if (!photo)
        return HALLER_ERR_ARGUMENT;
    int e = wait_for_wipe();
    if (e) {
        hb_drop_photo();
        return e;
    }
    /* the memory of the reading, taken with the photo (hb_take_photo) or now (a photo of hb_new_photo): the block of
       the reading at its start, the memory of the model after it */
    const size_t size = hb_read_memory(), at_model = (size + 15) & ~(size_t)15;
    size_t whole = reserved_size;
    uint8_t *memory = reserved ? reserved : take_reading_memory(&whole);
    reserved = NULL;
    reserved_size = 0;
    uint8_t *block = memory ? (uint8_t *)(((uintptr_t)memory + 15) & ~(uintptr_t)15) : NULL;
    e = block ? open_model(block + at_model) : HALLER_ERR_MEMORY;
    if (e && memory) {
        heap_caps_free(memory);   /* nothing written */
        memory = block = NULL;
    }
    haller_ctx *ctx = NULL;
    if (!e)
        e = haller_init(&ctx, model, block, size);
    if (!e) {
        haller_set_fingerprint(ctx, fingerprint, fingerprint_user);
        start_worker();
        e = haller_read(ctx, photo, HB_PHOTO_WIDTH, HB_PHOTO_HEIGHT, HB_PHOTO_WIDTH, progress, progress_user, out);
        stop_worker();
    }
    close_model();            /* cleared before the memory of the reading is freed */
    wipe_later(ctx, memory);  /* gives no_block back once done */
    for (int k = 0; !e && crops && k < out->count; k++) {
        int w, h;
        crop_size(&out->words[k], &w, &h);
        uint8_t *crop = take((size_t)w * h);
        if (!crop) {
            e = HALLER_ERR_MEMORY;
            break;
        }
        e = display_crop(&out->words[k], crop, w, h);
        if (!e)
            crops(k, crop, w, h, crops_user);
        clear_and_free(crop, (size_t)w * h);
    }
    hb_drop_photo();
    return e;
}

/* a context for corrections, on a block of its own, for one call */
static haller_ctx *review_context(uint8_t **block)
{
    if (open_model(NULL))
        return NULL;
    *block = take(haller_review_memory_size());
    haller_ctx *ctx = NULL;
    if (*block && haller_init(&ctx, model, *block, haller_review_memory_size())) {
        heap_caps_free(*block);
        *block = NULL;
        ctx = NULL;
    }
    if (!ctx)
        close_model();
    return ctx;
}

static void end_review(haller_ctx *ctx, uint8_t *block)
{
    haller_wipe(ctx);
    heap_caps_free(block);
    close_model();
}

int hb_confirm(const haller_result *in, int position, uint16_t word, haller_result *out)
{
    uint8_t *block = NULL;
    haller_ctx *ctx = review_context(&block);
    if (!ctx)
        return HALLER_ERR_MEMORY;
    const int e = haller_confirm(ctx, in, position, word, out);
    end_review(ctx, block);
    return e;
}

int hb_choices(const haller_result *result, int position, haller_choice *out, int max)
{
    uint8_t *block = NULL;
    haller_ctx *ctx = review_context(&block);
    if (!ctx)
        return HALLER_ERR_MEMORY;
    const int n = haller_choices(ctx, result, position, out, max);
    end_review(ctx, block);
    return n;
}

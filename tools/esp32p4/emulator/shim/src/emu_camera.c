/*
 * PC emulator of the ESP32-P4 application: the core of esp-camera-pipeline replaced by a supplied photo.
 *
 * Photo: EMU_DIR/camera.rgb565, native RGB565 of 960 x 1280 (full field of the OV5647 sensor in screen
 * orientation, the still size used by the handwriting reader), prepared by the supervisor (emulator.py) and
 * reloaded when the file changes. Without a file: grey test pattern.
 *   - preview: central square of the photo (960 x 960) reduced by averaging to the display square (480 x 480),
 *     shown in an lv_image child of the camera screen, 30 frames/s (generation number incremented at each frame,
 *     stopped during a freeze);
 *   - high-resolution still (request_still / lock_still): still_width x still_height requested by camera_entropy,
 *     cropped at the center of the photo without scaling (as the second PPA pass of the board does: central square
 *     of 960 of the original firmware, or full field 960 x 1280 of the handwriting reader), copied to the pipeline buffer.
 * PSRAM: EMU_CAM_PSRAM_BYTES (default 16 700 000 bytes) is the PSRAM used by the running camera on the board on
 * 2026-12-02 with the 960 x 1280 still, still buffer and consumer lock included. The rest of the camera chain
 * (sensor, ISP) is derived from it for this reference still; the pipeline reserves this rest, the two preview
 * images and the still buffer at its real size; the lock (real size) is allocated by cam_pipeline_entropy.c,
 * compiled unchanged. With the square of 960 of the original firmware, the camera therefore uses 2 x 0.61 MB less.
 */
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "emu.h"
#include "esp_cam_pipeline.h"
#include "esp_heap_caps.h"
#include "esp_lvgl_port.h"
#include "freertos/task.h"
#include "lvgl.h"

#define PW 960
#define PH 1280
#define REF_STILL ((long long)960 * 1280 * 2)   /* still of the board measurement (2026-12-02) */

struct cam_pipeline {
    cam_pipeline_config_t cfg;
    uint32_t dw, dh;               /* preview square */
    uint16_t *photo;               /* full photo (PW x PH), copy of the file */
    uint16_t *front;               /* preview frame given to consumers */
    uint16_t *shown;               /* preview frame displayed (lv_image) */
    uint8_t *still;                /* high-resolution still buffer */
    uint32_t sw, sh;               /* high-resolution still size */
    void *reserve;                 /* PSRAM of the rest of the board camera chain */
    lv_image_dsc_t dsc;
    lv_obj_t *img;
    uint32_t gen;
    int frozen, still_req, still_ready, closing;
    long long mtime;
    pthread_mutex_t mu;
    pthread_t th;
};

static long long file_mtime(const char *p)
{
    struct stat st;
    if (stat(p, &st))
        return -1;
    return (long long)st.st_mtim.tv_sec * 1000000000LL + st.st_mtim.tv_nsec;
}

static void load_photo(struct cam_pipeline *c)
{
    char path[512];
    snprintf(path, sizeof path, "%s/camera.rgb565", emu_dir());
    const long long m = file_mtime(path);
    if (m == c->mtime)
        return;
    c->mtime = m;
    FILE *f = m < 0 ? NULL : fopen(path, "rb");
    size_t n = 0;
    if (f) {
        n = fread(c->photo, 2, (size_t)PW * PH, f);
        fclose(f);
    }
    if (n != (size_t)PW * PH) {
        for (size_t i = 0; i < (size_t)PW * PH; i++)
            c->photo[i] = ((i / PW / 80 + i % PW / 80) & 1) ? 0x8410 : 0x6B4D;   /* test pattern */
        if (m >= 0)
            emu_log('W', "emu_camera", "%s: unexpected size (%zu pixels)", path, n);
    }
    emu_event("{\"ev\":\"camera_photo\"}");
}

/* central square of the photo -> preview dw x dh, average of the covered pixels per component */
static void make_preview(struct cam_pipeline *c, uint16_t *out)
{
    const int side = PW < PH ? PW : PH, ox = (PW - side) / 2, oy = (PH - side) / 2;
    for (uint32_t y = 0; y < c->dh; y++) {
        const int y0 = oy + (int)(y * side / c->dh), y1 = oy + (int)((y + 1) * side / c->dh);
        for (uint32_t x = 0; x < c->dw; x++) {
            const int x0 = ox + (int)(x * side / c->dw), x1 = ox + (int)((x + 1) * side / c->dw);
            uint32_t r = 0, g = 0, b = 0, k = 0;
            for (int yy = y0; yy < y1; yy++)
                for (int xx = x0; xx < x1; xx++) {
                    const uint16_t v = c->photo[(size_t)yy * PW + xx];
                    r += v >> 11;
                    g += (v >> 5) & 63;
                    b += v & 31;
                    k++;
                }
            if (!k)
                k = 1;
            out[(size_t)y * c->dw + x] = (uint16_t)(((r / k) << 11) | ((g / k) << 5) | (b / k));
        }
    }
}

static void *camera_task(void *arg)
{
    struct cam_pipeline *c = arg;
    while (!c->closing) {
        pthread_mutex_lock(&c->mu);
        if (!c->frozen) {
            load_photo(c);
            make_preview(c, c->front);
            c->gen++;
            if (c->still_req) {
                const uint32_t ox = (PW - c->sw) / 2, oy = (PH - c->sh) / 2;
                for (uint32_t y = 0; y < c->sh; y++)
                    memcpy(c->still + (size_t)y * c->sw * 2, c->photo + (size_t)(oy + y) * PW + ox, (size_t)c->sw * 2);
                c->still_req = 0;
                c->still_ready = 1;
            }
            pthread_mutex_unlock(&c->mu);
            if (lvgl_port_lock(0)) {
                memcpy(c->shown, c->front, (size_t)c->dw * c->dh * 2);
                if (c->img)
                    lv_obj_invalidate(c->img);
                lvgl_port_unlock();
            }
        } else
            pthread_mutex_unlock(&c->mu);
        vTaskDelay(33);
    }
    return NULL;
}

cam_pipeline_handle_t cam_pipeline_create(const cam_pipeline_config_t *config)
{
    struct cam_pipeline *c = calloc(1, sizeof *c);
    if (!c)
        return NULL;
    c->cfg = *config;
    c->dw = config->display_width;
    c->dh = config->display_height;
    c->mtime = -2;
    pthread_mutex_init(&c->mu, NULL);
    c->sw = config->still_width;
    c->sh = config->still_height;
    if (c->sw > PW || c->sh > PH || (c->sw && !c->sh)) {
        emu_log('E', "emu_camera", "still %ux%u outside the sensor field (%dx%d)", c->sw, c->sh, PW, PH);
        pthread_mutex_destroy(&c->mu);
        free(c);
        return NULL;
    }
    const size_t photo_n = (size_t)PW * PH * 2, still_n = (size_t)c->sw * c->sh * 2, prev_n = (size_t)c->dw * c->dh * 2;
    const char *e = getenv("EMU_CAM_PSRAM_BYTES");
    const long long cam = e ? atoll(e) : 16700000LL;
    /* rest of the camera chain: board measurement minus the reference still, its lock and the two previews */
    const long long rest = cam - 2 * REF_STILL - 2 * (long long)prev_n;
    emu_log('I', "emu_camera", "high-resolution still %ux%u", c->sw, c->sh);
    c->photo = malloc(photo_n);   /* the photo stands in for the sensor: not counted */
    c->front = heap_caps_malloc(prev_n, MALLOC_CAP_SPIRAM);
    c->shown = heap_caps_malloc(prev_n, MALLOC_CAP_SPIRAM);
    c->still = config->still_width ? heap_caps_malloc(still_n, MALLOC_CAP_SPIRAM) : NULL;
    c->reserve = rest > 0 ? heap_caps_malloc((size_t)rest, MALLOC_CAP_SPIRAM) : NULL;
    if (!c->photo || !c->front || !c->shown || (config->still_width && !c->still) || (rest > 0 && !c->reserve)) {
        emu_log('E', "emu_camera", "pipeline allocation failed (simulated PSRAM)");
        cam_pipeline_destroy(c);
        return NULL;
    }
    load_photo(c);
    make_preview(c, c->front);
    memcpy(c->shown, c->front, prev_n);
    c->gen = 1;
    if (lvgl_port_lock(0)) {
        lv_obj_t *parent = config->display_parent;
        memset(&c->dsc, 0, sizeof c->dsc);
        c->dsc.header.magic = LV_IMAGE_HEADER_MAGIC;
        c->dsc.header.cf = LV_COLOR_FORMAT_RGB565;
        c->dsc.header.w = c->dw;
        c->dsc.header.h = c->dh;
        c->dsc.header.stride = c->dw * 2;
        c->dsc.data_size = prev_n;
        c->dsc.data = (const uint8_t *)c->shown;
        c->img = lv_image_create(parent);
        lv_image_set_src(c->img, &c->dsc);
        lv_obj_center(c->img);
        lvgl_port_unlock();
    }
    pthread_create(&c->th, NULL, camera_task, c);
    emu_event("{\"ev\":\"camera_start\"}");
    return c;
}

void cam_pipeline_destroy(cam_pipeline_handle_t c)
{
    if (!c)
        return;
    if (c->th) {
        c->closing = 1;
        pthread_join(c->th, NULL);
    }
    if (c->img && lvgl_port_lock(0)) {
        lv_obj_delete(c->img);
        lvgl_port_unlock();
    }
    free(c->photo);
    heap_caps_free(c->front);
    heap_caps_free(c->shown);
    heap_caps_free(c->still);
    heap_caps_free(c->reserve);
    pthread_mutex_destroy(&c->mu);
    free(c);
    emu_event("{\"ev\":\"camera_stop\"}");
}

const uint8_t *cam_pipeline_lock_frame_gen(cam_pipeline_handle_t c, uint32_t *generation)
{
    pthread_mutex_lock(&c->mu);
    if (generation)
        *generation = c->gen;
    return (const uint8_t *)c->front;   /* released by cam_pipeline_release_frame */
}

const uint8_t *cam_pipeline_lock_frame(cam_pipeline_handle_t c) { return cam_pipeline_lock_frame_gen(c, NULL); }
void cam_pipeline_release_frame(cam_pipeline_handle_t c) { pthread_mutex_unlock(&c->mu); }

void cam_pipeline_freeze(cam_pipeline_handle_t c)
{
    pthread_mutex_lock(&c->mu);
    c->frozen = 1;
    pthread_mutex_unlock(&c->mu);
}

void cam_pipeline_unfreeze(cam_pipeline_handle_t c)
{
    pthread_mutex_lock(&c->mu);
    c->frozen = 0;
    c->still_ready = 0;
    pthread_mutex_unlock(&c->mu);
}

bool cam_pipeline_still_supported(cam_pipeline_handle_t c) { return c && c->still; }

void cam_pipeline_request_still(cam_pipeline_handle_t c)
{
    pthread_mutex_lock(&c->mu);
    c->still_ready = 0;
    c->still_req = 1;
    pthread_mutex_unlock(&c->mu);
}

const uint8_t *cam_pipeline_lock_still(cam_pipeline_handle_t c)
{
    pthread_mutex_lock(&c->mu);
    const uint8_t *s = c->still_ready ? c->still : NULL;
    pthread_mutex_unlock(&c->mu);
    if (s)
        emu_event("{\"ev\":\"camera_capture\"}");
    return s;
}

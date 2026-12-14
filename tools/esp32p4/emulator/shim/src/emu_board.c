/*
 * PC emulator of the ESP32-P4 application: the board (board_common) as seen by display_manager.cpp.
 *
 *   - display: LVGL display 800 x 480 RGB565 (ST7701 480 x 800 in landscape), no window; each rendered frame is
 *     written to EMU_DIR/screen.png (20 frames/s at most, atomic write);
 *   - touch (GT911): LVGL pointer device fed by the command socket EMU_DIR/emu.sock (the supervisor emulator.py keeps ctl.sock for the app);
 *   - LVGL task (esp_lvgl_port): a thread that calls lv_timer_handler under a recursive mutex (lvgl_port_lock);
 *   - backlight, I2C, SD card LDO: not applicable.
 *
 * Socket commands (one line, reply "ok ..." or "err ..."):
 *   tap X Y                 press of 120 ms at point (X, Y) of the 800 x 480 screen
 *   press X Y | move X Y | release
 *   swipe X0 Y0 X1 Y1 MS    swipe
 *   shot                    immediate write of screen.png; returns the frame number
 *   mem                     simulated PSRAM: total, used, peak (bytes)
 *   state                   frame number, backlight, render interval
 *   quit                    end of the process
 */
#include <errno.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <zlib.h>

#include "board.h"
#include "board_backlight.h"
#include "board_config.h"
#include "board_i2c.h"
#include "board_pipeline.h"
#include "emu.h"
#include "esp_lvgl_port.h"
#include "esp_timer.h"
#include "freertos/task.h"
#include "lvgl.h"

#define DW BOARD_DISP_H_RES
#define DH BOARD_DISP_V_RES

static pthread_mutex_t lv_mu;
static uint16_t *fb, *fb_copy;
static volatile unsigned long frame_no, written_no;
static volatile int dirty;
static volatile uint32_t render_interval;
static volatile int backlight = -1;
static struct {
    int x, y, pressed;
    unsigned presses;   /* number of presses */
    int px, py;         /* point of the last press */
} touch;
static pthread_mutex_t touch_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t png_mu = PTHREAD_MUTEX_INITIALIZER;

/* ---------- miscellaneous ESP-IDF */

uint64_t emu_now_us(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    static uint64_t t0;
    const uint64_t v = (uint64_t)t.tv_sec * 1000000u + t.tv_nsec / 1000;
    if (!t0)
        t0 = v;
    return v - t0;
}

int64_t esp_timer_get_time(void) { return (int64_t)emu_now_us(); }

const char *esp_err_to_name(esp_err_t e) { return e == ESP_OK ? "ESP_OK" : "ESP_FAIL"; }

const char *emu_dir(void)
{
    const char *d = getenv("EMU_DIR");
    return d && d[0] ? d : ".";
}

void emu_log(char level, const char *tag, const char *fmt, ...)
{
    static int verbose = -1;
    if (verbose < 0) {
        const char *v = getenv("EMU_LOG");
        verbose = v && v[0] == '1';
    }
    if (!verbose && level != 'E' && level != 'W')
        return;
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "%c (%llu) %s: ", level, (unsigned long long)(emu_now_us() / 1000), tag);
    vfprintf(stderr, fmt, ap);
    fputc('\n', stderr);
    va_end(ap);
}

void emu_event(const char *json)
{
    char path[512];
    snprintf(path, sizeof path, "%s/emu_events.jsonl", emu_dir());
    FILE *f = fopen(path, "a");
    if (!f)
        return;
    fprintf(f, "{\"t\":%.3f,%s\n", (double)time(NULL), json + (json[0] == '{'));
    fclose(f);
}

void boardctrl_startup(void) {}
void board_backlight_set(int percent) { backlight = percent; }
void *board_i2c_get_handle(void) { return NULL; }
void board_set_render_interval_ms(uint32_t interval_ms) { render_interval = interval_ms; }
void board_display_partition_suspend(void) {}
void board_display_partition_resume(void) {}

cam_pipeline_config_t board_pipeline_default_config(void *display_parent, void *i2c_bus)
{
    (void)i2c_bus;
    cam_pipeline_config_t c;
    memset(&c, 0, sizeof c);
    c.display_parent = display_parent;
    c.rotation = 270;   /* board camera chain: rotation of 270° (not applicable here: the photo is already oriented) */
    return c;
}

esp_err_t board_pipeline_set_ae_metering(board_cam_ae_metering_t mode)
{
    (void)mode;
    return ESP_ERR_NOT_SUPPORTED;
}

/* ---------- LVGL lock */

bool lvgl_port_lock(uint32_t timeout_ms)
{
    (void)timeout_ms;
    pthread_mutex_lock(&lv_mu);
    return true;
}

void lvgl_port_unlock(void) { pthread_mutex_unlock(&lv_mu); }

/* ---------- PNG (RGB 8-bit, no interlacing) */

static void be32(uint8_t *p, uint32_t v)
{
    p[0] = v >> 24;
    p[1] = v >> 16;
    p[2] = v >> 8;
    p[3] = v;
}

static int chunk(FILE *f, const char *type, const uint8_t *data, uint32_t n)
{
    uint8_t h[8];
    be32(h, n);
    memcpy(h + 4, type, 4);
    uLong c = crc32(0, (const Bytef *)type, 4);
    if (n)
        c = crc32(c, data, n);
    uint8_t t[4];
    be32(t, (uint32_t)c);
    return fwrite(h, 1, 8, f) == 8 && (n == 0 || fwrite(data, 1, n, f) == n) && fwrite(t, 1, 4, f) == 4;
}

static int write_png(const char *path, const uint16_t *px, int w, int h)
{
    const size_t row = (size_t)w * 3 + 1, raw_n = row * h;
    uint8_t *raw = malloc(raw_n);
    uLongf zn = compressBound(raw_n);
    uint8_t *z = malloc(zn);
    if (!raw || !z) {
        free(raw);
        free(z);
        return -1;
    }
    for (int y = 0; y < h; y++) {
        uint8_t *o = raw + row * y;
        *o++ = 0;
        for (int x = 0; x < w; x++) {
            const uint16_t v = px[(size_t)y * w + x];
            const uint8_t r5 = v >> 11, g6 = (v >> 5) & 63, b5 = v & 31;
            *o++ = (r5 << 3) | (r5 >> 2);
            *o++ = (g6 << 2) | (g6 >> 4);
            *o++ = (b5 << 3) | (b5 >> 2);
        }
    }
    int ok = compress2(z, &zn, raw, raw_n, 1) == Z_OK;
    char tmp[600];
    snprintf(tmp, sizeof tmp, "%s.tmp", path);
    FILE *f = ok ? fopen(tmp, "wb") : NULL;
    if (f) {
        static const uint8_t sig[8] = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
        uint8_t ihdr[13];
        be32(ihdr, w);
        be32(ihdr + 4, h);
        ihdr[8] = 8;
        ihdr[9] = 2;
        ihdr[10] = ihdr[11] = ihdr[12] = 0;
        ok = fwrite(sig, 1, 8, f) == 8 && chunk(f, "IHDR", ihdr, 13) && chunk(f, "IDAT", z, (uint32_t)zn) &&
             chunk(f, "IEND", NULL, 0);
        ok = (fclose(f) == 0) && ok;
        if (ok)
            ok = rename(tmp, path) == 0;
    } else
        ok = 0;
    free(raw);
    free(z);
    return ok ? 0 : -1;
}

/* screen copy taken under the LVGL lock, encoding outside the lock */
static unsigned long save_screen(void)
{
    pthread_mutex_lock(&png_mu);
    lvgl_port_lock(0);
    memcpy(fb_copy, fb, (size_t)DW * DH * 2);
    const unsigned long n = frame_no;
    dirty = 0;
    lvgl_port_unlock();
    char path[512];
    snprintf(path, sizeof path, "%s/screen.png", emu_dir());
    if (write_png(path, fb_copy, DW, DH) == 0)
        written_no = n;
    pthread_mutex_unlock(&png_mu);
    return n;
}

/* ---------- display and touch */

static void flush_cb(lv_display_t *d, const lv_area_t *a, uint8_t *px)
{
    const int w = lv_area_get_width(a);
    const uint16_t *src = (const uint16_t *)px;
    for (int y = a->y1; y <= a->y2; y++)
        memcpy(fb + (size_t)y * DW + a->x1, src + (size_t)(y - a->y1) * w, (size_t)w * 2);
    if (lv_display_flush_is_last(d)) {
        frame_no++;
        dirty = 1;
    }
    lv_display_flush_ready(d);
}

static void touch_read(lv_indev_t *indev, lv_indev_data_t *data)
{
    (void)indev;
    pthread_mutex_lock(&touch_mu);
    data->point.x = touch.x;
    data->point.y = touch.y;
    data->state = touch.pressed ? LV_INDEV_STATE_PRESSED : LV_INDEV_STATE_RELEASED;
    pthread_mutex_unlock(&touch_mu);
}

static uint32_t tick_ms(void) { return (uint32_t)(emu_now_us() / 1000); }

static void *lvgl_task(void *arg)
{
    (void)arg;
    uint64_t last_png = 0;
    for (;;) {
        lvgl_port_lock(0);
        uint32_t next = lv_timer_handler();
        lvgl_port_unlock();
        const uint64_t now = emu_now_us();
        if (dirty && now - last_png >= 50000) {
            save_screen();
            last_png = now;
        }
        if (next < BOARD_LVGL_TIMER_PERIOD_MS)
            next = BOARD_LVGL_TIMER_PERIOD_MS;
        if (next > BOARD_LVGL_MAX_SLEEP_MS)
            next = BOARD_LVGL_MAX_SLEEP_MS;
        if (render_interval && next > render_interval)
            next = render_interval;
        if (dirty && next > 50)
            next = 50;   /* last frame of a burst written at most 50 ms later */
        vTaskDelay(next);
    }
    return NULL;
}

/* ---------- command socket */

static void set_touch(int x, int y, int pressed)
{
    pthread_mutex_lock(&touch_mu);
    touch.x = x < 0 ? 0 : x >= DW ? DW - 1 : x;
    touch.y = y < 0 ? 0 : y >= DH ? DH - 1 : y;
    touch.pressed = pressed;
    pthread_mutex_unlock(&touch_mu);
}

static void handle(int fd, char *line)
{
    char out[256] = "ok";
    int x, y, x1, y1, ms;
    if (sscanf(line, "tap %d %d", &x, &y) == 2) {
        set_touch(x, y, 1);
        vTaskDelay(120);
        set_touch(x, y, 0);
        emu_log('I', "emu", "tap %d %d", x, y);
    } else if (sscanf(line, "press %d %d", &x, &y) == 2 || sscanf(line, "move %d %d", &x, &y) == 2) {
        set_touch(x, y, 1);
    } else if (!strncmp(line, "release", 7)) {
        pthread_mutex_lock(&touch_mu);
        touch.pressed = 0;
        pthread_mutex_unlock(&touch_mu);
    } else if (sscanf(line, "swipe %d %d %d %d %d", &x, &y, &x1, &y1, &ms) == 5) {
        const int steps = ms / 20 > 2 ? ms / 20 : 2;
        for (int i = 0; i <= steps; i++) {
            set_touch(x + (x1 - x) * i / steps, y + (y1 - y) * i / steps, 1);
            vTaskDelay(20);
        }
        set_touch(x1, y1, 0);
    } else if (!strncmp(line, "shot", 4)) {
        snprintf(out, sizeof out, "ok %lu", save_screen());
    } else if (!strncmp(line, "mem", 3)) {
        size_t t, u, p;
        emu_heap_stats(&t, &u, &p);
        snprintf(out, sizeof out, "ok %zu %zu %zu", t, u, p);
    } else if (!strncmp(line, "state", 5)) {
        snprintf(out, sizeof out, "ok frame=%lu written=%lu backlight=%d interval=%u", frame_no, written_no,
                 backlight, render_interval);
    } else if (!strncmp(line, "quit", 4)) {
        dprintf(fd, "ok\n");
        close(fd);
        _exit(0);
    } else {
        snprintf(out, sizeof out, "err unknown command");
    }
    dprintf(fd, "%s\n", out);
}

static void *ctl_task(void *arg)
{
    (void)arg;
    char path[512];
    snprintf(path, sizeof path, "%s/emu.sock", emu_dir());
    unlink(path);
    const int s = socket(AF_UNIX, SOCK_STREAM, 0);
    struct sockaddr_un a;
    memset(&a, 0, sizeof a);
    a.sun_family = AF_UNIX;
    snprintf(a.sun_path, sizeof a.sun_path, "%s", path);
    if (s < 0 || bind(s, (struct sockaddr *)&a, sizeof a) || listen(s, 4)) {
        emu_log('E', "emu", "command socket %s: %s", path, strerror(errno));
        return NULL;
    }
    for (;;) {
        const int c = accept(s, NULL, NULL);
        if (c < 0)
            continue;
        FILE *f = fdopen(c, "r");
        char line[256];
        while (f && fgets(line, sizeof line, f))
            handle(c, line);
        if (f)
            fclose(f);
        else
            close(c);
    }
    return NULL;
}

int board_init(const board_app_config_t *app_cfg, lv_display_t **disp, lv_indev_t **touch_indev)
{
    (void)app_cfg;
    pthread_mutexattr_t ma;
    pthread_mutexattr_init(&ma);
    pthread_mutexattr_settype(&ma, PTHREAD_MUTEX_RECURSIVE);
    pthread_mutex_init(&lv_mu, &ma);
    pthread_mutexattr_destroy(&ma);
    fb = calloc((size_t)DW * DH, 2);
    fb_copy = calloc((size_t)DW * DH, 2);
    lv_init();
    lv_tick_set_cb(tick_ms);
    lv_display_t *d = lv_display_create(DW, DH);
    lv_display_set_color_format(d, LV_COLOR_FORMAT_RGB565);
    /* render buffers: outside the PSRAM budget (the measurement of 18.2 MB free at idle already includes the three
     * frame buffers of the DPI controller) */
    const size_t lines = DH / 10, bytes = (size_t)DW * lines * 2;
    lv_display_set_buffers(d, malloc(bytes), malloc(bytes), bytes, LV_DISPLAY_RENDER_MODE_PARTIAL);
    lv_display_set_flush_cb(d, flush_cb);
    lv_indev_t *t = lv_indev_create();
    lv_indev_set_type(t, LV_INDEV_TYPE_POINTER);
    lv_indev_set_read_cb(t, touch_read);
    lv_indev_set_display(t, d);
    *disp = d;
    *touch_indev = t;
    pthread_t th;
    pthread_create(&th, NULL, lvgl_task, NULL);
    pthread_detach(th);
    pthread_create(&th, NULL, ctl_task, NULL);
    pthread_detach(th);
    return 0;
}

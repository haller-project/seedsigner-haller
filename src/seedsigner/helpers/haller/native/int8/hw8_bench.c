/*
 * Bench build only (make tools with -DHW8_BENCH and EXTRA_SOURCES="int8/hw8.c int8/hw8_bench.c"; never shipped): the
 * engine's detector and reader replaced by the int8 networks of hw8.c, so that the whole reading (harness, decoding,
 * seed search, checks) runs on their outputs.
 *   HW8_MODEL   path of the int8 weights blob (hw8_ref.py pack); unset: the engine's own networks
 *   HW8_NETS    "det", "rdr" or "det,rdr" (default): the networks replaced
 *   HW8_SHIFT   "dx,dy": the second capture of the detector moved by (dx, dy) pixels against the first, borders
 *               repeated (simulates a page that moved between the two captures); default "0,0"
 */
#include "hw8.h"
#include "hw8_bench.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int loaded, use_det, use_rdr, shift_x, shift_y;
static hw8_detector det;
static hw8_reader rdr;
static void *det_work;
static size_t det_work_size;

static void load(void)
{
    if (loaded)
        return;
    loaded = 1;
    const char *path = getenv("HW8_MODEL");
    if (!path || !*path)
        return;
    FILE *f = fopen(path, "rb");
    if (!f)
        return;
    fseek(f, 0, SEEK_END);
    const long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    void *blob = malloc((size_t)n);   /* aligned for any type, as hw8_open needs */
    if (!blob || fread(blob, 1, (size_t)n, f) != (size_t)n) {
        fclose(f);
        return;
    }
    fclose(f);
    if (hw8_open(blob, (size_t)n, &det, &rdr)) {
        fprintf(stderr, "hw8_bench: %s is not an int8 weights blob\n", path);
        exit(2);
    }
    const char *nets = getenv("HW8_NETS");
    use_det = !nets || strstr(nets, "det") != NULL;
    use_rdr = !nets || strstr(nets, "rdr") != NULL;
    const char *s = getenv("HW8_SHIFT");
    if (s && sscanf(s, "%d,%d", &shift_x, &shift_y) != 2)
        shift_x = shift_y = 0;
}

typedef struct {
    const uint8_t *img;
    int width, height, mw, mh;
    float *out;
} bench_ctx;

static int bench_rows(void *ctx, int pass, int y, int n, uint8_t *dst)
{
    const bench_ctx *c = ctx;
    for (int k = 0; k < n; k++) {
        if (pass == 1 || (!shift_x && !shift_y)) {
            memcpy(dst + (size_t)k * c->width, c->img + (size_t)(y + k) * c->width, (size_t)c->width);
            continue;
        }
        int ys = y + k - shift_y;
        ys = ys < 0 ? 0 : ys >= c->height ? c->height - 1 : ys;
        for (int x = 0; x < c->width; x++) {
            int xs = x - shift_x;
            xs = xs < 0 ? 0 : xs >= c->width ? c->width - 1 : xs;
            dst[(size_t)k * c->width + x] = c->img[(size_t)ys * c->width + xs];
        }
    }
    return 0;
}

static void bench_maps(void *ctx, int row, int channel, const float *values)
{
    const bench_ctx *c = ctx;
    memcpy(c->out + ((size_t)channel * c->mh + row) * c->mw, values, sizeof(float) * (size_t)c->mw);
}

int hw8_bench_detector_maps(const uint8_t *img, int height, int width, float *out)
{
    load();
    if (!use_det)
        return 0;
    const size_t n = hw8_detector_work_size(&det, height, width, NULL);
    if (!n)
        return 0;
    if (n > det_work_size) {
        free(det_work);
        det_work = malloc(n);
        det_work_size = det_work ? n : 0;
    }
    bench_ctx c = {img, width, height, width / 2, height / 2, out};
    if (!det_work || hw8_detector_run(&det, height, width, bench_rows, bench_maps, &c, det_work, det_work_size)) {
        fprintf(stderr, "hw8_bench: detector failed\n");
        exit(2);
    }
    return 1;
}

int hw8_bench_reader_logits(const uint8_t *img, int width, float *out)
{
    load();
    if (!use_rdr)
        return 0;
    const size_t n = hw8_reader_work_size(&rdr, width);
    void *work = malloc(n);
    const int T = work ? hw8_reader_logits(&rdr, img, width, work, n, out) : HW8_ERR_SIZE;
    free(work);
    if (T <= 0) {
        fprintf(stderr, "hw8_bench: reader failed\n");
        exit(2);
    }
    return T;
}

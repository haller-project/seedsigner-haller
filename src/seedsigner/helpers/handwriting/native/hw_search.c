/*
 * Search of the words in C (stage O2): boxes (boxes.py), the detection of the document
 * (detector.py: Detection, detect, document_region, detections).
 */
#include "hw_read.h"

/* ---------- boxes ---------- */

/* a new box (all fields zero, ink None), or -1 when the table is full */
int hw_box_new(hw_ctx *ctx)
{
    if (ctx->nboxes >= ctx->box_capacity)
        return HW_FAIL;
    hw_obox *b = &ctx->boxes[ctx->nboxes];
    memset(b, 0, sizeof *b);
    b->ink = __builtin_nan("");
    return ctx->nboxes++;
}

/* Box.copy */
int hw_box_copy(hw_ctx *ctx, int id)
{
    const int c = hw_box_new(ctx);
    if (c >= 0)
        ctx->boxes[c] = ctx->boxes[id];
    return c;
}

/* Box.point */
static void point(const hw_obox *b, double a, double across, double *x, double *y)
{
    *x = a * b->ux - across * b->uy;
    *y = a * b->uy + across * b->ux;
}

/* Box.quad(margins) (SlantedBox.quad for a slanted box): 4 corners (x, y), clockwise from the top left */
void hw_box_quad(const hw_obox *b, const double *margins, double *q)
{
    const double mx = margins[0] * b->h, mt = margins[1] * b->h, mb = margins[2] * b->h;
    const double a0 = b->a0 - mx, a1 = b->a1 + mx;
    if (b->slanted) {
        const double middle = (b->a0 + b->a1) / 2;
        const double c0 = b->c + b->k * (a0 - middle), c1 = b->c + b->k * (a1 - middle);
        point(b, a0, c0 - mt, &q[0], &q[1]);
        point(b, a1, c1 - mt, &q[2], &q[3]);
        point(b, a1, c1 + mb, &q[4], &q[5]);
        point(b, a0, c0 + mb, &q[6], &q[7]);
        return;
    }
    const double b0 = b->c - mt, b1 = b->c + mb;
    point(b, a0, b0, &q[0], &q[1]);
    point(b, a1, b0, &q[2], &q[3]);
    point(b, a1, b1, &q[4], &q[5]);
    point(b, a0, b1, &q[6], &q[7]);
}

static const double QUAD_DEFAULT[3] = {0.0, 0.5, 0.5};

/* Box.center */
void hw_box_center(const hw_obox *b, double *x, double *y)
{
    point(b, (b->a0 + b->a1) / 2, b->c, x, y);
}

/* a list of n indices from the search arena (NULL ids and n = -1 when it is exhausted) */
hw_ids hw_ids_take(hw_ctx *ctx, int n)
{
    hw_ids v;
    v.id = hw_take(&ctx->search, (size_t)(n > 0 ? n : 1) * sizeof(int32_t));
    v.n = v.id ? 0 : -1;
    return v;
}

/* ---------- detection: decoding of the maps (detector.Detection) ---------- */

/* Detection.to_photo and from_photo of one point */
void hw_to_photo(const hw_det *d, double u, double v, double *x, double *y)
{
    *x = (2 * u - d->ox) / d->s + d->x0;
    *y = (2 * v - d->oy) / d->s + d->y0;
}

void hw_from_photo(const hw_det *d, double x, double y, double *u, double *v)
{
    *u = ((x - d->x0) * d->s + d->ox) / 2;
    *v = ((y - d->y0) * d->s + d->oy) / 2;
}

/* components of a map > 0 (detector.components) with at least `least` pixels: pixels (y, x) and cumulated ends */
typedef struct {
    int count;
    intptr_t *pixels;
    int32_t *ends;   /* cumulated, without a leading 0 */
} hw_kernels;

static int kernels_of(hw_ctx *ctx, const float *map, int h, int w, int least, hw_kernels *out)
{
    hw_arena a = hw_arena_of(ctx->scratch, ctx->scratch_size);
    const size_t n = (size_t)h * w;
    uint8_t *mask = hw_take(&a, n);
    int32_t *labels = hw_take(&a, n * sizeof(int32_t)), *work = hw_take(&a, (n + 1) * sizeof(int32_t));
    intptr_t *pixels = hw_take(&a, 2 * n * sizeof(intptr_t));
    int32_t *ends = hw_take(&a, (n + 2) * sizeof(int32_t));
    if (a.failed)
        return HW_FAIL;
    for (size_t i = 0; i < n; i++)
        mask[i] = map[i] > 0;
    const int count = hw_component_pixels(mask, h, w, labels, work, pixels, ends);
    int kept = 0, total = 0;
    for (int k = 0; k < count; k++)
        if (ends[k + 1] - ends[k] >= least)
            kept++, total += ends[k + 1] - ends[k];
    out->count = kept;
    out->pixels = hw_take(&ctx->search, (size_t)(2 * total + 2) * sizeof(intptr_t));
    out->ends = hw_take(&ctx->search, (size_t)(kept + 1) * sizeof(int32_t));
    if (!out->pixels || !out->ends)
        return HW_FAIL;
    int at = 0, j = 0;
    for (int k = 0; k < count; k++) {
        const int len = ends[k + 1] - ends[k];
        if (len < least)
            continue;
        memcpy(out->pixels + 2 * (size_t)at, pixels + 2 * (size_t)ends[k], 2 * (size_t)len * sizeof(intptr_t));
        at += len;
        out->ends[j++] = at;
    }
    return 0;
}

/* detector.principal_angle: (angle, elongation) of n pixels */
static int principal_angle(hw_ctx *ctx, const intptr_t *pixels, int n, double *angle, double *elongation)
{
    hw_arena a = hw_arena_of(ctx->scratch, ctx->scratch_size);
    double *work = hw_take(&a, 3 * (size_t)n * sizeof(double)), m[3];
    if (!work || hw_principal_moments(pixels, n, ctx->e->word.numpy2, work, m))
        return HW_FAIL;
    const double cxx = m[0], cyy = m[1], cxy = m[2];
    *angle = 0.5 * hw_atan2(2 * cxy, cxx - cyy);
    const double trace = cxx + cyy, det = cxx * cyy - cxy * cxy;
    double v = trace * trace / 4 - det;
    if (0.0 > v)   /* max(0.0, v) */
        v = 0.0;
    const double d = __builtin_sqrt(v);
    double low = trace / 2 - d;
    if (0.05 > low)   /* max(low, 0.05) */
        low = 0.05;
    *elongation = (trace / 2 + d) / low;
    return 0;
}

/* detector.text_angle of the word kernels */
static int text_angle(hw_ctx *ctx, const hw_kernels *k, double *out)
{
    double *cw = hw_take(&ctx->search, (size_t)(k->count + 1) * sizeof(double));
    double *sw = hw_take(&ctx->search, (size_t)(k->count + 1) * sizeof(double));
    double *wt = hw_take(&ctx->search, (size_t)(k->count + 1) * sizeof(double));
    if (!cw || !sw || !wt)
        return HW_FAIL;
    int n = 0;
    for (int i = 0; i < k->count; i++) {
        const int b = i ? k->ends[i - 1] : 0, len = k->ends[i] - b;
        if (len < 6)
            continue;
        double angle = 0, elongation = 0;
        if (principal_angle(ctx, k->pixels + 2 * (size_t)b, len, &angle, &elongation))
            return HW_FAIL;
        if (elongation > 6) {
            /* np.average(np.cos(2 * angles), weights=len): sum(cos * w) / sum(w), pairwise sums of numpy */
            cw[n] = hw_cos(2 * angle) * (double)len;
            sw[n] = hw_sin(2 * angle) * (double)len;
            wt[n] = (double)len;
            n++;
        }
    }
    if (!n) {
        *out = 0.0;
        return 0;
    }
    const int numpy2 = ctx->e->word.numpy2;
    const double scale = hw_sum_np_v(wt, n, numpy2);
    const double c = hw_sum_np_v(cw, n, numpy2) / scale, s = hw_sum_np_v(sw, n, numpy2) / scale;
    *out = 0.5 * hw_atan2(s, c);
    return 0;
}

/* sigmoid of a map (boxes.sigmoid, float32) into the search arena */
static float *sigmoid_map(hw_ctx *ctx, const float *map, size_t n)
{
    float *out = hw_take(&ctx->search, n * sizeof(float));
    if (out)
        hw_sigmoid_f(map, n, out);
    return out;
}

/* boxes of the kernels (Box(p, probability, height, angle)), appended to `out`; probability: the sigmoid of `map`,
   on top of the objects of the photo while the boxes are made, then given back */
static int boxes_of(hw_ctx *ctx, const hw_kernels *k, const float *map, const float *height, int mh, int mw,
                    double ux, double uy, hw_ids *out)
{
    *out = hw_ids_take(ctx, k->count);
    if (out->n < 0)
        return HW_FAIL;
    const float *probability = sigmoid_map(ctx, map, (size_t)mh * mw);
    if (!probability)
        return HW_FAIL;
    for (int i = 0; i < k->count; i++) {
        const int b = i ? k->ends[i - 1] : 0, len = k->ends[i] - b;
        hw_arena a = hw_arena_of(ctx->scratch, ctx->scratch_size);
        int64_t *p = hw_take(&a, 2 * (size_t)len * sizeof(int64_t));
        const size_t size = hw_box_work_size(len);
        void *work = hw_take(&a, size);
        if (a.failed)
            return HW_FAIL;
        for (int j = 0; j < 2 * len; j++)
            p[j] = (int64_t)k->pixels[2 * (size_t)b + j];
        double f[5];
        if (hw_box_init(p, len, probability, 0, height, 0, mh, mw, ux, uy, ctx->s->height_scale,
                        ctx->e->word.numpy2, work, size, f))
            return HW_FAIL;
        const int id = hw_box_new(ctx);
        if (id < 0)
            return HW_FAIL;
        hw_obox *box = &ctx->boxes[id];
        box->ux = ux;
        box->uy = uy;
        box->h = f[0];
        box->a0 = f[1];
        box->a1 = f[2];
        box->c = f[3];
        box->score = f[4];
        box->pixels = len;
        out->id[out->n++] = id;
    }
    hw_give_back(&ctx->search, (void *)probability, (size_t)mh * mw * sizeof(float));
    return 0;
}

/* Detection.__init__ of the maps (decoded into d; to_photo and frame set by the caller) */
static int decode(hw_ctx *ctx, hw_det *d)
{
    const hw_settings *s = ctx->s;
    const int *ch = ctx->e->channels;
    const int mh = d->mh, mw = d->mw;
    const size_t n = (size_t)mh * mw;
    const float *word_map = d->maps + (size_t)ch[HW_CH_WORD] * n, *number_map = d->maps + (size_t)ch[HW_CH_NUMBER] * n;
    const float *height = d->maps + (size_t)ch[HW_CH_HEIGHT] * n;
    d->reassigned = ch[HW_CH_FINGERPRINT] >= 0;
    hw_kernels wk, nk, ck;
    if (kernels_of(ctx, word_map, mh, mw, s->min_kernel_pixels, &wk)
        || kernels_of(ctx, number_map, mh, mw, s->min_kernel_pixels, &nk))
        return HW_FAIL;
    double angle = 0;
    if (text_angle(ctx, &wk, &angle))
        return HW_FAIL;
    const double ux = hw_cos(angle), uy = hw_sin(angle);
    if (boxes_of(ctx, &wk, word_map, height, mh, mw, ux, uy, &d->words)
        || boxes_of(ctx, &nk, number_map, height, mh, mw, ux, uy, &d->numbers))
        return HW_FAIL;
    if (kernels_of(ctx, d->maps + (size_t)ch[HW_CH_CARD_KERNEL] * n, mh, mw, s->min_card_kernel, &ck))
        return HW_FAIL;
    d->cards = ck.count;
    d->card_pixels = ck.pixels;
    d->card_ends = ck.ends;
    d->labels = hw_take(&ctx->search, n * sizeof(int32_t));
    d->card_area = hw_take(&ctx->search, n);
    d->card_centers = hw_take(&ctx->search, (size_t)(2 * ck.count + 1) * sizeof(double));
    if (!d->labels || !d->card_area || !d->card_centers)
        return HW_FAIL;
    memset(d->labels, 0, n * sizeof(int32_t));
    for (int k = 0; k < ck.count; k++)
        for (int i = k ? ck.ends[k - 1] : 0; i < ck.ends[k]; i++)
            d->labels[(size_t)ck.pixels[2 * (size_t)i] * mw + ck.pixels[2 * (size_t)i + 1]] = k + 1;
    hw_card_centers(ck.pixels, ck.ends, ck.count, d->card_centers);
    const float *area = d->maps + (size_t)ch[HW_CH_CARD] * n;
    for (size_t i = 0; i < n; i++)
        d->card_area[i] = area[i] > 0;
    d->set_aside = hw_ids_take(ctx, 0);
    for (int r = 0; r < HW_LINE_ROLES; r++)
        d->lines[r] = hw_ids_take(ctx, 0);
    if (d->set_aside.n < 0)
        return HW_FAIL;
    if (d->reassigned) {
        for (int r = 0; r < HW_LINE_ROLES; r++) {
            const int k = ch[HW_CH_FINGERPRINT + r];
            if (k < 0)
                continue;
            const float *map = d->maps + (size_t)k * n;
            hw_kernels lk;
            if (kernels_of(ctx, map, mh, mw, s->line_kernel_pixels, &lk)
                || boxes_of(ctx, &lk, map, height, mh, mw, ux, uy, &d->lines[r]))
                return HW_FAIL;
            /* share of each word kernel on the channel (Box.cover) */
            hw_arena a = hw_arena_of(ctx->scratch, ctx->scratch_size);
            uint8_t *mask = hw_take(&a, n);
            double *share = hw_take(&a, (size_t)(wk.count + 1) * sizeof(double));
            if (a.failed)
                return HW_FAIL;
            for (size_t i = 0; i < n; i++)
                mask[i] = map[i] > 0;
            hw_kernel_cover(wk.pixels, wk.ends, wk.count, mask, mw, share);
            for (int i = 0; i < wk.count; i++)
                ctx->boxes[d->words.id[i]].cover[r] = share[i];
        }
    }
    return 0;
}

/* ---------- detection on the photo or a region of it (detector.detect) ---------- */

/* int(np.median(a)) of n bytes (a histogram: the middle value, or the mean of the two middle ones) */
static int median_byte(const uint8_t *a, size_t n)
{
    size_t count[256] = {0};
    for (size_t i = 0; i < n; i++)
        count[a[i]]++;
    const size_t k = (n - 1) / 2;
    int lo = -1, hi = -1;
    size_t seen = 0;
    for (int v = 0; v < 256; v++) {
        seen += count[v];
        if (lo < 0 && seen > k)
            lo = v;
        if (hi < 0 && seen > k + 1) {
            hi = v;
            break;
        }
    }
    if (n % 2)
        return lo;
    return (int)(((double)lo + (double)hi) / 2.0);
}

int hw_detect(hw_ctx *ctx, const int *region, hw_det *d)
{
    const hw_engine *e = ctx->e;
    int x0 = 0, y0 = 0, x1 = ctx->pw, y1 = ctx->ph;
    if (region)
        x0 = region[0], y0 = region[1], x1 = region[2], y1 = region[3];
    const int pw = x1 - x0, ph = y1 - y0;
    if (pw <= 0 || ph <= 0 || x0 < 0 || y0 < 0 || x1 > ctx->pw || y1 > ctx->ph || !e->detector)
        return HW_FAIL;
    memset(d, 0, sizeof *d);
    hw_arena a = hw_arena_of(ctx->scratch, ctx->scratch_size);
    /* the photo itself, or a copy of its region (in the objects of the photo: it may be larger than the scratch) */
    const uint8_t *part = ctx->photo;
    if (region) {
        uint8_t *copy = hw_take(&ctx->search, (size_t)pw * ph);
        if (!copy)
            return HW_FAIL;
        for (int y = 0; y < ph; y++)
            memcpy(copy + (size_t)y * pw, ctx->photo + (size_t)(y0 + y) * ctx->pw + x0, (size_t)pw);
        part = copy;
    }
    /* reduce_photo: the photo fitted into the input, aspect kept, padded with its median gray */
    const int width = HW_DETECTOR_WIDTH, height = HW_DETECTOR_HEIGHT;
    const double sw = (double)width / pw, sh = (double)height / ph, s = sw < sh ? sw : sh;
    long long w = hw_round_half_even(pw * s), h = hw_round_half_even(ph * s);
    if (w < 1)
        w = 1;
    if (h < 1)
        h = 1;
    uint8_t *small = hw_take(&a, (size_t)w * h);
    void *work = hw_take(&a, hw_resample_work_size(pw, ph, (int)w, (int)h, 0) + 8);
    if (a.failed || hw_resample_l(part, pw, ph, (int)w, (int)h, 0, work, small))
        return HW_FAIL;
    if (region)   /* the copy of the region is read by the resampling only */
        hw_give_back(&ctx->search, (void *)part, (size_t)pw * ph);
    uint8_t *canvas = hw_take(&ctx->search, (size_t)width * height);
    if (!canvas)
        return HW_FAIL;
    const int fill = median_byte(small, (size_t)w * h);
    memset(canvas, fill, (size_t)width * height);
    const int ox = (width - (int)w) / 2, oy = (height - (int)h) / 2;
    for (int y = 0; y < h; y++)
        memcpy(canvas + (size_t)(oy + y) * width + ox, small + (size_t)y * w, (size_t)w);
    /* sides of the region that are sides of the photo, where the photo ends in the output maps */
    const int on[4] = {y0 <= 0, y1 >= ctx->ph, x0 <= 0, x1 >= ctx->pw};
    const double at[4] = {-oy / 2.0, (oy + h) / 2.0, -ox / 2.0, (ox + w) / 2.0};
    for (int k = 0; k < 4; k++)
        if (on[k]) {
            d->frame_side[d->frames] = k;
            d->frame_at[d->frames++] = at[k];
        }
    /* the network */
    d->mh = height / 2;
    d->mw = width / 2;
    float *maps = hw_take(&ctx->search, (size_t)HW_DETECTOR_OUTPUTS * d->mh * d->mw * sizeof(float));
    hw_arena b = hw_arena_of(ctx->scratch, ctx->scratch_size);
    void *nwork = hw_take(&b, hw_detector_work_size(e->detector) + 8);
    if (!maps || !nwork)
        return HW_FAIL;
    hw_detector_maps(e->detector, canvas, nwork, maps);
    if (e->height_factor > 0 && e->height_factor != 1.0) {
        /* the height map brought to the scale of the reference (detector.detect): float32 product, as
           numpy multiplies a float32 array by a Python float */
        const float f = (float)e->height_factor;
        float *hm = maps + (size_t)e->channels[HW_CH_HEIGHT] * d->mh * d->mw;
        for (int i = 0; i < d->mh * d->mw; i++)
            hm[i] = hm[i] * f;
    }
    d->maps = maps;
    d->s = s;
    d->ox = ox;
    d->oy = oy;
    d->x0 = x0;
    d->y0 = y0;
    return decode(ctx, d);
}

/* ---------- region of the document, detections of the photo ---------- */

/* extent on the photo of the points of the document (output pixels mapped by to_photo) */
typedef struct {
    double xmin, xmax, ymin, ymax;
    int points;
} extent;

static void add_point(extent *e, const hw_det *d, double u, double v)
{
    double x, y;
    hw_to_photo(d, u, v, &x, &y);
    if (!e->points || x < e->xmin)
        e->xmin = x;
    if (!e->points || x > e->xmax)
        e->xmax = x;
    if (!e->points || y < e->ymin)
        e->ymin = y;
    if (!e->points || y > e->ymax)
        e->ymax = y;
    e->points++;
}

/* detector.document_region: 1 and the region (x0, y0, x1, y1), or 0 for None, -1 on error */
static int document_region(hw_ctx *ctx, const hw_det *d, int *region)
{
    const hw_settings *s = ctx->s;
    extent e = {0, 0, 0, 0, 0};
    double q[8];
    for (int i = 0; i < d->words.n; i++) {
        const hw_obox *b = &ctx->boxes[d->words.id[i]];
        if (b->score <= 0)
            continue;
        hw_box_quad(b, QUAD_DEFAULT, q);
        for (int j = 0; j < 4; j++)
            add_point(&e, d, q[2 * j], q[2 * j + 1]);
    }
    for (int k = 0; k < d->cards; k++) {
        intptr_t cx0 = 0, cx1 = 0, cy0 = 0, cy1 = 0;
        for (int i = k ? d->card_ends[k - 1] : 0; i < d->card_ends[k]; i++) {
            const intptr_t y = d->card_pixels[2 * (size_t)i], x = d->card_pixels[2 * (size_t)i + 1];
            if (i == (k ? d->card_ends[k - 1] : 0) || x < cx0) cx0 = x;
            if (i == (k ? d->card_ends[k - 1] : 0) || x > cx1) cx1 = x;
            if (i == (k ? d->card_ends[k - 1] : 0) || y < cy0) cy0 = y;
            if (i == (k ? d->card_ends[k - 1] : 0) || y > cy1) cy1 = y;
        }
        add_point(&e, d, (double)cx0, (double)cy0);
        add_point(&e, d, (double)(cx1 + 1), (double)(cy1 + 1));
    }
    if (e.points < 4 * s->min_group_words)
        return 0;
    if (d->reassigned) {
        for (int i = 0; i < d->numbers.n; i++) {
            const hw_obox *b = &ctx->boxes[d->numbers.id[i]];
            if (b->score <= 0)
                continue;
            hw_box_quad(b, QUAD_DEFAULT, q);
            for (int j = 0; j < 4; j++)
                add_point(&e, d, q[2 * j], q[2 * j + 1]);
        }
        for (int r = HW_LINE_FINGERPRINT; r <= HW_LINE_CODE; r++)
            for (int i = 0; i < d->lines[r].n; i++) {
                hw_box_quad(&ctx->boxes[d->lines[r].id[i]], QUAD_DEFAULT, q);
                for (int j = 0; j < 4; j++)
                    add_point(&e, d, q[2 * j], q[2 * j + 1]);
            }
    }
    const double mx = s->zoom_margin * (e.xmax - e.xmin), my = s->zoom_margin * (e.ymax - e.ymin);
    long long x0 = (long long)(e.xmin - mx), x1 = (long long)(e.xmax + mx) + 1;
    long long y0 = (long long)(e.ymin - my), y1 = (long long)(e.ymax + my) + 1;
    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    if (x1 > ctx->pw) x1 = ctx->pw;
    if (y1 > ctx->ph) y1 = ctx->ph;
    if ((double)((x1 - x0) * (y1 - y0)) >= s->zoom_share * ctx->pw * ctx->ph || x1 - x0 < 8 || y1 - y0 < 8)
        return 0;
    region[0] = (int)x0;
    region[1] = (int)y0;
    region[2] = (int)x1;
    region[3] = (int)y1;
    return 1;
}

/* detector.detections: the detection of the photo of the context, made once (then kept in ctx->det) */
int hw_detections(hw_ctx *ctx, hw_det **out)
{
    if (!ctx->det) {
        const hw_arena before = ctx->search;
        hw_det *d = hw_take(&ctx->search, sizeof(hw_det));
        if (!d || hw_detect(ctx, NULL, d))
            return HW_FAIL;
        int region[4];
        const int found = document_region(ctx, d, region);
        if (found < 0)
            return HW_FAIL;
        if (found) {
            /* the first detection gives the region only: its objects are given back, but for the test
               of the detections (hw_test_detection). Its boxes stay in the table of the context, the indices of
               the boxes of the second one unchanged */
            if (!ctx->keep_first_detection)
                ctx->search = before;
            hw_det *closer = hw_take(&ctx->search, sizeof(hw_det));
            if (!closer || hw_detect(ctx, region, closer))
                return HW_FAIL;
            closer->first = ctx->keep_first_detection ? d : NULL;
            d = closer;
        }
        ctx->det = d;
    }
    *out = ctx->det;
    return 0;
}

/* ---------- tests: export of the detection (identity with detector.detections) ---------- */

static int export_det(const hw_ctx *ctx, const hw_det *d, double *out, int cap)
{
    int n = 0;
#define PUT(v) do { if (n >= cap) return HW_FAIL; out[n++] = (double)(v); } while (0)
    PUT(d->s); PUT(d->ox); PUT(d->oy); PUT(d->x0); PUT(d->y0); PUT(d->frames);
    for (int k = 0; k < d->frames; k++) {
        PUT(d->frame_side[k]);
        PUT(d->frame_at[k]);
    }
    const hw_ids *lists[2 + HW_LINE_ROLES] = {&d->words, &d->numbers, &d->lines[0], &d->lines[1], &d->lines[2]};
    for (int l = 0; l < 2 + HW_LINE_ROLES; l++) {
        PUT(lists[l]->n);
        for (int i = 0; i < lists[l]->n; i++) {
            const hw_obox *b = &ctx->boxes[lists[l]->id[i]];
            PUT(b->ux); PUT(b->uy); PUT(b->a0); PUT(b->a1); PUT(b->c); PUT(b->h); PUT(b->score); PUT(b->pixels);
            PUT(b->cover[0]); PUT(b->cover[1]); PUT(b->cover[2]);
        }
    }
    PUT(d->cards);
    for (int k = 0; k < d->cards; k++) {
        PUT(d->card_ends[k]);
        PUT(d->card_centers[2 * k]);
        PUT(d->card_centers[2 * k + 1]);
    }
    int area = 0;
    for (int i = 0; i < d->mh * d->mw; i++)
        area += d->card_area[i];
    PUT(area);
#undef PUT
    return n;
}

int hw_test_detection(hw_ctx *ctx, double *out, int cap)
{
    hw_det *d;
    ctx->keep_first_detection = 1;
    const int failed = hw_detections(ctx, &d);
    ctx->keep_first_detection = 0;
    if (failed)
        return HW_FAIL;
    const int n = export_det(ctx, d, out + 1, cap - 1);
    if (n < 0)
        return HW_FAIL;
    out[0] = d->first != NULL;
    if (!d->first)
        return n + 1;
    const int m = export_det(ctx, d->first, out + 1 + n, cap - 1 - n);
    return m < 0 ? -1 : 1 + n + m;
}

/* ---------- geometry of the boxes (boxes.py) ---------- */

/* boxes.covers(line, point, margin, across) */
int hw_covers(const hw_obox *line, double x, double y, double margin, double across)
{
    const double a = x * line->ux + y * line->uy, b = -x * line->uy + y * line->ux;
    const double d = b - line->c;
    return line->a0 - margin * line->h <= a && a <= line->a1 + margin * line->h
           && (d < 0 ? -d : d) <= across * line->h;
}

/* boxes.covered(lines, box): the center of box on one of lines (default margins) */
int hw_covered(const hw_ctx *ctx, const hw_ids *lines, int box)
{
    double x, y;
    hw_box_center(&ctx->boxes[box], &x, &y);
    for (int i = 0; i < lines->n; i++)
        if (hw_covers(&ctx->boxes[lines->id[i]], x, y, 0.2, 0.6))
            return 1;
    return 0;
}

/* boxes.median_height: np.median of the heights (NaN for none) */
double hw_median_height(hw_ctx *ctx, const hw_ids *boxes)
{
    hw_arena a = hw_arena_of(ctx->scratch, ctx->scratch_size);
    double *h = hw_take(&a, (size_t)(boxes->n + 1) * sizeof(double));
    double *work = hw_take(&a, (size_t)(2 * boxes->n + 1) * sizeof(double));
    if (a.failed)
        return __builtin_nan("");
    for (int i = 0; i < boxes->n; i++)
        h[i] = ctx->boxes[boxes->id[i]].h;
    return hw_median(h, boxes->n, work);
}

/* boxes.touches_frame(quad, size, margin) of a quad on the photo */
int hw_touches_frame(const double *q, double w, double h, double margin)
{
    double xmin = q[0], xmax = q[0], ymin = q[1], ymax = q[1];
    for (int j = 1; j < 4; j++) {
        if (q[2 * j] < xmin) xmin = q[2 * j];
        if (q[2 * j] > xmax) xmax = q[2 * j];
        if (q[2 * j + 1] < ymin) ymin = q[2 * j + 1];
        if (q[2 * j + 1] > ymax) ymax = q[2 * j + 1];
    }
    return xmin < margin || ymin < margin || xmax > w - margin || ymax > h - margin;
}

/* boxes.column_at_edge(lines, size): size of the maps (output pixels) */
int hw_column_at_edge(hw_ctx *ctx, const hw_ids *lines, double w, double h)
{
    if (lines->n < 2)
        return 0;
    hw_arena a = hw_arena_of(ctx->scratch, ctx->scratch_size);
    double *gaps = hw_take(&a, (size_t)lines->n * sizeof(double)), *work = hw_take(&a, 2 * (size_t)lines->n * sizeof(double));
    if (a.failed)
        return HW_FAIL;
    for (int i = 1; i < lines->n; i++)
        gaps[i - 1] = ctx->boxes[lines->id[i]].c - ctx->boxes[lines->id[i - 1]].c;
    const double spacing = hw_median(gaps, lines->n - 1, work);
    for (int e = 0; e < 2; e++) {
        const hw_obox *b = &ctx->boxes[lines->id[e ? lines->n - 1 : 0]];
        const double sign = e ? 1.0 : -1.0;
        double x, y;
        point(b, (b->a0 + b->a1) / 2, b->c + sign * ctx->s->edge_lines * spacing, &x, &y);
        if (!(0 <= x && x <= w && 0 <= y && y <= h))
            return 1;
    }
    return 0;
}

/* boxes.row_bounds(b, others, following): (before, after) along the text */
void hw_row_bounds(const hw_ctx *ctx, int b, const hw_ids *others, double following, double *before, double *after)
{
    const hw_obox *box = &ctx->boxes[b];
    int have_lo = 0, have_hi = 0;
    double best_lo = 0, best_hi = 0;
    for (int i = 0; i < others->n; i++) {
        if (others->id[i] == b)
            continue;
        const hw_obox *o = &ctx->boxes[others->id[i]];
        const double dc = o->c - box->c;
        if (!((dc < 0 ? -dc : dc) < 0.5 * (o->h + box->h)
              && (o->a1 <= box->a0 + 0.5 * box->h || o->a0 >= box->a1 - 0.5 * box->h)))
            continue;
        const double middle = (o->a0 + o->a1) / 2;
        if (middle < box->a0 && (!have_lo || o->a1 > best_lo))
            best_lo = o->a1, have_lo = 1;
        if (middle > box->a1 && (!have_hi || o->a0 < best_hi))
            best_hi = o->a0, have_hi = 1;
    }
    /* max([...] + [-inf]), min([...] + [following - 0.5 h]) */
    const double last = following - 0.5 * box->h;
    *before = have_lo ? best_lo : -__builtin_inf();
    *after = have_hi && best_hi < last ? best_hi : last;
}

/* ---------- boxes.band_max: the polygon filled as Pillow 9.4 fills it (libImaging/Draw.c, mode "1") ---------- */

typedef struct {
    int x0, y0, xmin, ymin, xmax, ymax;
    float dx;
} edge;

static void add_edge(edge *e, int x0, int y0, int x1, int y1)
{
    e->xmin = x0 <= x1 ? x0 : x1;
    e->xmax = x0 <= x1 ? x1 : x0;
    e->ymin = y0 <= y1 ? y0 : y1;
    e->ymax = y0 <= y1 ? y1 : y0;
    e->dx = y0 == y1 ? 0.0f : ((float)(x1 - x0)) / (y1 - y0);
    e->x0 = x0;
    e->y0 = y0;
}

static double floor_d(double v)
{
    const double t = (double)(long long)v;
    return t > v ? t - 1.0 : t;
}

static double ceil_d(double v)
{
    const double t = (double)(long long)v;
    return t < v ? t + 1.0 : t;
}

/* ROUND_UP and ROUND_DOWN of Draw.c (the sum with 0.5F in float) */
/* (f + 0.5F in float; fabs(f) is a double, so fabs(f) + 0.5F in double) */
static int round_up(float f)
{
    return (int)(f >= 0.0 ? floor_d((double)(f + 0.5F)) : -floor_d((f < 0 ? -(double)f : (double)f) + 0.5));
}

static int round_down(float f)
{
    return (int)(f >= 0.0 ? ceil_d((double)(f - 0.5F)) : -ceil_d((f < 0 ? -(double)f : (double)f) - 0.5));
}

static void hline_mask(uint8_t *m, int w, int h, int x0, int y0, int x1)
{
    if (y0 < 0 || y0 >= h)
        return;
    if (x0 > x1) {
        const int t = x0;
        x0 = x1;
        x1 = t;
    }
    if (x0 < 0)
        x0 = 0;
    else if (x0 >= w)
        return;
    if (x1 < 0)
        return;
    else if (x1 >= w)
        x1 = w - 1;
    if (x0 <= x1)
        memset(m + (size_t)y0 * w + x0, 1, (size_t)(x1 - x0 + 1));
}

static int is_integral_f(float x)   /* roundf(x) == x */
{
    if (x != x)
        return 0;
    if (x > 8388608.0f || x < -8388608.0f)
        return 1;   /* (infinities and floats without a fraction) */
    return x == (float)(long long)x;
}

/* ImageDraw.polygon(quad, fill=1) on a mode "1" image of w x h pixels (Pillow 9.4): the mask m (w x h bytes, 0 or 1) */
void hw_fill_polygon(const double *quad, int count, int w, int h, uint8_t *m)
{
    int xy[16];
    edge e[8], *table[8];
    float xx[16];
    memset(m, 0, (size_t)w * h);
    for (int i = 0; i < 2 * count; i++)
        xy[i] = (int)quad[i];   /* (int) of the coordinates (_draw_polygon) */
    int n = 0, i;
    for (i = 0; i < count - 1; i++) {
        const int x0 = xy[i * 2], y0 = xy[i * 2 + 1], x1 = xy[i * 2 + 2], y1 = xy[i * 2 + 3];
        if (y0 == y1 && i != 0 && y0 == xy[i * 2 - 1]) {
            edge *last = &e[n - 1];
            if (x1 > x0 && x0 > xy[i * 2 - 2]) {
                last->xmax = x1;
                continue;
            } else if (x1 < x0 && x0 < xy[i * 2 - 2]) {
                last->xmin = x1;
                continue;
            }
        }
        add_edge(&e[n++], x0, y0, x1, y1);
    }
    if (xy[i * 2] != xy[0] || xy[i * 2 + 1] != xy[1])
        add_edge(&e[n++], xy[i * 2], xy[i * 2 + 1], xy[0], xy[1]);
    /* polygon_generic */
    int ymin = h - 1, ymax = 0, edges = 0;
    for (i = 0; i < n; i++) {
        if (ymin > e[i].ymin)
            ymin = e[i].ymin;
        if (ymax < e[i].ymax)
            ymax = e[i].ymax;
        if (e[i].ymin == e[i].ymax) {
            hline_mask(m, w, h, e[i].xmin, e[i].ymin, e[i].xmax);
            continue;
        }
        table[edges++] = &e[i];
    }
    if (ymin < 0)
        ymin = 0;
    if (ymax > h)
        ymax = h;
    for (; ymin <= ymax; ymin++) {
        int j = 0;
        for (i = 0; i < edges; i++) {
            const edge *current = table[i];
            if (ymin >= current->ymin && ymin <= current->ymax) {
                xx[j++] = (ymin - current->y0) * current->dx + current->x0;
                if (ymin == current->ymax && ymin < ymax) {
                    xx[j] = xx[j - 1];
                    j++;
                } else if (current->dx != 0 && is_integral_f(xx[j - 1])) {
                    for (int k = 0; k < i; k++) {
                        const edge *other = table[k];
                        if ((current->dx > 0 && other->dx <= 0) || (current->dx < 0 && other->dx >= 0))
                            continue;
                        if (((ymin == current->ymin && ymin == other->ymin)
                             || (ymin == current->ymax && ymin == other->ymax))
                            && xx[j - 1] == (ymin - other->y0) * other->dx + other->x0) {
                            const int offset = ymin == ymax ? -1 : 1;
                            const float adjacent = (ymin + offset - current->y0) * current->dx + current->x0;
                            const float adjacent_other = (ymin + offset - other->y0) * other->dx + other->x0;
                            const float hi = adjacent > adjacent_other ? adjacent : adjacent_other;
                            const float lo = adjacent < adjacent_other ? adjacent : adjacent_other;
                            if (ymin == current->ymax)
                                xx[k] = current->dx > 0 ? (float)((double)hi + 1) : (float)((double)lo - 1);
                            else
                                xx[k] = current->dx > 0 ? lo : (float)((double)hi + 1);
                            break;
                        }
                    }
                }
            }
        }
        /* qsort with x_cmp: equal values are indistinguishable, any order of them gives the same lines */
        for (int a = 1; a < j; a++) {
            const float v = xx[a];
            int b = a - 1;
            while (b >= 0 && xx[b] - v > 0) {
                xx[b + 1] = xx[b];
                b--;
            }
            xx[b + 1] = v;
        }
        for (i = 1; i < j; i += 2)
            hline_mask(m, w, h, round_up(xx[i - 1]), ymin, round_down(xx[i]));
    }
}

/* boxes.band_max(logits, box): highest probability of a logit map (h x w) on the central band of the box */
int hw_band_max(hw_ctx *ctx, const float *logits, int h, int w, int box, double *out)
{
    hw_arena a = hw_arena_of(ctx->scratch, ctx->scratch_size);
    uint8_t *m = hw_take(&a, (size_t)w * h);
    if (!m)
        return HW_FAIL;
    static const double band[3] = {0.0, 0.3, 0.3};
    double q[8];
    hw_box_quad(&ctx->boxes[box], band, q);
    hw_fill_polygon(q, 4, w, h, m);
    int any = 0;
    float best = 0;
    for (size_t i = 0; i < (size_t)w * h; i++)
        if (m[i] && (!any || logits[i] > best))
            best = logits[i], any = 1;
    if (!any) {
        *out = 0.0;
        return 0;
    }
    float p;
    hw_sigmoid_f(&best, 1, &p);   /* the sigmoid is monotonic: its highest value is that of the highest logit */
    *out = (double)p;
    return 0;
}

/* ---------- crops of the photo (boxes.rectified_array, ReducedPhoto) ---------- */

enum { HW_SINGULAR = -2 };

/* rectified_array(photo.reduce(factor), quad, fill) into the search arena: 0, HW_SINGULAR (LinAlgError), -1 */
int (hw_crop_reduced)(hw_ctx *ctx, int factor, const double *quad, int fill, uint8_t **out, int *rows, int *cols)
{
    int w, h;
    hw_crop_size(quad, &w, &h);
    uint8_t *px = hw_take(&ctx->search, (size_t)w * h + 1);
    if (!px)
        return HW_FAIL;
    int size[2], done;
    if (factor == 1) {
        done = hw_rectified_crop(ctx->photo, ctx->pw, ctx->ph, quad, fill, w * h, px, size);
    } else {
        int k = 0;
        while (k < ctx->nreduced && ctx->reduced[k].factor != factor)
            k++;
        if (k == ctx->nreduced) {
            if (k == (int)(sizeof ctx->reduced / sizeof ctx->reduced[0]))
                return HW_FAIL;
            const size_t n = (size_t)((ctx->pw - 1) / factor + 1) * ((ctx->ph - 1) / factor + 1);
            ctx->reduced[k].factor = factor;
            ctx->reduced[k].cache = hw_take(&ctx->search, n);
            ctx->reduced[k].known = hw_take(&ctx->search, n);
            if (!ctx->reduced[k].cache || !ctx->reduced[k].known)
                return HW_FAIL;
            memset(ctx->reduced[k].known, 0, n);
            ctx->nreduced++;
        }
        done = hw_rectified_crop_reduced(ctx->photo, ctx->pw, ctx->ph, factor, quad, fill, w * h, px, size,
                                         ctx->reduced[k].cache, ctx->reduced[k].known);
    }
    if (done == 1)
        return HW_SINGULAR;
    if (done)
        return HW_FAIL;
    *out = px;
    *rows = h;
    *cols = w;
    return 0;
}

/* np.percentile(a.astype(float), q) of n bytes (float64 interpolation of numpy, preprocess.percentile) */
static double percentile_bytes(const uint8_t *a, size_t n, double q)
{
    size_t count[256] = {0};
    for (size_t i = 0; i < n; i++)
        count[a[i]]++;
    const double virtual = (double)(n - 1) * (q / 100.0);
    size_t k;
    double t;
    if (virtual >= (double)(n - 1)) {
        k = n - 1;
        t = virtual + 1.0;
    } else {
        k = (size_t)virtual;
        t = virtual - (double)k;
    }
    int lo = -1, hi = -1;
    size_t seen = 0;
    for (int v = 0; v < 256 && hi < 0; v++) {
        seen += count[v];
        if (lo < 0 && seen > k)
            lo = v;
        if (lo >= 0 && seen > k + 1)
            hi = v;
    }
    if (hi < 0)
        hi = lo;   /* k is the largest value */
    const double diff = (double)hi - (double)lo;
    return t >= 0.5 ? (double)hi - diff * (1 - t) : (double)lo + diff * t;
}

/* ---------- ink.InkStats ---------- */

static int stats_crop(hw_ctx *ctx, const hw_det *d, int box, hw_stats_crop **out)
{
    if (!ctx->stats) {
        ctx->stats = hw_take(&ctx->search, (size_t)ctx->box_capacity * sizeof(hw_stats_crop));
        if (!ctx->stats)
            return HW_FAIL;
        memset(ctx->stats, 0, (size_t)ctx->box_capacity * sizeof(hw_stats_crop));
    }
    hw_stats_crop *c = &ctx->stats[box];
    if (!c->known) {
        const double margins[3] = {0.0, ctx->s->stats_margin, ctx->s->stats_margin};
        double q[8];
        hw_box_quad(&ctx->boxes[box], margins, q);
        for (int j = 0; j < 4; j++) {
            double x, y;
            hw_to_photo(d, q[2 * j], q[2 * j + 1], &x, &y);
            q[2 * j] = x / ctx->s->stats_reduce;
            q[2 * j + 1] = y / ctx->s->stats_reduce;
        }
        const int done = hw_crop_reduced(ctx, ctx->s->stats_reduce, q, 0, &c->pixels, &c->rows, &c->cols);
        if (done)
            return done;
        c->known = 1;
    }
    *out = c;
    return 0;
}

int hw_stats_background(hw_ctx *ctx, const hw_det *d, int box, double *out)
{
    hw_stats_crop *c = NULL;
    const int done = stats_crop(ctx, d, box, &c);
    if (done)
        return done;
    const size_t n = (size_t)c->rows * c->cols;
    *out = n ? percentile_bytes(c->pixels, n, ctx->s->off_sheet_percentile) : 0.0;
    return 0;
}

static int stats_ink(hw_ctx *ctx, const hw_det *d, int box, double *out)
{
    hw_stats_crop *c = NULL;
    const int done = stats_crop(ctx, d, box, &c);
    if (done)
        return done;
    const size_t n = (size_t)c->rows * c->cols;
    *out = n ? percentile_bytes(c->pixels, n, 5) : 0.0;
    return 0;
}

/* InkStats.off_sheet(boxes): flags (one byte per box) of the boxes off the sheet; returns their count or < 0 */
int hw_off_sheet(hw_ctx *ctx, const hw_det *d, const hw_ids *boxes, uint8_t *flags)
{
    hw_arena a = hw_arena_of(ctx->scratch, ctx->scratch_size);
    double *levels = hw_take(&a, (size_t)(boxes->n + 1) * sizeof(double));
    double *work = hw_take(&a, (size_t)(2 * boxes->n + 1) * sizeof(double));
    if (a.failed)
        return HW_FAIL;
    for (int i = 0; i < boxes->n; i++) {
        const int done = hw_stats_background(ctx, d, boxes->id[i], &levels[i]);
        if (done)
            return done;
    }
    const double median = hw_median(levels, boxes->n, work);
    int count = 0;
    for (int i = 0; i < boxes->n; i++) {
        flags[i] = levels[i] < ctx->s->off_sheet * median;
        count += flags[i];
    }
    return count;
}

/* InkStats.crossed_out(boxes): flags of the words scribbled over; returns their count or < 0 */
int hw_crossed_out(hw_ctx *ctx, const hw_det *d, const hw_ids *boxes, uint8_t *flags)
{
    memset(flags, 0, (size_t)boxes->n);
    if (boxes->n < ctx->s->min_group_words)
        return 0;
    hw_arena a = hw_arena_of(ctx->scratch, ctx->scratch_size);
    double *inks = hw_take(&a, (size_t)(boxes->n + 1) * sizeof(double));
    double *shares = hw_take(&a, (size_t)(boxes->n + 1) * sizeof(double));
    double *work = hw_take(&a, (size_t)(2 * boxes->n + 1) * sizeof(double));
    if (a.failed)
        return HW_FAIL;
    for (int i = 0; i < boxes->n; i++) {
        const int done = stats_ink(ctx, d, boxes->id[i], &inks[i]);
        if (done)
            return done;
    }
    const double ink = hw_median(inks, boxes->n, work);
    for (int i = 0; i < boxes->n; i++) {
        hw_stats_crop *c;
        double bg;
        int done = stats_crop(ctx, d, boxes->id[i], &c);
        if (!done)
            done = hw_stats_background(ctx, d, boxes->id[i], &bg);
        if (done)
            return done;
        const size_t n = (size_t)c->rows * c->cols;
        if (!n) {
            shares[i] = 0.0;
            continue;
        }
        const double level = bg - 0.5 * (bg - ink);
        size_t dark = 0;
        for (size_t j = 0; j < n; j++)
            dark += (double)c->pixels[j] < level;
        shares[i] = (double)dark / (double)n;
    }
    const double median = hw_median(shares, boxes->n, work);
    int count = 0;
    for (int i = 0; i < boxes->n; i++) {
        flags[i] = median > 0 && shares[i] >= ctx->s->crossed_out * median;
        count += flags[i];
    }
    return count;
}

/* ---------- ink.InkReach ---------- */

static double norm_2(double x, double y)   /* np.linalg.norm of a 2-vector */
{
    return __builtin_sqrt(x * x + y * y);
}

/* InkReach.strip(box, a0, a1, span): the strip (bytes, rows x cols) from the photo reduced so that it is about
   2 * span * INK_STRIP pixels high */
int hw_ink_strip(hw_ctx *ctx, const hw_det *d, int box, double a0, double a1, double span, uint8_t **out,
                     int *rows, int *cols)
{
    hw_obox strip = ctx->boxes[box];
    strip.a0 = a0;
    strip.a1 = a1;
    const double margins[3] = {0.0, span, span};
    double q[8];
    hw_box_quad(&strip, margins, q);
    for (int j = 0; j < 4; j++)
        hw_to_photo(d, q[2 * j], q[2 * j + 1], &q[2 * j], &q[2 * j + 1]);
    const double height = (norm_2(q[6] - q[0], q[7] - q[1]) + norm_2(q[4] - q[2], q[5] - q[3])) / 2;
    long long r = (long long)(height / (2 * span * ctx->s->ink_strip));
    if (r < 1)
        r = 1;
    for (int j = 0; j < 8; j++)
        q[j] = q[j] / (double)r;
    return hw_crop_reduced(ctx, (int)r, q, ctx->fill, out, rows, cols);
}

static long long py_ceil(double v)
{
    const long long t = (long long)v;
    return (double)t < v ? t + 1 : t;
}

/* InkReach.columns: 1 and (inked, dark, middle, per) of the strip, 0 for None, < 0 on error; the arrays in `a` */
static int ink_columns(hw_ctx *ctx, hw_arena *a, const hw_det *d, int box, double a0, double a1,
                       const double *reference, uint8_t **inked, uint8_t **dark, double **middle, int *width,
                       double *per)
{
    const hw_settings *s = ctx->s;
    uint8_t *strip;
    int rows, cols;
    const int done = hw_ink_strip(ctx, d, box, a0, a1, 1.0, &strip, &rows, &cols);
    if (done)
        return done;
    double span = a1 - a0;
    if (1e-6 > span)
        span = 1e-6;
    *per = cols / span;
    const int top = (int)(rows * (0.5 - s->ink_band / 2)), bottom = (int)py_ceil(rows * (0.5 + s->ink_band / 2));
    int c0 = 0, c1 = cols;
    if (reference) {
        const long long r0 = (long long)((reference[0] - a0) * *per), r1 = py_ceil((reference[1] - a0) * *per);
        c0 = r0 > 0 ? (int)r0 : 0;
        c1 = r1 > 1 ? (int)r1 : 1;
    }
    const hw_ink_settings settings = {ctx->e->word.numpy2, s->ink_level, s->ink_contrast, s->ink_rule, s->ink_dark,
                                      s->ink_thick, s->ink_edge};
    const size_t size = hw_ink_work_size(rows, cols);
    void *work = hw_take(a, size);
    *inked = hw_take(a, (size_t)cols + 1);
    *dark = hw_take(a, (size_t)cols + 1);
    *middle = hw_take(a, (size_t)(cols + 1) * sizeof(double));
    if (a->failed)
        return HW_FAIL;
    *width = cols;
    const int r = hw_ink_columns(strip, rows, cols, top, bottom, c0, c1, &settings, work, size, *inked, *dark, *middle);
    hw_give_back(&ctx->search, strip, (size_t)rows * cols + 1); /* read by hw_ink_columns only */
    return r;
}

/* InkReach.reach(box, before, after, gap): the extent (a0, a1) of the box by the ink of its row */
int hw_ink_reach(hw_ctx *ctx, const hw_det *d, int box, double before, double after, double gap, double *out)
{
    const hw_settings *s = ctx->s;
    const hw_obox *b = &ctx->boxes[box];
    const double h = b->h, a0 = b->a0, a1 = b->a1;
    out[0] = a0;
    out[1] = a1;
    /* lo, hi = max(before, a0 - INK_REACH h), min(after, a1 + INK_REACH h) */
    double lo = a0 - s->ink_reach * h > before ? a0 - s->ink_reach * h : before;
    double hi = a1 + s->ink_reach * h < after ? a1 + s->ink_reach * h : after;
    if (lo >= a0 && hi <= a1)
        return 0;
    if (a0 < lo)
        lo = a0;
    if (a1 > hi)
        hi = a1;
    hw_arena a = hw_arena_of(ctx->scratch, ctx->scratch_size);
    uint8_t *inked, *dark;
    double *middle, per;
    int width;
    const double reference[2] = {a0, a1};
    const int found = ink_columns(ctx, &a, d, box, lo, hi, reference, &inked, &dark, &middle, &width, &per);
    if (found < 0)
        return found;
    if (!found)
        return 0;
    const int i0 = (int)((a0 - lo) * per);
    long long last_col = (long long)((a1 - lo) * per);
    const int i1 = last_col < width - 1 ? (int)last_col : width - 1;
    /* own = np.nonzero(inked[i0:i1 + 1]) (numpy slice: clipped to the array) */
    int first_own = -1, last_own = -1, owns = 0;
    double *levels = hw_take(&a, (size_t)(width + 1) * sizeof(double));
    double *work = hw_take(&a, (size_t)(2 * width + 2) * sizeof(double));
    if (a.failed)
        return HW_FAIL;
    for (int i = i0 > 0 ? i0 : 0; i <= i1 && i < width; i++)
        if (inked[i]) {
            if (first_own < 0)
                first_own = i;
            last_own = i;
            levels[owns++] = middle[i];
        }
    if (!owns)
        return 0;
    /* strokes of another line lie higher or lower than those of the line */
    const double level = hw_median(levels, owns, work);
    for (int i = 0; i < width; i++) {
        const double m = middle[i] != middle[i] ? 9.0 : middle[i];
        const double dm = m - level;
        inked[i] = inked[i] && (dm < 0 ? -dm : dm) <= s->ink_shift;
    }
    int ends[2];
    hw_follow_strokes(inked, dark, width, first_own, last_own, gap * h * per, ends);
    double n0 = lo + ends[0] / per - 0.25 * h, n1 = lo + (ends[1] + 1) / per + 0.25 * h;
    if (lo > n0)
        n0 = lo;
    if (n1 > hi)
        n1 = hi;
    out[0] = n0 <= a0 - s->ink_min_lead * h ? n0 : a0;
    out[1] = n1 >= a1 + s->ink_min_growth * h ? n1 : a1;
    return 0;
}

/* InkReach.slot(box): 1 and (a0, a1) of the longest group of strokes of an empty slot, 0 for None, < 0 on error */
int hw_ink_slot(hw_ctx *ctx, const hw_det *d, int box, double *out)
{
    const hw_obox *b = &ctx->boxes[box];
    hw_arena a = hw_arena_of(ctx->scratch, ctx->scratch_size);
    uint8_t *inked, *dark;
    double *middle, per;
    int width;
    const int found = ink_columns(ctx, &a, d, box, b->a0, b->a1, NULL, &inked, &dark, &middle, &width, &per);
    if (found <= 0)
        return found;
    /* groups of inked columns split where they are more than INK_GAP heights apart; the widest (first) one */
    const double split = ctx->s->ink_gap * b->h * per;
    int best0 = -1, best1 = -1, g0 = -1, prev = -1;
    for (int i = 0; i <= width; i++) {
        const int on = i < width && inked[i];
        if (on && g0 >= 0 && (double)(i - prev) > split) {
            if (best0 < 0 || prev - g0 > best1 - best0)
                best0 = g0, best1 = prev;
            g0 = -1;
        }
        if (on) {
            if (g0 < 0)
                g0 = i;
            prev = i;
        }
        if (i == width && g0 >= 0 && (best0 < 0 || prev - g0 > best1 - best0))
            best0 = g0, best1 = prev;
    }
    if (best0 < 0)
        return 0;
    if ((best1 + 1 - best0) / per < ctx->s->ink_min_word * b->h)
        return 0;
    out[0] = b->a0 + best0 / per - 0.25 * b->h;
    out[1] = b->a0 + (best1 + 1) / per + 0.25 * b->h;
    return 1;
}

/* ink.ink_line(reach, b, others, following, gap) */
int hw_ink_line(hw_ctx *ctx, const hw_det *d, int b, const hw_ids *others, double following, double gap, double *out)
{
    double before, after;
    hw_row_bounds(ctx, b, others, following, &before, &after);
    return hw_ink_reach(ctx, d, b, before, after, gap, out);
}

/* ink.ink_extend(reach, columns, others, skip, gap): every line extended in place (skip: flags by line index in the
   reading of the columns one after the other, or NULL) */
int hw_ink_extend(hw_ctx *ctx, const hw_det *d, const hw_cols *cols, const hw_ids *others, const uint8_t *skip,
                  double gap)
{
    const hw_settings *s = ctx->s;
    hw_arena *a = &ctx->search;   /* (the scratch is used by ink_line) */
    double *starts = hw_take(a, (size_t)(cols->n + 1) * sizeof(double));
    int total = 0;
    for (int ci = 0; ci < cols->n; ci++)
        total += cols->col[ci].n;
    double *found = hw_take(a, (size_t)(2 * total + 2) * sizeof(double));
    double *v = hw_take(a, (size_t)(total + 1) * sizeof(double)), *work = hw_take(a, (size_t)(2 * total + 2) * sizeof(double));
    if (!starts || !found || !v || !work)
        return HW_FAIL;
    for (int ci = 0; ci < cols->n; ci++) {
        double m = 0;
        for (int i = 0; i < cols->col[ci].n; i++) {
            const double a0 = ctx->boxes[cols->col[ci].id[i]].a0;
            if (!i || a0 < m)
                m = a0;
        }
        starts[ci] = m;
    }
    int k = 0;
    for (int ci = 0; ci < cols->n; ci++) {
        const hw_ids *column = &cols->col[ci];
        double following = __builtin_inf();
        for (int j = 0; j < cols->n; j++)
            if (starts[j] > starts[ci] && starts[j] < following)
                following = starts[j];
        for (int i = 0; i < column->n; i++, k++) {
            const hw_obox *b = &ctx->boxes[column->id[i]];
            if (skip && skip[k]) {
                found[2 * i] = b->a0;
                found[2 * i + 1] = b->a1;
                continue;
            }
            const int done = hw_ink_line(ctx, d, column->id[i], others, following, gap, &found[2 * i]);
            if (done)
                return done;
        }
        if (column->n >= s->min_column_lines) {
            /* the words of a column start together */
            for (int i = 0; i < column->n; i++)
                v[i] = found[2 * i];
            const double m0 = hw_median(v, column->n, work);
            for (int i = 0; i < column->n; i++)
                v[i] = ctx->boxes[column->id[i]].h;
            const double start = m0 - s->ink_align * hw_median(v, column->n, work);
            for (int i = 0; i < column->n; i++) {
                const double a0 = ctx->boxes[column->id[i]].a0;
                const double inner = start < a0 ? start : a0;   /* min(b.a0, start) */
                if (inner > found[2 * i])                        /* max(a0, ...) */
                    found[2 * i] = inner;
            }
        }
        for (int i = 0; i < column->n; i++) {
            hw_obox *b = &ctx->boxes[column->id[i]];
            const double a0 = found[2 * i], a1 = found[2 * i + 1];
            if (b->ink == b->ink)
                b->ink += (b->a0 - a0) + (a1 - b->a1);
            b->a0 = a0;
            b->a1 = a1;
        }
    }
    return 0;
}

/* ---------- tests: the functions of the search on boxes given by their fields (identity with the Python) ---------- */

/* a box of fields (ux, uy, a0, a1, c, h, score, pixels, ink (NaN: None)), its index or -1 */
int hw_test_box(hw_ctx *ctx, const double *f)
{
    const int id = hw_box_new(ctx);
    if (id < 0)
        return HW_FAIL;
    hw_obox *b = &ctx->boxes[id];
    b->ux = f[0], b->uy = f[1], b->a0 = f[2], b->a1 = f[3], b->c = f[4], b->h = f[5], b->score = f[6];
    b->pixels = (int64_t)f[7];
    b->ink = f[8];
    return id;
}

/* what = 0: InkReach.reach(box, args[0], args[1], args[2]) -> out[0..1]; 1: InkReach.slot(box) -> out[0..1], 0 for
   None; 2: ink_line(box, others, following = args[0], gap = args[1]) -> out[0..1]; 3: band_max of the word map;
   4: InkStats.off_sheet(others) -> out flags; 5: InkStats.crossed_out(others) -> out flags. Returns the result of
   the function (< 0 on error). */
int hw_test_ink(hw_ctx *ctx, int what, int box, const int32_t *others, int n, const double *args, double *out)
{
    hw_det *d;
    if (hw_detections(ctx, &d) || ctx->fill <= 0)
        return HW_FAIL;
    hw_ids list = {(int32_t *)others, n};
    switch (what) {
    case 0:
        return hw_ink_reach(ctx, d, box, args[0], args[1], args[2], out);
    case 1:
        return hw_ink_slot(ctx, d, box, out);
    case 2:
        return hw_ink_line(ctx, d, box, &list, args[0], args[1], out);
    case 3: {
        const size_t m = (size_t)d->mh * d->mw;
        return hw_band_max(ctx, d->maps + (size_t)ctx->e->channels[HW_CH_WORD] * m, d->mh, d->mw, box, out);
    }
    case 4:
    case 5: {
        uint8_t *flags = hw_take(&ctx->search, (size_t)n + 1);
        if (!flags)
            return HW_FAIL;
        const int r = what == 4 ? hw_off_sheet(ctx, d, &list, flags) : hw_crossed_out(ctx, d, &list, flags);
        for (int i = 0; i < n; i++)
            out[i] = flags[i];
        return r;
    }
    }
    return HW_FAIL;
}

/* the gray of the paper (search.find_words: fill), set by the caller for the tests */
void hw_test_fill(hw_ctx *ctx, int fill)
{
    ctx->fill = fill;
}

/* tests: mark (set = 1) the state of the reading of the photo once its detection is made, then come back to it
   (set = 0): the boxes and objects made since are dropped */
static struct {
    int nboxes, nreduced;
    hw_arena search;
    hw_stats_crop *stats;
    int set;
} test_mark;

int hw_test_mark(hw_ctx *ctx, int set)
{
    if (set) {
        hw_det *d;
        if (hw_detections(ctx, &d))
            return HW_FAIL;
        test_mark.nboxes = ctx->nboxes;
        test_mark.nreduced = ctx->nreduced;
        test_mark.search = ctx->search;
        test_mark.stats = ctx->stats;
        test_mark.set = 1;
        return 0;
    }
    if (!test_mark.set)
        return HW_FAIL;
    ctx->nboxes = test_mark.nboxes;
    ctx->nreduced = test_mark.nreduced;
    ctx->search = test_mark.search;
    ctx->stats = test_mark.stats;
    return 0;
}

/* tests: the detection of the photo of the context made from maps given (HW_DETECTOR_OUTPUTS x 192 x 144, copied),
   as if the network had computed them on the whole photo (fuzzing of the search without a network) */
int hw_test_maps(hw_ctx *ctx, const float *maps)
{
    hw_det *d = hw_take(&ctx->search, sizeof(hw_det));
    const int mh = HW_DETECTOR_HEIGHT / 2, mw = HW_DETECTOR_WIDTH / 2;
    float *copy = hw_take(&ctx->search, (size_t)HW_DETECTOR_OUTPUTS * mh * mw * sizeof(float));
    if (!d || !copy || ctx->pw <= 0 || ctx->ph <= 0)
        return HW_FAIL;
    memcpy(copy, maps, (size_t)HW_DETECTOR_OUTPUTS * mh * mw * sizeof(float));
    memset(d, 0, sizeof *d);
    const double sw = (double)HW_DETECTOR_WIDTH / ctx->pw, sh = (double)HW_DETECTOR_HEIGHT / ctx->ph;
    const double s = sw < sh ? sw : sh;
    long long w = hw_round_half_even(ctx->pw * s), h = hw_round_half_even(ctx->ph * s);
    if (w < 1)
        w = 1;
    if (h < 1)
        h = 1;
    const int ox = (HW_DETECTOR_WIDTH - (int)w) / 2, oy = (HW_DETECTOR_HEIGHT - (int)h) / 2;
    const double at[4] = {-oy / 2.0, (oy + h) / 2.0, -ox / 2.0, (ox + w) / 2.0};
    for (int k = 0; k < 4; k++) {
        d->frame_side[d->frames] = k;
        d->frame_at[d->frames++] = at[k];
    }
    d->mh = mh;
    d->mw = mw;
    d->maps = copy;
    d->s = s;
    d->ox = ox;
    d->oy = oy;
    if (decode(ctx, d))
        return HW_FAIL;
    ctx->det = d;
    return 0;
}

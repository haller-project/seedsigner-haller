/*
 * Harness of the handwriting reader ported to C: see harness.h and
 * . Each function names the Python function it replaces;
 * the comments give the numpy or Python operation copied when its rounding
 * matters. To be compiled with -ffp-contract=off (no fused multiply-add: the
 * Python reference rounds every operation).
 */
#include <string.h>

#include "handwriting.h"
#include "harness.h"
#include "hw_base.h"


/* ---------- Image.reduce (Pillow libImaging/Reduce.c, 8-bit images) ---------- */

/* division_UINT32 of Pillow: 2^32 / (256 * divider), in float */
static uint32_t reduce_multiplier(int divider)
{
    const uint32_t max_dividend = (uint32_t)(1 << 8) * (uint32_t)divider;
    const float max_int = 4294967296.0f;
    return (uint32_t)(max_int / (float)max_dividend);
}

void hw_reduce_l(const uint8_t *in, int w, int h, int factor, uint8_t *out)
{
    const int n = factor, ow = (w - 1) / n + 1, nx = w / n, ny = h / n;
    if (n == 1) {
        memcpy(out, in, (size_t)w * h);
        return;
    }
    /* full blocks: ImagingReduce2x2 and 4x4 round by a shift, 3x3, 5x5 and NxN by a multiplier */
    const uint32_t amend = (uint32_t)(n * n / 2), multiplier = reduce_multiplier(n * n);
    for (int y = 0; y < ny; y++)
        for (int x = 0; x < nx; x++) {
            uint32_t ss = 0;
            for (int yy = y * n; yy < y * n + n; yy++)
                for (int xx = x * n; xx < x * n + n; xx++)
                    ss += in[(size_t)yy * w + xx];
            uint32_t v;
            if (n == 2)
                v = (ss + amend) >> 2;
            else if (n == 4)
                v = (ss + amend) >> 4;
            else
                v = ((ss + amend) * multiplier) >> 24;
            out[(size_t)y * ow + x] = (uint8_t)v;
        }
    /* ImagingReduceCorners: the partial last column, the partial last row, then their corner */
    if (w % n) {
        const int scale = (w % n) * n;
        const uint32_t m = reduce_multiplier(scale), a = (uint32_t)(scale / 2);
        for (int y = 0; y < ny; y++) {
            uint32_t ss = a;
            for (int yy = y * n; yy < y * n + n; yy++)
                for (int xx = nx * n; xx < w; xx++)
                    ss += in[(size_t)yy * w + xx];
            out[(size_t)y * ow + nx] = (uint8_t)((ss * m) >> 24);
        }
    }
    if (h % n) {
        const int scale = n * (h % n);
        const uint32_t m = reduce_multiplier(scale), a = (uint32_t)(scale / 2);
        for (int x = 0; x < nx; x++) {
            uint32_t ss = a;
            for (int yy = ny * n; yy < h; yy++)
                for (int xx = x * n; xx < x * n + n; xx++)
                    ss += in[(size_t)yy * w + xx];
            out[(size_t)ny * ow + x] = (uint8_t)((ss * m) >> 24);
        }
    }
    if (w % n && h % n) {
        const int scale = (w % n) * (h % n);
        const uint32_t m = reduce_multiplier(scale), a = (uint32_t)(scale / 2);
        uint32_t ss = a;
        for (int yy = ny * n; yy < h; yy++)
            for (int xx = nx * n; xx < w; xx++)
                ss += in[(size_t)yy * w + xx];
        out[(size_t)ny * ow + nx] = (uint8_t)((ss * m) >> 24);
    }
}

/* ---------- preprocess.py ---------- */


/* the line reduced to at most working_height rows (locate_word, unread_ink) */
typedef struct {
    int factor, w, h, n;
    const uint8_t *pixels;
} hw_line;

static void reduced_size(int w, int h, const hw_word_settings *s, int *factor, int *rw, int *rh)
{
    *factor = h > s->working_height ? (h + s->working_height - 1) / s->working_height : 1;
    *rw = (w - 1) / *factor + 1;
    *rh = (h - 1) / *factor + 1;
}

/* upper bound of hw_resample_work_size for a word of at most rw x rh pixels resized to input_height rows */
static size_t resample_bound(int rw, int rh, const hw_word_settings *s)
{
    const size_t ow = (size_t)s->max_input_width, oh = (size_t)s->input_height;
    /* ksize * out <= 2 * in + 3 * out for each pass (filterscale = max(in / out, 1), support 1) */
    const size_t taps = 2 * (size_t)rw + 3 * ow + 2 * (size_t)rh + 3 * oh;
    return taps * (sizeof(double) + sizeof(int32_t)) + 2 * (ow + oh) * sizeof(int) + ow * (size_t)rh + 64;
}

size_t hw_word_work_size(int w, int h, const hw_word_settings *s)
{
    if (w < 1 || h < 1)
        return 0;
    int f, rw, rh;
    reduced_size(w, h, s, &f, &rw, &rh);
    const size_t n = (size_t)rw * rh;
    const int r = rh / 4 > 4 ? rh / 4 : 4;
    const size_t box = (size_t)(rh + 2 * r + 2) * (rw + 2 * r + 2);
    return 16 * 8 + n                            /* reduced line */
           + 4 * n * sizeof(float)               /* a, background, ink, scratch */
           + box * sizeof(double)                /* integral image of box_mean */
           + 4 * n                               /* masks */
           + (size_t)(rh + 2) * sizeof(int32_t) + (size_t)(rw + 1) * sizeof(int32_t)
           + n                                   /* word */
           + resample_bound(rw, rh, s);
}

typedef struct {
    hw_line line;
    float *a, *bg, *ink, *scratch;
    double *box;
    uint8_t *m0, *m1, *m2, *m3, *word;
    int32_t *profile, *columns;
    void *resample;
    size_t resample_size;
    /* strongest: np.float64 under numpy 1, np.float32 under numpy 2 (kept exactly in a double) */
    double strongest;
} hw_word_state;

/*
 * The line reduced (Image.reduce), its ink relative to the local paper
 * brightness and the 99.5th percentile of the ink (preprocess.percentile):
 * the common start of locate_word and unread_ink.
 */
static int word_start(const uint8_t *gray, int w, int h, const hw_word_settings *s, void *work, size_t work_size,
                      hw_word_state *st)
{
    if (w < 1 || h < 1 || !gray || !work)
        return -1;
    int f, rw, rh;
    reduced_size(w, h, s, &f, &rw, &rh);
    const size_t n = (size_t)rw * rh;
    const int r = rh / 4 > 4 ? rh / 4 : 4;
    hw_arena ar = hw_arena_of(work, work_size);
    uint8_t *red = f > 1 ? hw_take(&ar, n) : NULL;
    st->a = hw_take(&ar, n * sizeof(float));
    st->bg = hw_take(&ar, n * sizeof(float));
    st->ink = hw_take(&ar, n * sizeof(float));
    st->scratch = hw_take(&ar, n * sizeof(float));
    st->box = hw_take(&ar, (size_t)(rh + 2 * r + 2) * (rw + 2 * r + 2) * sizeof(double));
    st->m0 = hw_take(&ar, n);
    st->m1 = hw_take(&ar, n);
    st->m2 = hw_take(&ar, n);
    st->m3 = hw_take(&ar, n);
    st->profile = hw_take(&ar, (size_t)(rh + 2) * sizeof(int32_t));
    st->columns = hw_take(&ar, (size_t)(rw + 1) * sizeof(int32_t));
    st->word = hw_take(&ar, n);
    st->resample_size = resample_bound(rw, rh, s);
    st->resample = hw_take(&ar, st->resample_size);
    if (ar.failed)
        return -1;
    if (f > 1)
        hw_reduce_l(gray, w, h, f, red);
    st->line = (hw_line){f, rw, rh, (int)n, f > 1 ? red : gray};
    for (size_t i = 0; i < n; i++)
        st->a[i] = (float)st->line.pixels[i];
    /* background = box_mean(a, max(4, line.height // 4)) */
    hw_box_mean(st->a, rh, rw, r, st->box, st->bg);
    /* ink = np.clip((background - a) / np.maximum(0.5 * background, 1), 0, 1), float32 throughout */
    for (size_t i = 0; i < n; i++) {
        const float half = 0.5f * st->bg[i];
        const float d = (st->bg[i] - st->a[i]) / (half > 1.0f ? half : 1.0f);
        st->ink[i] = d < 0.0f ? 0.0f : d > 1.0f ? 1.0f : d;
    }
    /* strongest = percentile(ink, 99.5) */
    if (hw_percentile_np(st->ink, n, 99.5, s->numpy2, st->scratch, &st->strongest))
        return -1;
    return 0;
}

/* strongest < 0.08: in float32 under numpy 2 (the Python float is weak), in float64 under numpy 1 */
static int too_faint(const hw_word_state *st, const hw_word_settings *s)
{
    return s->numpy2 ? (float)st->strongest < 0.08f : st->strongest < 0.08;
}

/*
 * max(floor, factor * strongest) as Python computes it: the product in
 * float32 under numpy 2 (np.float32 times a weak Python float), in float64
 * under numpy 1; Python's max keeps the floor unless the product is larger
 * (compared in float32 under numpy 2). *is_f32 tells which type the result
 * has under numpy 2 (np.float32, or the Python float floor).
 */
static double scaled_max(const hw_word_state *st, const hw_word_settings *s, double floor, double factor, int *is_f32)
{
    if (s->numpy2) {
        const float p = (float)factor * (float)st->strongest;
        *is_f32 = p > (float)floor;
        return *is_f32 ? (double)p : floor;
    }
    const double p = factor * st->strongest;
    *is_f32 = 0;
    return p > floor ? p : floor;
}

/* long_runs = lines & ~remove_long_runs(lines, min_length), then widened by one row up and down */
static void long_runs(const uint8_t *lines, int h, int w, int min_length, uint8_t *runs, uint8_t *tmp)
{
    const size_t n = (size_t)h * w;
    hw_remove_long_runs(lines, h, w, min_length, tmp);
    for (size_t i = 0; i < n; i++)
        tmp[i] = lines[i] & !tmp[i];
    /* long_runs[1:] |= long_runs[:-1]; long_runs[:-1] |= long_runs[1:] (numpy buffers the overlap of the first) */
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            const size_t i = (size_t)y * w + x;
            runs[i] = tmp[i] | (y > 0 ? tmp[i - w] : 0);
        }
    for (int y = 0; y < h - 1; y++)
        for (int x = 0; x < w; x++) {
            const size_t i = (size_t)y * w + x;
            runs[i] |= runs[i + w];
        }
}

/* preprocess.text_rows: rows [*y0, *y1) of the main line of text; 0 if none */
static int text_rows(const uint8_t *mask, int h, int w, int32_t *profile, int *y0, int *y1)
{
    int32_t top = 0;
    for (int y = 0; y < h; y++) {
        int32_t c = 0;
        for (int x = 0; x < w; x++)
            c += mask[(size_t)y * w + x];
        profile[y] = c;
        top = c > top ? c : top;
    }
    if (top == 0)
        return 0;
    const double p = 0.08 * (double)top, limit = p > 2 ? p : 2.0;   /* max(2, 0.08 * profile.max()) */
    int start = -1, nb = 0, best0 = 0, best1 = 0;
    long long best = -1;
    int b0 = 0, b1 = 0;   /* the block being built (blocks[-1]) */
    for (int y = 0; y <= h; y++) {
        const int on = y < h && (double)profile[y] > limit;
        if (on && start < 0)
            start = y;
        else if (!on && start >= 0) {
            if (nb && start - b1 <= 2)
                b1 = y;   /* blocks[-1][1] = y */
            else {
                if (nb) {   /* the previous block is final: max(blocks, key=sum), the first one on equality */
                    long long sum = 0;
                    for (int i = b0; i < b1; i++)
                        sum += profile[i];
                    if (sum > best) {
                        best = sum;
                        best0 = b0;
                        best1 = b1;
                    }
                }
                b0 = start;
                b1 = y;
                nb++;
            }
            start = -1;
        }
    }
    if (!nb)
        return 0;
    {
        long long sum = 0;
        for (int i = b0; i < b1; i++)
            sum += profile[i];
        if (sum > best) {
            best0 = b0;
            best1 = b1;
        }
    }
    while (best0 > 0 && profile[best0 - 1] > 0)
        best0--;
    while (best1 < h && profile[best1] > 0)
        best1++;
    *y0 = best0;
    *y1 = best1;
    return 1;
}

/*
 * preprocess.word_columns of rows [y0, y1) of mask: first and last column of
 * the groups kept; 0 if there is none (None).
 */
static int word_columns(const uint8_t *mask, int w, int y0, int y1, int height, int32_t *ink, int *first, int *last)
{
    long long total = 0;
    for (int x = 0; x < w; x++) {
        int32_t c = 0;
        for (int y = y0; y < y1; y++)
            c += mask[(size_t)y * w + x];
        ink[x] = c;
        total += c;
    }
    if (total == 0)
        return 0;
    const double limit = 0.03 * (double)total;
    int found = 0, g0 = -1, prev = -1;
    long long gsum = 0;
    for (int x = 0; x <= w; x++) {
        const int inked = x < w && ink[x] > 0;
        if (inked && g0 >= 0 && x - prev > height) {   /* np.diff(columns) > height: a new group */
            if ((double)gsum >= limit) {
                if (!found)
                    *first = g0;
                *last = prev;
                found = 1;
            }
            g0 = -1;
        }
        if (inked) {
            if (g0 < 0) {
                g0 = x;
                gsum = 0;
            }
            gsum += ink[x];
            prev = x;
        }
    }
    if (g0 >= 0 && (double)gsum >= limit) {
        if (!found)
            *first = g0;
        *last = prev;
        found = 1;
    }
    return found;
}

int hw_locate_word(const uint8_t *gray, int w, int h, const hw_word_settings *s, void *work, size_t work_size,
                   uint8_t *out, int *box)
{
    hw_word_state st;
    if (!out || !box || word_start(gray, w, h, s, work, work_size, &st))
        return -1;
    HW_TRACE("locate_word.line", HW_U8, st.line.h, st.line.w, 0, st.line.pixels);
    HW_TRACE("locate_word.ink", HW_F32, st.line.h, st.line.w, 0, st.ink);
    HW_TRACE("locate_word.strongest", HW_F64, 1, 0, 0, &st.strongest);
    if (too_faint(&st, s))
        return 0;
    const int rw = st.line.w, rh = st.line.h;
    const size_t n = (size_t)st.line.n;
    int is_f32;
    const float threshold = (float)scaled_max(&st, s, 0.06, 0.35, &is_f32);
    /* mask = ink > threshold; faint = ink > 0.5 * threshold (both compared in float32) */
    uint8_t *mask = st.m0, *faint = st.m1, *runs = st.m2;
    const float half = 0.5f * threshold;
    for (size_t i = 0; i < n; i++) {
        mask[i] = st.ink[i] > threshold;
        faint[i] = st.ink[i] > half;
    }
    int rule;
    if (s->rule_text_heights < 0)
        rule = rw / 4;
    else
        rule = (int)(s->rule_text_heights * (double)rh / s->rule_crop_heights);
    long_runs(faint, rh, rw, rule > 24 ? rule : 24, runs, st.m3);
    for (size_t i = 0; i < n; i++)
        mask[i] &= !runs[i];
    HW_TRACE("locate_word.mask", HW_U8, rh, rw, 0, mask);
    int y0, y1, c0, c1;
    if (!text_rows(mask, rh, rw, st.profile, &y0, &y1))
        return 0;
    const int height = y1 - y0;
    if (!word_columns(mask, rw, y0, y1, height, st.columns, &c0, &c1))
        return 0;
    {
        const int32_t found[4] = {y0, y1, c0, c1};
        HW_TRACE("locate_word.rows_columns", HW_I32, 4, 0, 0, found);
    }
    const int my = (int)(0.15 * height), mx = (int)(0.2 * height);
    y0 = y0 - my > 0 ? y0 - my : 0;
    y1 = y1 + my + 1 < rh ? y1 + my + 1 : rh;
    const int x0 = c0 - mx > 0 ? c0 - mx : 0, x1 = c1 + mx + 1 < rw ? c1 + mx + 1 : rw;
    const int ww = x1 - x0, wh = y1 - y0;
    /* (word * 255).astype(np.uint8), word = (ink * mask)[y0:y1, x0:x1] */
    for (int y = 0; y < wh; y++)
        for (int x = 0; x < ww; x++) {
            const size_t i = (size_t)(y + y0) * rw + x + x0;
            const float v = st.ink[i] * (mask[i] ? 1.0f : 0.0f);
            st.word[(size_t)y * ww + x] = (uint8_t)(v * 255.0f);
        }
    long long width = hw_round_half_even((double)ww * s->input_height / wh);
    width = width < 8 ? 8 : width;
    width = width > s->max_input_width ? s->max_input_width : width;
    if (hw_resample_work_size(ww, wh, (int)width, s->input_height, 1) > st.resample_size)
        return -1;
    if (hw_resample_l(st.word, ww, wh, (int)width, s->input_height, 1, st.resample, out))
        return -1;
    const int f = st.line.factor;
    box[0] = x0 * f;
    box[1] = y0 * f;
    box[2] = x1 * f;
    box[3] = y1 * f;
    return (int)width;
}

int hw_unread_ink(const uint8_t *gray, int w, int h, double share, const hw_word_settings *s, void *work,
                  size_t work_size, double *out)
{
    hw_word_state st;
    if (!out || word_start(gray, w, h, s, work, work_size, &st))
        return -1;
    *out = 0.0;
    if (too_faint(&st, s))
        return 0;
    const int rw = st.line.w, rh = st.line.h;
    const size_t n = (size_t)st.line.n;
    int thr_f32, faint_f32;
    const float threshold = (float)scaled_max(&st, s, 0.06, 0.35, &thr_f32);
    const double faint_threshold = scaled_max(&st, s, 0.03, share, &faint_f32);
    /* 0.7 * faint_threshold: float32 product when faint_threshold is a np.float32 (numpy 2), else float64 */
    const float faint_low = s->numpy2 && faint_f32 ? 0.7f * (float)faint_threshold : (float)(0.7 * faint_threshold);
    const float faint_high = (float)faint_threshold;
    /* faint = (box_mean(ink, 1) > faint_threshold) & (ink > 0.7 * faint_threshold) */
    hw_box_mean(st.ink, rh, rw, 1, st.box, st.scratch);
    uint8_t *faint = st.m0, *lines = st.m1, *runs = st.m2, *mask = st.m3;
    const float half = 0.5f * threshold;
    for (size_t i = 0; i < n; i++) {
        faint[i] = st.scratch[i] > faint_high && st.ink[i] > faint_low;
        lines[i] = faint[i] | (st.ink[i] > half);
    }
    long_runs(lines, rh, rw, rw / 4 > 24 ? rw / 4 : 24, runs, mask);
    for (size_t i = 0; i < n; i++) {
        mask[i] = st.ink[i] > threshold && !runs[i];
        faint[i] &= !runs[i];
    }
    int y0, y1, c0, c1, p0, p1;
    if (!text_rows(mask, rh, rw, st.profile, &y0, &y1))
        return 0;
    const int height = y1 - y0;
    if (!word_columns(mask, rw, y0, y1, height, st.columns, &c0, &c1)
        || !word_columns(faint, rw, y0, y1, height, st.columns, &p0, &p1))
        return 0;
    int widest = c0 - p0 > 0 ? c0 - p0 : 0;
    widest = p1 - c1 > widest ? p1 - c1 : widest;
    *out = (double)widest / (double)(height > 1 ? height : 1);
    return 0;
}

/* ---------- decoder.py, fingerprint.py: log-sums and fingerprint digits ---------- */



void hw_merge_space(const float *lp, int classes, int frames, float *out)
{
    memcpy(out, lp, (size_t)HW_NUM_CLASSES * frames * sizeof(float));
    if (classes > HW_NUM_CLASSES)
        for (int t = 0; t < frames; t++)
            out[t] = hw_logaddexpf_np(lp[t], lp[(size_t)HW_NUM_CLASSES * frames + t]);
}

void hw_combine_forms(const float *full, const float *shortf, int n, float penalty, int abbreviations, float *out,
                      float *lead)
{
    for (int i = 0; i < n; i++) {
        out[i] = full[i];
        lead[i] = -__builtin_inf();
        if (abbreviations && hw_is_finite(shortf[i])) {
            const float penalized = shortf[i] - penalty;
            lead[i] = penalized - full[i];
            out[i] = hw_logaddexpf_np(full[i], penalized);
        }
    }
}

/* p = np.exp(merge_space(log_probs).astype(np.float64)), HW_NUM_CLASSES x frames */
static void merged_probabilities(const float *lp, int classes, int frames, double *p)
{
    for (size_t i = 0; i < (size_t)HW_NUM_CLASSES * frames; i++)
        p[i] = hw_exp((double)lp[i]);
    if (classes > HW_NUM_CLASSES)
        for (int t = 0; t < frames; t++)
            p[t] = hw_exp((double)hw_logaddexpf_np(lp[t], lp[(size_t)HW_NUM_CLASSES * frames + t]));
}

size_t hw_number_work_size(int frames, int count)
{
    return ((size_t)HW_NUM_CLASSES * frames + 2 * (size_t)frames + 10 * (size_t)count) * sizeof(double);
}

void hw_number_probabilities(const float *lp, int classes, int frames, int count, double *work, double *out)
{
    double *p = work, *other = p + (size_t)HW_NUM_CLASSES * frames, *digit_sum = other + frames;
    double *run1 = digit_sum + frames, *gap1 = run1 + count, *run2 = gap1 + count, *gap2 = run2 + count;
    double *n1 = gap2 + count, *n2 = n1 + count, *n3 = n2 + count, *n4 = n3 + count;
    int *first = (int *)(n4 + count), *second = first + count;
    merged_probabilities(lp, classes, frames, p);
    /* other = p.sum(0) - digits.sum(0): sums over the rows, in their order */
    for (int t = 0; t < frames; t++) {
        double a = p[t], d = p[(size_t)HW_FIRST_DIGIT * frames + t];
        for (int c = 1; c < HW_NUM_CLASSES; c++)
            a += p[(size_t)c * frames + t];
        for (int c = HW_FIRST_DIGIT + 1; c < HW_NUM_CLASSES; c++)
            d += p[(size_t)c * frames + t];
        other[t] = a - d;
    }
    for (int i = 0; i < count; i++) {
        const int number = i + 1;
        first[i] = number >= 10 ? number / 10 : number;
        second[i] = number % 10;
        run1[i] = gap1[i] = run2[i] = gap2[i] = 0.0;
    }
    double start = 1.0;
    for (int t = 0; t < frames; t++) {
        const double o = other[t];
        const double *d = p + (size_t)HW_FIRST_DIGIT * frames + t;   /* d[k * frames]: digit k */
        for (int i = 0; i < count; i++) {
            const int two = i + 1 >= 10, repeat = two && first[i] == second[i];
            n1[i] = (start + run1[i]) * d[(size_t)first[i] * frames];
            n2[i] = (gap1[i] + run1[i]) * o;
            n3[i] = two ? (run2[i] + gap1[i] + (repeat ? 0.0 : run1[i])) * d[(size_t)second[i] * frames] : 0.0;
            n4[i] = (gap2[i] + run2[i]) * o;
        }
        for (int i = 0; i < count; i++) {
            run1[i] = n1[i];
            gap1[i] = n2[i];
            run2[i] = n3[i];
            gap2[i] = n4[i];
        }
        start = start * o;
    }
    for (int i = 0; i < count; i++)
        out[i] = i + 1 >= 10 ? run2[i] + gap2[i] : run1[i] + gap1[i];
}


static void log_total(const double *h_on, const double *h_off, int count, int batch, int length, double log_scale,
                      double *flat, double *out);

size_t hw_digit_posteriors_work_size(int frames, int length, int count, int longest)
{
    return ((size_t)HW_NUM_CLASSES * frames                 /* p */
            + (size_t)length * 16                          /* mask */
            + (size_t)count * (1 + 2 * longest)            /* start, q_on, q_off */
            + 2 * (size_t)count * length * 16              /* h_on, h_off */
            + (size_t)frames * length * 16 + frames        /* entering, scales */
            + (size_t)count * (length * 17 + 16 + longest) /* work of hw_fp_lattice */
            + 6 * (size_t)length * 16) * sizeof(double);   /* backward pass */
}

int hw_digit_posteriors(const float *lp, int classes, int frames, int length, int count, int longest,
                        const int32_t *labels, const double *valid, const double *differs, const int32_t *last,
                        const uint8_t *same_as_last, const int32_t *hex_classes, double *work,
                        double *log_likelihood, double *posterior)
{
    const int cell = length * 16;
    double *p = work, *mask = p + (size_t)HW_NUM_CLASSES * frames, *start = mask + cell;
    double *q_on = start + count, *q_off = q_on + (size_t)count * longest, *h_on = q_off + (size_t)count * longest;
    double *h_off = h_on + (size_t)count * cell, *entering = h_off + (size_t)count * cell;
    double *scales = entering + (size_t)frames * cell, *lattice = scales + frames;
    double *b_on = lattice + (size_t)count * (length * 17 + 16 + longest), *b_off = b_on + cell;
    double *onward = b_off + cell, *n_on = onward + cell, *n_off = n_on + cell, *total = n_off + cell;
    merged_probabilities(lp, classes, frames, p);
    for (int i = 0; i < cell; i++)
        mask[i] = 1.0;
    for (int k = 0; k < count; k++)
        start[k] = 1.0;
    memset(q_on, 0, (size_t)count * longest * sizeof(double));
    memset(q_off, 0, (size_t)count * longest * sizeof(double));
    memset(h_on, 0, (size_t)count * cell * sizeof(double));
    memset(h_off, 0, (size_t)count * cell * sizeof(double));
    double log_scale = 0.0;
    if (frames)
        hw_fp_lattice(p, HW_NUM_CLASSES, frames, mask, 1, length, count, longest, labels, valid, differs, last,
                      same_as_last, hex_classes, start, q_on, q_off, h_on, h_off, &log_scale, entering, scales,
                      lattice);
    double ll;
    log_total(h_on, h_off, count, 1, length, log_scale, lattice, &ll);   /* the work of hw_fp_lattice is free again */
    HW_TRACE("digit_posteriors.p", HW_F64, HW_NUM_CLASSES, frames, 0, p);
    HW_TRACE("digit_posteriors.entering", HW_F64, frames, length, 16, entering);
    HW_TRACE("digit_posteriors.scales", HW_F64, frames, 0, 0, scales);
    if (!hw_is_finite(ll)) {
        *log_likelihood = -__builtin_inf();
        for (int i = 0; i < cell; i++)
            posterior[i] = 1.0 / 16;
        return 0;
    }
    *log_likelihood = ll;
    for (int i = 0; i < cell; i++) {
        b_on[i] = 0.0;
        b_off[i] = 0.0;
    }
    for (int c = 0; c < 16; c++)
        b_on[(length - 1) * 16 + c] = b_off[(length - 1) * 16 + c] = 1.0;
    double back_scale = 0.0;
    {
        const double e = hw_exp((scales[frames - 1] + back_scale) - ll);
        const double *en = entering + (size_t)(frames - 1) * cell;
        for (int i = 0; i < cell; i++)
            posterior[i] = en[i] * b_on[i] * e;
    }
    for (int t = frames - 2; t >= 0; t--) {
        const double blank = p[t + 1];
        double digits[16];
        for (int c = 0; c < 16; c++)
            digits[c] = p[(size_t)hex_classes[c] * frames + t + 1];
        for (int j = 0; j < length; j++)
            for (int c = 0; c < 16; c++)
                onward[j * 16 + c] = j < length - 1 ? digits[c] * b_on[(j + 1) * 16 + c] : 0.0;
        for (int j = 0; j < length; j++)
            total[j] = hw_sum_np(onward + j * 16, 16);
        double top_on = b_on[0], top_off = b_off[0];
        for (int j = 0; j < length; j++)
            for (int c = 0; c < 16; c++) {
                const int i = j * 16 + c;
                n_on[i] = digits[c] * b_on[i] + blank * b_off[i] + total[j] - onward[i];
                n_off[i] = blank * b_off[i] + total[j];
            }
        top_on = n_on[0];
        top_off = n_off[0];
        for (int i = 1; i < cell; i++) {
            top_on = n_on[i] > top_on ? n_on[i] : top_on;
            top_off = n_off[i] > top_off ? n_off[i] : top_off;
        }
        const double scale = top_off > top_on ? top_off : top_on;   /* max(b_on.max(), b_off.max()) */
        if (scale <= 0)
            break;
        for (int i = 0; i < cell; i++) {
            b_on[i] = n_on[i] / scale;
            b_off[i] = n_off[i] / scale;
        }
        back_scale += hw_log(scale);
        if (hw_is_finite(scales[t])) {
            const double e = hw_exp((scales[t] + back_scale) - ll);
            const double *en = entering + (size_t)t * cell;
            for (int i = 0; i < cell; i++)
                posterior[i] += en[i] * b_on[i] * e;
        }
    }
    return 0;
}

/* ---------- boxes.rectified_crop: a quad of the photo cut out and straightened ---------- */


/* np.linalg.norm of a 2-vector: sqrt of its dot product with itself */
static double norm2(double x, double y)
{
    return __builtin_sqrt(x * x + y * y);
}

void hw_crop_size(const double *quad, int *w, int *h)
{
    const double *q = quad;   /* (x, y) of the 4 corners, clockwise from the top left */
    const long long cw = hw_round_np((norm2(q[2] - q[0], q[3] - q[1]) + norm2(q[4] - q[6], q[5] - q[7])) / 2);
    const long long ch = hw_round_np((norm2(q[6] - q[0], q[7] - q[1]) + norm2(q[4] - q[2], q[5] - q[3])) / 2);
    *w = cw > 4 ? (int)cw : 4;
    *h = ch > 4 ? (int)ch : 4;
}

/*
 * Solution of the 8 x 8 system a x = b (row-major a) by LU with partial
 * pivoting as reference LAPACK dgesv does it (dgetf2: first largest pivot,
 * column scaled by the reciprocal of the pivot, rank-one update; dgetrs:
 * forward then backward substitution). Returns 1 for a singular matrix.
 */
static int solve8(double a[8][8], double b[8])
{
    int piv[8];
    for (int j = 0; j < 8; j++) {
        int p = j;
        double best = a[j][j] < 0 ? -a[j][j] : a[j][j];
        for (int i = j + 1; i < 8; i++) {
            const double v = a[i][j] < 0 ? -a[i][j] : a[i][j];
            if (v > best) {
                best = v;
                p = i;
            }
        }
        piv[j] = p;
        if (a[p][j] == 0.0)
            return 1;
        if (p != j)
            for (int k = 0; k < 8; k++) {
                const double t = a[j][k];
                a[j][k] = a[p][k];
                a[p][k] = t;
            }
        const double r = 1.0 / a[j][j];
        for (int i = j + 1; i < 8; i++)
            a[i][j] *= r;
        for (int i = j + 1; i < 8; i++)
            for (int k = j + 1; k < 8; k++)
                a[i][k] -= a[i][j] * a[j][k];
    }
    for (int j = 0; j < 8; j++)
        if (piv[j] != j) {
            const double t = b[j];
            b[j] = b[piv[j]];
            b[piv[j]] = t;
        }
    for (int j = 0; j < 8; j++)
        for (int i = j + 1; i < 8; i++)
            b[i] -= b[j] * a[i][j];
    for (int j = 7; j >= 0; j--) {
        b[j] /= a[j][j];
        for (int i = 0; i < j; i++)
            b[i] -= b[j] * a[i][j];
    }
    return 0;
}

int hw_homography(const double *src, const double *dst, double *coefficients)
{
    double a[8][8], b[8];
    for (int k = 0; k < 4; k++) {
        const double u = dst[2 * k], v = dst[2 * k + 1], x = src[2 * k], y = src[2 * k + 1];
        const double r0[8] = {u, v, 1, 0, 0, 0, -x * u, -x * v}, r1[8] = {0, 0, 0, u, v, 1, -y * u, -y * v};
        memcpy(a[2 * k], r0, sizeof r0);
        memcpy(a[2 * k + 1], r1, sizeof r1);
        b[2 * k] = x;
        b[2 * k + 1] = y;
    }
    if (solve8(a, b))
        return 1;
    memcpy(coefficients, b, sizeof b);
    return 0;
}

/* FLOOR of Pillow (Geometry.c) */
static int floor_pil(double v)
{
    if (v >= 0.0)
        return (int)v;
    const int i = (int)v;
    return (double)i == v ? i : i - 1;
}

void hw_transform_perspective(const uint8_t *in, int w, int h, const double *a, int ow, int oh, int fill,
                              uint8_t *out)
{
    /* ImagingGenericTransform with perspective_transform and bilinear_filter8, image made by Image.new(fill) */
    for (int y = 0; y < oh; y++)
        for (int x = 0; x < ow; x++) {
            const double xi = x + 0.5, yi = y + 0.5;
            double xin = (a[0] * xi + a[1] * yi + a[2]) / (a[6] * xi + a[7] * yi + 1);
            double yin = (a[3] * xi + a[4] * yi + a[5]) / (a[6] * xi + a[7] * yi + 1);
            uint8_t *o = out + (size_t)y * ow + x;
            if (xin < 0.0 || xin >= w || yin < 0.0 || yin >= h) {   /* outside: the fill color of Image.new */
                *o = (uint8_t)fill;
                continue;
            }
            xin -= 0.5;
            yin -= 0.5;
            const int xx = floor_pil(xin), yy = floor_pil(yin);
            const double dx = xin - xx, dy = yin - yy;
            const int yc = yy < 0 ? 0 : yy < h ? yy : h - 1;
            const int x0 = xx < 0 ? 0 : xx < w ? xx : w - 1, x1 = xx + 1 < 0 ? 0 : xx + 1 < w ? xx + 1 : w - 1;
            const uint8_t *row = in + (size_t)yc * w;
            double v1 = row[x0] + (row[x1] - row[x0]) * dx, v2;
            if (yy + 1 >= 0 && yy + 1 < h) {
                row = in + (size_t)(yy + 1) * w;
                v2 = row[x0] + (row[x1] - row[x0]) * dx;
            } else
                v2 = v1;
            v1 = v1 + (v2 - v1) * dy;
            *o = (uint8_t)v1;
        }
}

int hw_rectified_crop(const uint8_t *photo, int w, int h, const double *quad, int fill, int capacity, uint8_t *out,
                      int *size)
{
    int cw, ch;
    hw_crop_size(quad, &cw, &ch);
    size[0] = cw;
    size[1] = ch;
    if ((long long)cw * ch > capacity)
        return 2;
    const double dst[8] = {0, 0, cw, 0, cw, ch, 0, ch};
    double a[8];
    if (hw_homography(quad, dst, a))
        return 1;
    HW_TRACE("rectified_crop.coefficients", HW_F64, 8, 0, 0, a);
    hw_transform_perspective(photo, w, h, a, cw, ch, fill, out);
    return 0;
}


/* ---------- ink.InkReach.columns: strokes of a strip along a line ---------- */

size_t hw_ink_work_size(int rows, int width)
{
    const size_t n = (size_t)rows * width;
    return 3 * n * sizeof(float) + (size_t)(rows + 4) * (width + 4) * sizeof(double) + 3 * n + 4 * (size_t)width
           * sizeof(int32_t) + 64;
}

int hw_ink_columns(const uint8_t *strip, int rows, int width, int top, int bottom, int c0, int c1,
                   const hw_ink_settings *s, void *work, size_t work_size, uint8_t *inked, uint8_t *dark,
                   double *middle)
{
    if (rows < 1 || width < 1)
        return -1;
    const size_t n = (size_t)rows * width;
    hw_arena ar = hw_arena_of(work, work_size);
    float *a = hw_take(&ar, n * sizeof(float)), *scratch = hw_take(&ar, n * sizeof(float)), *box = hw_take(&ar, n * sizeof(float));
    double *integral = hw_take(&ar, (size_t)(rows + 4) * (width + 4) * sizeof(double));
    uint8_t *mask = hw_take(&ar, n), *runs = hw_take(&ar, n), *inside_mask = hw_take(&ar, n);
    int32_t *counts = hw_take(&ar, (size_t)width * sizeof(int32_t)), *band = hw_take(&ar, (size_t)width * sizeof(int32_t));
    int32_t *weighted = hw_take(&ar, (size_t)width * sizeof(int32_t)), *column_dark = hw_take(&ar, (size_t)width * sizeof(int32_t));
    if (ar.failed)
        return -1;
    (void)inside_mask;
    for (size_t i = 0; i < n; i++)
        a[i] = (float)strip[i];
    /* background = percentile(a, 90); ink = percentile(inside, 3), inside = a[top:bottom, c0:c1] (numpy slices) */
    double background, ink;
    if (hw_percentile_np(a, n, 90, s->numpy2, scratch, &background))
        return -1;
    top = top < 0 ? 0 : top > rows ? rows : top;
    bottom = bottom < top ? top : bottom > rows ? rows : bottom;
    c0 = c0 < 0 ? 0 : c0 > width ? width : c0;
    c1 = c1 < c0 ? c0 : c1 > width ? width : c1;
    const size_t inside = (size_t)(bottom - top) * (c1 - c0);
    if (inside) {
        size_t m = 0;
        for (int y = top; y < bottom; y++)
            for (int x = c0; x < c1; x++)
                box[m++] = a[(size_t)y * width + x];
        if (hw_percentile_np(box, inside, 3, s->numpy2, scratch, &ink))
            return -1;
    } else
        ink = background;
    {
        const double levels[2] = {background, ink};
        HW_TRACE("ink_columns.levels", HW_F64, 2, 0, 0, levels);
    }
    if (background - ink < s->contrast)
        return 0;
    /* mask = a < background - INK_LEVEL * (background - ink), compared in float32 */
    const float limit = (float)(background - s->level * (background - ink));
    for (size_t i = 0; i < n; i++)
        mask[i] = a[i] < limit;
    /* dark = mask.mean(0) >= INK_DARK */
    for (int x = 0; x < width; x++) {
        int32_t c = 0;
        for (int y = 0; y < rows; y++)
            c += mask[(size_t)y * width + x];
        column_dark[x] = (double)c / rows >= s->dark;
    }
    /* mask = remove_long_runs(mask, max(3, int(INK_RULE * rows / 2))) */
    const int rule = (int)(s->rule * rows / 2);
    hw_remove_long_runs(mask, rows, width, rule > 3 ? rule : 3, runs);
    /* mask &= box_mean(mask.astype(np.float32), 1) >= 2.5 / 9 */
    for (size_t i = 0; i < n; i++)
        a[i] = (float)runs[i];
    hw_box_mean(a, rows, width, 1, integral, box);
    const float isolated = (float)(2.5 / 9);
    for (size_t i = 0; i < n; i++)
        mask[i] = runs[i] && box[i] >= isolated;
    HW_TRACE("ink_columns.mask", HW_U8, rows, width, 0, mask);
    /* inked = mask[top:bottom].sum(0) >= max(2, INK_THICK * rows / 2) */
    const double t = s->thick * rows / 2, thick = t > 2 ? t : 2.0;
    for (int x = 0; x < width; x++) {
        int32_t b = 0, c = 0, w = 0;
        for (int y = 0; y < rows; y++) {
            const int m = mask[(size_t)y * width + x];
            if (y >= top && y < bottom)
                b += m;
            c += m;
            w += m * y;
        }
        band[x] = b;
        counts[x] = c;
        weighted[x] = w;
    }
    /* dark = np.convolve(dark, np.ones(2 * near + 1))[near:near + len(dark)] > 0: a dark column within near */
    const int e = (int)(s->edge * rows / 2), near = e > 1 ? e : 1;
    for (int x = 0; x < width; x++) {
        int any = 0;
        for (int j = x - near; j <= x + near && !any; j++)
            any = j >= 0 && j < width && column_dark[j];
        dark[x] = (uint8_t)any;
        inked[x] = (double)band[x] >= thick && !any;
        /* middle = (mean row of the ink - rows / 2) / (rows / 2), NaN without ink */
        const double half = rows / 2.0;
        middle[x] = counts[x] > 0 ? ((double)weighted[x] / (double)counts[x] - half) / half : __builtin_nan("");
    }
    return 1;
}


/* ---------- fingerprint.forward: log-likelihood of a line under each mask of digits ---------- */

/*
 * Lattice.log_total of a lattice run with `batch` masks: h_on[:, :, -1].sum((0, 2)) + h_off[:, :, -1].sum((0, 2)),
 * np.log, plus the log scale. numpy reduces a single mask through a buffer (one pairwise sum over the count x 16
 * values, prefix after prefix) and several masks prefix by prefix (a pairwise sum of 16 values each, added in turn
 * to 0): both verified on random values under numpy 1.25 and 2.5.
 */
static void log_total(const double *h_on, const double *h_off, int count, int batch, int length, double log_scale,
                      double *flat, double *out)
{
    for (int b = 0; b < batch; b++) {
        double sums[2];
        for (int part = 0; part < 2; part++) {
            const double *h = part ? h_off : h_on;
            if (batch == 1) {
                for (int k = 0; k < count; k++)
                    memcpy(flat + k * 16, h + ((size_t)k * length + length - 1) * 16, 16 * sizeof(double));
                sums[part] = hw_sum_np(flat, count * 16);
            } else {
                double acc = 0.0;
                for (int k = 0; k < count; k++)
                    acc += hw_pairwise(h + (((size_t)k * batch + b) * length + length - 1) * 16, 16);
                sums[part] = acc;
            }
        }
        out[b] = hw_log(sums[0] + sums[1]) + log_scale;
    }
}

size_t hw_fp_forward_work_size(int frames, int batch, int length, int count, int longest)
{
    return ((size_t)HW_NUM_CLASSES * frames + (size_t)count * (1 + 2 * longest)
            + 2 * (size_t)count * batch * length * 16
            + (size_t)count * (batch * length * 17 + 16 + longest) + (size_t)count * 16) * sizeof(double);
}

void hw_fp_forward(const float *lp, int classes, int frames, const double *mask, int batch, int length, int count,
                   int longest, const int32_t *labels, const double *valid, const double *differs,
                   const int32_t *last, const uint8_t *same_as_last, const int32_t *hex_classes, double *work,
                   double *out)
{
    const size_t cell = (size_t)batch * length * 16;
    double *p = work, *start = p + (size_t)HW_NUM_CLASSES * frames, *q_on = start + count;
    double *q_off = q_on + (size_t)count * longest, *h_on = q_off + (size_t)count * longest;
    double *h_off = h_on + (size_t)count * cell, *lattice = h_off + (size_t)count * cell;
    double *flat = lattice + (size_t)count * (batch * length * 17 + 16 + longest);
    merged_probabilities(lp, classes, frames, p);
    for (int k = 0; k < count; k++)
        start[k] = 1.0;
    memset(q_on, 0, (size_t)count * longest * sizeof(double));
    memset(q_off, 0, (size_t)count * longest * sizeof(double));
    memset(h_on, 0, (size_t)count * cell * sizeof(double));
    memset(h_off, 0, (size_t)count * cell * sizeof(double));
    double log_scale = 0.0;
    if (frames)
        hw_fp_lattice(p, HW_NUM_CLASSES, frames, mask, batch, length, count, longest, labels, valid, differs, last,
                      same_as_last, hex_classes, start, q_on, q_off, h_on, h_off, &log_scale, NULL, NULL, lattice);
    log_total(h_on, h_off, count, batch, length, log_scale, flat, out);
}


/* ---------- CTC of a short text: fingerprint.text_log_likelihood, numbers.ctc_log_probs ---------- */

/*
 * log P(labels | frames) by the CTC forward algorithm, blank = class 0, on lp (HW_NUM_CLASSES x frames float32,
 * merged), in float64 with numpy's logaddexp: the states of a step are computed from those of the previous one, the
 * skip transitions after the others (the order of the numpy code). work: 2 * (2 * length + 1) doubles.
 */
static double ctc_text(const float *lp, int frames, const int32_t *labels, int length, double *work)
{
    if (length < 0 || frames < 1)
        return -__builtin_inf();
    const int n = 2 * length + 1;
    double *a = work, *previous = work + n;
    for (int i = 0; i < n; i++)
        a[i] = -__builtin_inf();
#define EXT(i) ((i) % 2 ? labels[(i) / 2] : 0)
    a[0] = (double)lp[0];
    if (n > 1)
        a[1] = (double)lp[(size_t)EXT(1) * frames];
    for (int t = 1; t < frames; t++) {
        memcpy(previous, a, (size_t)n * sizeof(double));
        for (int i = 1; i < n; i++)
            a[i] = hw_logaddexp_np(previous[i], previous[i - 1]);
        for (int i = 3; i < n; i += 2)
            if (labels[i / 2] != labels[i / 2 - 1])
                a[i] = hw_logaddexp_np(a[i], previous[i - 2]);
        for (int i = 0; i < n; i++)
            a[i] = a[i] + (double)lp[(size_t)EXT(i) * frames + t];
    }
#undef EXT
    return n > 1 ? hw_logaddexp_np(a[n - 1], a[n - 2]) : a[0];
}

double hw_text_log_likelihood(const float *lp, int frames, const int32_t *labels, int length, double *work)
{
    return ctc_text(lp, frames, labels, length, work);
}

void hw_number_ctc(const float *lp, int frames, int count, const int32_t *labels, const int32_t *lengths,
                   const int32_t *values, int max_number, double *work, double *out)
{
    double *scores = work, *scratch = work + max_number;
    for (int v = 0; v < max_number; v++)
        scores[v] = -__builtin_inf();
    /* np.logaddexp.at(scores, values, ctc_log_probs(...)), in the order of the labels */
    for (int i = 0; i < count; i++) {
        const double x = ctc_text(lp, frames, labels + 2 * i, lengths[i], scratch);
        scores[values[i]] = hw_logaddexp_np(scores[values[i]], x);
    }
    /* np.exp(scores - np.logaddexp.reduce(scores)) */
    double total = scores[0];
    for (int v = 1; v < max_number; v++)
        total = hw_logaddexp_np(total, scores[v]);
    for (int v = 0; v < max_number; v++)
        out[v] = hw_exp(scores[v] - total);
}

/* ---------- entry points of the tests of hw_base.h (tests/test_handwriting_harness_ref.py) ---------- */

int hw_test_median(const double *x, int n, double *work, double *out)
{
    return hw_median_np(x, (size_t)n, work, out);
}

int hw_test_median_f(const float *x, int n, float *work, float *out)
{
    return hw_median_f_np(x, (size_t)n, work, out);
}

double hw_test_mean(const double *x, int n)
{
    return hw_mean_np(x, (size_t)n);
}

float hw_test_sum_f(const float *x, int n)
{
    return hw_pairwise_f(x, (size_t)n);
}

static int compare_keys(const void *a, const void *b, const void *context)
{
    const double *keys = context, x = keys[*(const int32_t *)a], y = keys[*(const int32_t *)b];
    return x < y ? -1 : x > y;
}

/* indices of the n keys in stable order of the keys (np.argsort(keys, kind="stable")) */
void hw_test_argsort(const double *keys, int n, int32_t *out, int32_t *tmp)
{
    for (int i = 0; i < n; i++)
        out[i] = i;
    hw_stable_sort(out, (size_t)n, sizeof(int32_t), compare_keys, keys, tmp);
}


/* ---------- trace of the intermediate state (hw_base.h) ---------- */

hw_trace_state hw_trace_now;

void hw_trace_begin(void *buffer, size_t size)
{
    hw_trace_now.buffer = buffer;
    hw_trace_now.size = size;
    hw_trace_now.used = 0;
    hw_trace_now.dropped = 0;
}

size_t hw_trace_end(int *dropped)
{
    const size_t used = hw_trace_now.used;
    if (dropped)
        *dropped = hw_trace_now.dropped;
    hw_trace_now.buffer = NULL;
    return used;
}

void hw_trace_put(const char *name, int type, int d0, int d1, int d2, const void *data)
{
    static const size_t sizes[] = {0, 1, 4, 4, 8};
    const size_t name_length = strlen(name), padded = (name_length + 7) & ~(size_t)7;
    const size_t count = (size_t)(d0 > 0 ? d0 : 1) * (d1 > 0 ? d1 : 1) * (d2 > 0 ? d2 : 1);
    const size_t bytes = count * sizes[type], data_padded = (bytes + 7) & ~(size_t)7;
    const size_t total = 8 + padded + 24 + data_padded;
    if (hw_trace_now.used + total > hw_trace_now.size) {
        hw_trace_now.dropped++;
        return;
    }
    uint8_t *p = hw_trace_now.buffer + hw_trace_now.used;
    const uint32_t head[2] = {0x52545748u, (uint32_t)name_length};   /* "HWTR" */
    memcpy(p, head, 8);
    memset(p + 8, 0, padded);
    memcpy(p + 8, name, name_length);
    const int32_t shape[6] = {type, (d0 > 0) + (d1 > 0) + (d2 > 0), d0, d1, d2, 0};
    memcpy(p + 8 + padded, shape, 24);
    memset(p + 8 + padded + 24, 0, data_padded);
    memcpy(p + 8 + padded + 24, data, bytes);
    hw_trace_now.used += total;
}

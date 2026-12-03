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

typedef struct { const uint8_t *in; int w, h; const double *a; int ow, oh, fill; uint8_t *out; } transform_job;

/* rows [y0, y1) of hw_transform_perspective */
static void transform_part(void *ctx, int part)
{
    const transform_job *j = ctx;
    const uint8_t *in = j->in;
    const int w = j->w, h = j->h, ow = j->ow, fill = j->fill, y0 = part ? j->oh / 2 : 0, y1 = part ? j->oh : j->oh / 2;
    const double *a = j->a;
    uint8_t *out = j->out;
    for (int y = y0; y < y1; y++)
        for (int x = 0; x < ow; x++) {
            const double xi = x + 0.5, yi = y + 0.5;
            double xin = (a[0] * xi + a[1] * yi + a[2]) / (a[6] * xi + a[7] * yi + 1);
            double yin = (a[3] * xi + a[4] * yi + a[5]) / (a[6] * xi + a[7] * yi + 1);
            uint8_t *o = out + (size_t)y * ow + x;
            /* outside: the fill color of Image.new; a NaN (degenerate quad) too, where Pillow converts it to int */
            if (!(xin >= 0.0 && xin < w && yin >= 0.0 && yin < h)) {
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

void hw_transform_perspective(const uint8_t *in, int w, int h, const double *a, int ow, int oh, int fill,
                              uint8_t *out)
{
    /* ImagingGenericTransform with perspective_transform and bilinear_filter8, image made by Image.new(fill); the rows
     * in two halves (hw_halves) */
    transform_job j = {in, w, h, a, ow, oh, fill, out};
    hw_halves(transform_part, &j);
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


/* ---------- checksum.Analysis: choice of the seed among the readings of its words ---------- */

#define HW_AN_OTHERS 8   /* other words kept per uncertain position (Analysis._mark adds at most 3) */

typedef struct {
    int n, rs, os, width, compensated, m, nvalid, status, nmarked;
    double min_alternative, chance, total, confidence;
} an_head;

typedef struct {
    an_head *h;
    int32_t *rcount, *rid, *best, *ocount, *oid, *oj, *opt, *vidx, *mnemonic, *order, *ucount, *uid, *sort_a, *sort_b,
        *out;
    double *rp, *ologq, *logp, *p, *vsum, *bsum, *q, *q_out, *w;
    uint8_t *valid, *marked;
    void *beam_work;
} an_view;

/* the arrays of the state, cut in the same order for the same sizes from `base` (offsets only if base is NULL);
   returns the bytes needed */
static size_t an_layout(uint8_t *base, int n, int rs, int os, int width, an_view *v)
{
    size_t at = 0;
#define AN_TAKE(member, bytes) (v->member = base ? (void *)(base + at) : NULL, at += ((size_t)(bytes) + 7) & ~(size_t)7)
    const size_t nr = (size_t)n * rs, no = (size_t)n * os, cand = (size_t)rs + 1;
    const size_t scratch = (size_t)(rs > width ? rs : width) > (size_t)n ? (size_t)(rs > width ? rs : width) : (size_t)n;
    AN_TAKE(h, sizeof(an_head));
    AN_TAKE(rcount, n * sizeof(int32_t));
    AN_TAKE(rid, nr * sizeof(int32_t));
    AN_TAKE(rp, nr * sizeof(double));
    AN_TAKE(best, n * sizeof(int32_t));
    AN_TAKE(ocount, n * sizeof(int32_t));
    AN_TAKE(oid, no * sizeof(int32_t));
    AN_TAKE(oj, no * sizeof(int32_t));
    AN_TAKE(ologq, no * sizeof(double));
    AN_TAKE(logp, width * sizeof(double));
    AN_TAKE(p, width * sizeof(double));
    AN_TAKE(opt, (size_t)width * n * sizeof(int32_t));
    AN_TAKE(valid, width);
    AN_TAKE(vsum, no * sizeof(double));
    AN_TAKE(bsum, no * sizeof(double));
    AN_TAKE(vidx, width * sizeof(int32_t));
    AN_TAKE(mnemonic, n * sizeof(int32_t));
    AN_TAKE(order, n * sizeof(int32_t));
    AN_TAKE(ucount, n * sizeof(int32_t));
    AN_TAKE(uid, (size_t)n * HW_AN_OTHERS * sizeof(int32_t));
    AN_TAKE(marked, n);
    AN_TAKE(sort_a, cand * sizeof(int32_t));
    AN_TAKE(sort_b, cand * sizeof(int32_t));
    AN_TAKE(out, cand * sizeof(int32_t));
    AN_TAKE(q, cand * sizeof(double));
    AN_TAKE(q_out, cand * sizeof(double));
    AN_TAKE(w, scratch * sizeof(double));   /* w and beam_work: the work of the run (hw_analysis_compact) */
    AN_TAKE(beam_work, hw_seed_beam_work_size(n, os, width));
#undef AN_TAKE
    return at;
}

size_t hw_analysis_size(int n, int stride, int max_readings, int width)
{
    if (n < 1 || stride < 1 || max_readings < 1 || width < 1)
        return 0;
    an_view v;
    return an_layout(NULL, n, stride, max_readings < stride ? max_readings : stride, width, &v);
}


static double an_abs(double x)
{
    return x < 0 ? -x : x;
}

/* sum() of Python over n >= 1 floats from the integer 0: plain (up to 3.11) or compensated (Neumaier, from 3.12) */
static double py_sum(const double *x, int n, int compensated)
{
    double hi = 0.0 + x[0], lo = 0.0;
    for (int i = 1; i < n; i++) {
        if (!compensated) {
            hi += x[i];
            continue;
        }
        const double t = hi + x[i];
        if (an_abs(hi) >= an_abs(x[i]))
            lo += (hi - t) + x[i];
        else
            lo += (x[i] - t) + hi;
        hi = t;
    }
    if (compensated && lo != 0.0 && hw_is_finite(lo))
        hi += lo;
    return hi;
}

double hw_py_sum(const double *x, int n, int compensated)
{
    return n ? py_sum(x, n, compensated) : 0.0;
}

/* reading of word id at position k, or -1 */
static int an_reading(const an_view *v, int k, int32_t id)
{
    const int32_t *r = v->rid + (size_t)k * v->h->rs;
    for (int j = 0; j < v->rcount[k]; j++)
        if (r[j] == id)
            return j;
    return -1;
}

static int32_t an_chosen(const an_view *v, int k)
{
    return v->rid[(size_t)k * v->h->rs + v->mnemonic[k]];
}

/* Analysis.word_probability */
static double an_word_probability(const an_view *v, int k, int32_t id)
{
    const int j = an_reading(v, k, id);
    const double p = j < 0 ? 0.0 : v->rp[(size_t)k * v->h->rs + j];
    if (!v->h->nvalid)
        return p;
    double valid = 0.0, enumerated = 0.0;
    for (int o = 0; o < v->ocount[k]; o++)
        if (v->oid[(size_t)k * v->h->os + o] == id) {
            valid = v->vsum[(size_t)k * v->h->os + o];
            enumerated = v->bsum[(size_t)k * v->h->os + o];
            break;
        }
    const double d = p - enumerated;
    const double x = (valid + v->h->chance * (d > 0.0 ? d : 0.0)) / v->h->total;
    return x < 1.0 ? x : 1.0;
}

typedef struct {
    const double *q, *p;
} an_keys;

/* key (-q, -p) of Analysis.options: a strictly before b */
static int an_cmp_qp(const void *a, const void *b, const void *context)
{
    const an_keys *c = context;
    const int i = *(const int32_t *)a, j = *(const int32_t *)b;
    if (c->q[i] != c->q[j])
        return -c->q[i] < -c->q[j] ? -1 : 1;
    return -c->p[i] < -c->p[j] ? -1 : 0;
}

/* key -q: a strictly before b */
static int an_cmp_q(const void *a, const void *b, const void *context)
{
    const an_keys *c = context;
    return -c->q[*(const int32_t *)a] < -c->q[*(const int32_t *)b] ? -1 : 0;
}

/* Analysis.options(k, n): reading indices (out) and probabilities (q_out) of the words proposed; returns their count */
static int an_options(const an_view *v, int k, int n, int32_t *out, double *q_out)
{
    const int rs = v->h->rs;
    const double *p = v->rp + (size_t)k * rs;
    const int32_t chosen = v->mnemonic[k];
    int32_t *others = v->sort_a;
    int count = 0;
    for (int j = 0; j < v->rcount[k]; j++)
        if (j != chosen && p[j] >= v->h->min_alternative)
            others[count++] = j;
    v->q[chosen] = an_word_probability(v, k, v->rid[(size_t)k * rs + chosen]);
    for (int i = 0; i < count; i++)
        v->q[others[i]] = an_word_probability(v, k, v->rid[(size_t)k * rs + others[i]]);
    an_keys keys = {v->q, p};
    hw_stable_sort(others, count, sizeof(int32_t), an_cmp_qp, &keys, v->sort_b);
    /* [:n - 1], with the slice semantics of Python */
    int keep = n - 1 >= 0 ? (n - 1 < count ? n - 1 : count) : (count + n - 1 > 0 ? count + n - 1 : 0);
    out[0] = chosen;
    memcpy(out + 1, others, (size_t)keep * sizeof(int32_t));
    hw_stable_sort(out, keep + 1, sizeof(int32_t), an_cmp_q, &keys, v->sort_b);
    for (int i = 0; i <= keep; i++)
        q_out[i] = v->q[out[i]];
    return keep + 1;
}

/* Analysis._mark */
static void an_mark(an_view *v, int k)
{
    if (!v->marked[k]) {
        v->marked[k] = 1;
        v->order[v->h->nmarked++] = k;
        v->ucount[k] = 0;
    }
    int32_t idx[HW_AN_OTHERS + 1];
    double q[HW_AN_OTHERS + 1];
    const int count = an_options(v, k, 4, idx, q);
    int32_t *u = v->uid + (size_t)k * HW_AN_OTHERS;
    for (int i = 0; i < count; i++) {
        const int32_t id = v->rid[(size_t)k * v->h->rs + idx[i]];
        if (idx[i] == v->mnemonic[k])
            continue;
        int seen = 0;
        for (int j = 0; j < v->ucount[k]; j++)
            seen |= u[j] == id;
        if (!seen && v->ucount[k] < HW_AN_OTHERS)
            u[v->ucount[k]++] = id;
    }
}

static void an_mark_all(an_view *v)
{
    for (int k = 0; k < v->h->n; k++)
        if (v->rcount[k] > 1)
            an_mark(v, k);
}

/* key -p of Analysis._options: a strictly before b */
static int an_cmp_p(const void *a, const void *b, const void *context)
{
    const double *p = context;
    return -p[*(const int32_t *)a] < -p[*(const int32_t *)b] ? -1 : 0;
}

int hw_analysis_run(void *state, size_t size, int n, int stride, const int32_t *counts, const int32_t *ids,
                    const double *scores, const hw_analysis_settings *s, const int32_t *doubtful, int ndoubtful)
{
    if (n < 3 || n > 24 || n % 3 || stride < 1 || s->max_readings < 1 || s->width < 1)
        return -1;
    for (int k = 0; k < n; k++)
        if (counts[k] < 1 || counts[k] > stride)
            return -1;
    for (int i = 0; i < ndoubtful; i++)
        if (doubtful[i] < 0 || doubtful[i] >= n)
            return -1;
    const int os = s->max_readings < stride ? s->max_readings : stride;
    an_view v;
    if (!state || an_layout(NULL, n, stride, os, s->width, &v) > size)
        return -1;
    an_layout(state, n, stride, os, s->width, &v);
    double *work = v.w;
    an_head *h = v.h;
    memset(h, 0, sizeof *h);
    h->n = n, h->rs = stride, h->os = os, h->width = s->width, h->compensated = s->compensated;
    h->min_alternative = s->min_alternative;
    memset(v.marked, 0, n);
    int unknown = 0;
    for (int k = 0; k < n; k++) {
        /* probabilities(): softmax of the scores; then dict(zip(words, ...)): first place, last value */
        const double *sc = scores + (size_t)k * stride;
        const int32_t *id = ids + (size_t)k * stride;
        double top = sc[0];
        for (int j = 1; j < counts[k]; j++)
            if (sc[j] > top)
                top = sc[j];
        for (int j = 0; j < counts[k]; j++)
            work[j] = hw_exp(sc[j] - top);
        const double total = py_sum(work, counts[k], s->compensated);
        int32_t *rid = v.rid + (size_t)k * stride;
        double *rp = v.rp + (size_t)k * stride;
        int rc = 0;
        for (int j = 0; j < counts[k]; j++) {
            const double prob = work[j] / total;
            int at = 0;
            while (at < rc && rid[at] != id[j])
                at++;
            if (at == rc)
                rid[rc++] = id[j];
            rp[at] = prob;
        }
        v.rcount[k] = rc;
        int best = 0;
        for (int j = 1; j < rc; j++)
            if (rp[j] > rp[best])
                best = j;
        v.best[k] = best;
        /* _options: most probable first (stable), at most max_readings, those of probability >= min_alternative */
        int32_t *order = v.sort_a;
        for (int j = 0; j < rc; j++)
            order[j] = j;
        hw_stable_sort(order, rc, sizeof(int32_t), an_cmp_p, rp, v.sort_b);
        const int top_n = rc < s->max_readings ? rc : s->max_readings;
        int oc = 0;
        for (int i = 0; i < top_n; i++)
            if (rp[order[i]] >= s->min_alternative) {
                v.oj[(size_t)k * os + oc] = order[i];
                oc++;
            }
        if (!oc)
            v.oj[(size_t)k * os + oc++] = order[0];
        for (int i = 0; i < oc; i++) {
            const int j = v.oj[(size_t)k * os + i];
            v.oid[(size_t)k * os + i] = rid[j];
            v.ologq[(size_t)k * os + i] = hw_log(rp[j]);
            unknown |= rid[j] < 0 || rid[j] >= 2048;
        }
        v.ocount[k] = oc;
    }
    if (unknown)
        return -2;   /* a word followed by the beam is not a BIP39 word (KeyError of Python) */
    h->m = hw_seed_beam(n, os, v.ocount, v.oid, v.ologq, s->width, s->max_log_ratio, v.logp, v.p, v.opt, v.valid,
                        v.vsum, v.bsum, v.beam_work);
    for (int i = 0; i < h->m; i++)
        if (v.valid[i])
            v.vidx[h->nvalid++] = i;
    if (!h->nvalid) {
        memcpy(v.mnemonic, v.best, n * sizeof(int32_t));
        h->status = 0;
        h->confidence = 0.0;
        an_mark_all(&v);
        return 0;
    }
    for (int k = 0; k < n; k++)
        v.mnemonic[k] = v.oj[(size_t)k * os + v.opt[(size_t)v.vidx[0] * n + k]];
    /* probability of the valid seeds: the enumerated ones, and the share of the others passing by chance */
    h->chance = 1.0 / (double)(1 << (n / 3));
    for (int i = 0; i < h->nvalid; i++)
        work[i] = v.p[v.vidx[i]];
    const double valid = py_sum(work, h->nvalid, s->compensated), rest = 1.0 - py_sum(v.p, h->m, s->compensated);
    h->total = valid + h->chance * (rest > 0.0 ? rest : 0.0);
    h->confidence = v.p[v.vidx[0]] / h->total;
    if (h->confidence < s->min_plausible_seed)
        an_mark_all(&v);
    else {
        double *word_p = work;
        for (int k = 0; k < n; k++)
            word_p[k] = an_word_probability(&v, k, an_chosen(&v, k));
        for (int k = 0; k < n; k++)
            if (v.mnemonic[k] != v.best[k] || word_p[k] < s->min_confident_word)
                an_mark(&v, k);
        if (!h->nmarked && h->confidence < s->min_seed_probability) {
            int least = 0;
            for (int k = 1; k < n; k++)
                if (word_p[k] < word_p[least])
                    least = k;
            an_mark(&v, least);
        }
    }
    for (int i = 0; i < ndoubtful; i++)
        if (v.rcount[doubtful[i]] > 1)
            an_mark(&v, doubtful[i]);
    h->status = h->nmarked ? 1 : 2;
    return 0;
}

static void an_view_of(void *state, an_view *v)
{
    const an_head *h = state;
    an_layout(state, h->n, h->rs, h->os, h->width, v);
}

/* the state of a run made compact in place: the beams that are not valid seeds left out of logp, p, opt,
   valid and vidx (the valid ones kept in their order, vidx then 0, 1, ...), the work of the run (w, beam_work) left
   out. The functions on the state read the same values. Each array moves to an offset no larger than its own, the
   rows of a beam to a row no later than its own: memmove in the order of the layout */
size_t hw_analysis_compact(void *state)
{
    an_head *h = state;
    an_view src, dst;
    an_layout(state, h->n, h->rs, h->os, h->width, &src);
    const int n = h->n, nvalid = h->nvalid, width = nvalid > 0 ? nvalid : 1;
    const size_t no = (size_t)n * h->os, cand = (size_t)h->rs + 1;
    an_layout(state, n, h->rs, h->os, width, &dst);
    for (int i = 0; i < nvalid; i++)
        dst.logp[i] = src.logp[src.vidx[i]];
    for (int i = 0; i < nvalid; i++)
        dst.p[i] = src.p[src.vidx[i]];
    for (int i = 0; i < nvalid; i++)
        memmove(dst.opt + (size_t)i * n, src.opt + (size_t)src.vidx[i] * n, (size_t)n * sizeof(int32_t));
    for (int i = 0; i < nvalid; i++)
        dst.valid[i] = src.valid[src.vidx[i]];
    memmove(dst.vsum, src.vsum, no * sizeof(double));
    memmove(dst.bsum, src.bsum, no * sizeof(double));
    for (int i = 0; i < nvalid; i++)
        dst.vidx[i] = i;
    memmove(dst.mnemonic, src.mnemonic, (size_t)n * sizeof(int32_t));
    memmove(dst.order, src.order, (size_t)n * sizeof(int32_t));
    memmove(dst.ucount, src.ucount, (size_t)n * sizeof(int32_t));
    memmove(dst.uid, src.uid, (size_t)n * HW_AN_OTHERS * sizeof(int32_t));
    memmove(dst.marked, src.marked, (size_t)n);
    memmove(dst.sort_a, src.sort_a, cand * sizeof(int32_t));
    memmove(dst.sort_b, src.sort_b, cand * sizeof(int32_t));
    memmove(dst.out, src.out, cand * sizeof(int32_t));
    memmove(dst.q, src.q, cand * sizeof(double));
    memmove(dst.q_out, src.q_out, cand * sizeof(double));
    h->width = width;
    h->m = nvalid;
    return (size_t)((uint8_t *)dst.w - (uint8_t *)state);
}

int hw_analysis_result(void *state, int32_t *mnemonic, double *confidence, int32_t *uncertain_count)
{
    an_view v;
    an_view_of(state, &v);
    for (int k = 0; k < v.h->n; k++)
        mnemonic[k] = an_chosen(&v, k);
    *confidence = v.h->confidence;
    *uncertain_count = v.h->nmarked;
    return v.h->status;
}

int hw_analysis_uncertain(void *state, int i, int32_t *position, int32_t *others)
{
    an_view v;
    an_view_of(state, &v);
    if (i < 0 || i >= v.h->nmarked)
        return -1;
    const int k = v.order[i];
    *position = k;
    memcpy(others, v.uid + (size_t)k * HW_AN_OTHERS, v.ucount[k] * sizeof(int32_t));
    return v.ucount[k];
}

int hw_analysis_readings(void *state, int k, int32_t *ids, double *probabilities)
{
    an_view v;
    an_view_of(state, &v);
    if (k < 0 || k >= v.h->n)
        return -1;
    memcpy(ids, v.rid + (size_t)k * v.h->rs, v.rcount[k] * sizeof(int32_t));
    memcpy(probabilities, v.rp + (size_t)k * v.h->rs, v.rcount[k] * sizeof(double));
    return v.rcount[k];
}

int hw_analysis_valid(void *state, int count, double *log_p, int32_t *ids)
{
    an_view v;
    an_view_of(state, &v);
    const int n = v.h->n, c = count < v.h->nvalid ? (count > 0 ? count : 0) : v.h->nvalid;
    for (int i = 0; i < c; i++) {
        const int b = v.vidx[i];
        log_p[i] = v.logp[b];
        for (int k = 0; k < n; k++)
            ids[(size_t)i * n + k] = v.oid[(size_t)k * v.h->os + v.opt[(size_t)b * n + k]];
    }
    return c;
}

double hw_analysis_word_probability(void *state, int k, int32_t id)
{
    an_view v;
    an_view_of(state, &v);
    return k < 0 || k >= v.h->n ? 0.0 : an_word_probability(&v, k, id);
}

int hw_analysis_options(void *state, int k, int count, int32_t *ids, double *probabilities)
{
    an_view v;
    an_view_of(state, &v);
    if (k < 0 || k >= v.h->n)
        return -1;
    const int c = an_options(&v, k, count, v.out, v.q_out);
    for (int i = 0; i < c; i++) {
        ids[i] = v.rid[(size_t)k * v.h->rs + v.out[i]];
        probabilities[i] = v.q_out[i];
    }
    return c;
}


/* ---------- boxes.Box ---------- */

size_t hw_box_work_size(int n)
{
    return n > 0 ? (size_t)n * 3 * sizeof(double) : 0;
}

/* value of a map (float32 or float64) at row y, column x */
static double map_at(const void *map, int is_double, int w, int64_t y, int64_t x)
{
    const size_t i = (size_t)y * (size_t)w + (size_t)x;
    return is_double ? ((const double *)map)[i] : (double)((const float *)map)[i];
}

int hw_box_init(const int64_t *pixels, int n, const void *probability, int probability_double, const void *height,
                int height_double, int map_h, int map_w, double ux, double uy, double height_scale, int numpy2,
                void *work, size_t work_size, double *out)
{
    if (n < 1 || map_h < 1 || map_w < 1 || work_size < hw_box_work_size(n))
        return -1;
    for (int i = 0; i < n; i++)
        if (pixels[2 * i] < 0 || pixels[2 * i] >= map_h || pixels[2 * i + 1] < 0 || pixels[2 * i + 1] >= map_w)
            return -1;
    double *across = work, *buffer = across + n;   /* buffer: n values of the maps, then n of work */
    /* extent along the text and center across it (float64, as numpy: x * ux + y * uy, -x * uy + y * ux) */
    double lo = 0.0, hi = 0.0;
    for (int i = 0; i < n; i++) {
        const double y = (double)pixels[2 * i] + 0.5, x = (double)pixels[2 * i + 1] + 0.5;
        const double along = x * ux + y * uy;
        across[i] = -x * uy + y * ux;
        if (i == 0 || along < lo || along != along)
            lo = lo != lo ? lo : along;
        if (i == 0 || along > hi || along != along)
            hi = hi != hi ? hi : along;
    }
    /* height: median of the height map under the kernel (in the type of the map), times height_scale, at least 1 */
    double median;
    if (height_double) {
        for (int i = 0; i < n; i++)
            buffer[i] = map_at(height, 1, map_w, pixels[2 * i], pixels[2 * i + 1]);
        if (hw_median_np(buffer, n, buffer + n, &median))
            median = 0.0 / 0.0;
    } else {
        float *f = (float *)buffer, m;
        for (int i = 0; i < n; i++)
            f[i] = ((const float *)height)[(size_t)pixels[2 * i] * map_w + pixels[2 * i + 1]];
        median = hw_median_f_np(f, n, f + n, &m) ? 0.0 / 0.0 : (double)m;
    }
    const double scaled = median * height_scale, h = scaled > 1.0 ? scaled : 1.0;
    /* score: mean of the probability map under the kernel (pairwise sum in the type of the map, divided by n) */
    double score;
    if (probability_double) {
        for (int i = 0; i < n; i++)
            buffer[i] = map_at(probability, 1, map_w, pixels[2 * i], pixels[2 * i + 1]);
        score = hw_mean_np_v(buffer, n, numpy2);
    } else {
        float *f = (float *)buffer;
        for (int i = 0; i < n; i++)
            f[i] = ((const float *)probability)[(size_t)pixels[2 * i] * map_w + pixels[2 * i + 1]];
        score = (double)(float)((double)hw_sum_f_np_v(f, n, numpy2) / (double)n);
    }
    out[0] = h;
    out[1] = lo - 0.5 - 0.25 * h;
    out[2] = hi + 0.5 + 0.25 * h;
    out[3] = hw_mean_np_v(across, n, numpy2);
    out[4] = score;
    HW_TRACE("box.across", HW_F64, n, 0, 0, across);
    return 0;
}


/* ---------- detector.components and boxes.sigmoid ---------- */

int hw_component_pixels(const uint8_t *mask, int h, int w, int32_t *labels, int32_t *work, intptr_t *pixels,
                        int32_t *ends)
{
    if (h < 1 || w < 1)
        return -1;
    const int n = hw_components(mask, h, w, labels, work);
    /* pixels of label k in raster order (the stable argsort of the labels), labels 1..n one after the other */
    for (int k = 0; k <= n; k++)
        ends[k] = 0;
    const size_t size = (size_t)h * w;
    for (size_t i = 0; i < size; i++)
        if (labels[i] > 0)
            ends[labels[i]]++;
    for (int k = 1; k <= n; k++)
        ends[k] += ends[k - 1];
    int32_t *at = work;   /* next slot of each label */
    for (int k = 1; k <= n; k++)
        at[k] = ends[k - 1];
    for (size_t i = 0; i < size; i++) {
        const int32_t k = labels[i];
        if (k > 0) {
            pixels[2 * (size_t)at[k]] = (intptr_t)(i / (size_t)w);
            pixels[2 * (size_t)at[k] + 1] = (intptr_t)(i % (size_t)w);
            at[k]++;
        }
    }
    return n;
}

typedef struct { const float *z; size_t n; float *out; } sigmoid_job;

static void sigmoid_part(void *ctx, int part)
{
    const sigmoid_job *j = ctx;
    const size_t m = j->n / 2, i0 = part ? m : 0, i1 = part ? j->n : m;
    for (size_t i = i0; i < i1; i++) {
        const float v = j->z[i] < -50.0f ? -50.0f : j->z[i] > 50.0f ? 50.0f : j->z[i];   /* np.clip (NaN kept) */
        j->out[i] = 1.0f / (1.0f + hw_expf(-v));
    }
}

void hw_sigmoid_f(const float *z, size_t n, float *out)
{
    sigmoid_job j = {z, n, out};
    hw_halves(sigmoid_part, &j);
}

void hw_sigmoid(const double *z, size_t n, double *out)
{
    for (size_t i = 0; i < n; i++) {
        const double v = z[i] < -50.0 ? -50.0 : z[i] > 50.0 ? 50.0 : z[i];
        out[i] = 1.0 / (1.0 + hw_exp(-v));
    }
}

/* detector.principal_angle: x.var(), y.var() and ((x - x.mean()) * (y - y.mean())).mean() of the pixel coordinates
   (x the column, y the row), as numpy computes them: pairwise sums divided by n. work: 3 * n doubles. */
int hw_principal_moments(const intptr_t *pixels, int n, int numpy2, double *work, double *out)
{
    if (n < 1)
        return -1;
    double *x = work, *y = work + n, *t = work + 2 * (size_t)n;
    for (int i = 0; i < n; i++) {
        y[i] = (double)pixels[2 * i];
        x[i] = (double)pixels[2 * i + 1];
    }
    const double mx = hw_mean_np_v(x, n, numpy2), my = hw_mean_np_v(y, n, numpy2);
    for (int i = 0; i < n; i++) {
        x[i] -= mx;
        y[i] -= my;
        t[i] = x[i] * y[i];
    }
    out[2] = hw_mean_np_v(t, n, numpy2);
    for (int i = 0; i < n; i++) {
        x[i] *= x[i];
        y[i] *= y[i];
    }
    out[0] = hw_mean_np_v(x, n, numpy2);
    out[1] = hw_mean_np_v(y, n, numpy2);
    return 0;
}


/* ---------- numbers.anchored_slots: words on the lines of the numbers ---------- */

void hw_line_matrix(const double *words, int nw, const double *numbers, int nn, const double *following,
                    double drift_slope, double drift_offset, const double *tolerance, int nt, double *gap,
                    uint8_t *on)
{
    for (int k = 0; k < nw; k++) {
        const double *b = words + 4 * (size_t)k;   /* a0, a1, c, h */
        const double bm = (b[0] + b[1]) / 2;
        for (int j = 0; j < nn; j++) {
            const double *n = numbers + 4 * (size_t)j;
            const double nm = (n[0] + n[1]) / 2;
            const double d = b[2] - n[2] - drift_slope * (bm - nm) - drift_offset;
            const double g = d < 0 ? -d : d;   /* abs() of Python: also -0.0 -> 0.0 */
            const size_t at = (size_t)k * nn + j;
            gap[at] = g == 0.0 ? 0.0 : g;
            const double hmax = n[3] > b[3] ? n[3] : b[3];   /* max(b.h, n.h) */
            const int along = b[1] > n[1] && bm < following[j] - 0.3 * n[3];
            for (int t = 0; t < nt; t++)
                on[(size_t)t * nw * nn + at] = (uint8_t)(along && g < tolerance[t] * hmax);
        }
    }
}

/* grouping.rows_across: rows of n boxes sorted by c (their c and h), row of each box written to row[] */
int hw_rows_across(const double *c, const double *bh, int n, double h, double same_line, int numpy2, int32_t *row)
{
    int rows = 0, start = 0;
    for (int i = 0; i < n; i++) {
        if (rows) {
            const double mean = hw_mean_np_v(c + start, (size_t)(i - start), numpy2), d = c[i] - mean;
            const double m = bh[i] > h ? bh[i] : h;   /* max(h, b.h) */
            if ((d < 0 ? -d : d) < same_line * m) {
                row[i] = rows - 1;
                continue;
            }
        }
        start = i;
        row[i] = rows++;
    }
    return rows;
}


/* ---------- rectified crop of a photo reduced lazily (Image.reduce, then rectified_crop) ---------- */

/* pixel (x, y) of Image.reduce(n) of in (w x h): the arithmetic of hw_reduce_l for its block */
static uint8_t reduce_pixel(const uint8_t *in, int w, int h, int n, int x, int y)
{
    const int nx = w / n, ny = h / n, x0 = x * n, y0 = y * n;
    const int x1 = x < nx ? x0 + n : w, y1 = y < ny ? y0 + n : h;
    uint32_t ss = 0;
    for (int yy = y0; yy < y1; yy++)
        for (int xx = x0; xx < x1; xx++)
            ss += in[(size_t)yy * w + xx];
    if (x < nx && y < ny) {
        const uint32_t amend = (uint32_t)(n * n / 2);
        if (n == 2)
            return (uint8_t)((ss + amend) >> 2);
        if (n == 4)
            return (uint8_t)((ss + amend) >> 4);
        return (uint8_t)(((ss + amend) * reduce_multiplier(n * n)) >> 24);
    }
    const int scale = (x1 - x0) * (y1 - y0);
    return (uint8_t)(((ss + (uint32_t)(scale / 2)) * reduce_multiplier(scale)) >> 24);
}

typedef struct {
    const uint8_t *in;
    int w, h, n, rw;
    uint8_t *cache, *known;
} lazy_reduced;

static inline uint8_t lazy_at(const lazy_reduced *s, int x, int y)
{
    const size_t i = (size_t)y * s->rw + x;
    if (!s->known[i]) {
        s->cache[i] = reduce_pixel(s->in, s->w, s->h, s->n, x, y);
        s->known[i] = 1;
    }
    return s->cache[i];
}

/* hw_transform_perspective on the reduced image, read through lazy_at */
static void transform_lazy(const lazy_reduced *s, int w, int h, const double *a, int ow, int oh, int fill,
                           uint8_t *out)
{
    for (int y = 0; y < oh; y++)
        for (int x = 0; x < ow; x++) {
            const double xi = x + 0.5, yi = y + 0.5;
            double xin = (a[0] * xi + a[1] * yi + a[2]) / (a[6] * xi + a[7] * yi + 1);
            double yin = (a[3] * xi + a[4] * yi + a[5]) / (a[6] * xi + a[7] * yi + 1);
            uint8_t *o = out + (size_t)y * ow + x;
            if (!(xin >= 0.0 && xin < w && yin >= 0.0 && yin < h)) {
                *o = (uint8_t)fill;
                continue;
            }
            xin -= 0.5;
            yin -= 0.5;
            const int xx = floor_pil(xin), yy = floor_pil(yin);
            const double dx = xin - xx, dy = yin - yy;
            const int yc = yy < 0 ? 0 : yy < h ? yy : h - 1;
            const int x0 = xx < 0 ? 0 : xx < w ? xx : w - 1, x1 = xx + 1 < 0 ? 0 : xx + 1 < w ? xx + 1 : w - 1;
            const int p0 = lazy_at(s, x0, yc), p1 = lazy_at(s, x1, yc);
            double v1 = p0 + (p1 - p0) * dx, v2;
            if (yy + 1 >= 0 && yy + 1 < h) {
                const int q0 = lazy_at(s, x0, yy + 1), q1 = lazy_at(s, x1, yy + 1);
                v2 = q0 + (q1 - q0) * dx;
            } else
                v2 = v1;
            v1 = v1 + (v2 - v1) * dy;
            *o = (uint8_t)v1;
        }
}

int hw_rectified_crop_reduced(const uint8_t *photo, int w, int h, int factor, const double *quad, int fill,
                              int capacity, uint8_t *out, int *size, uint8_t *cache, uint8_t *known)
{
    if (factor < 1 || w < 1 || h < 1)
        return 3;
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
    const lazy_reduced s = {photo, w, h, factor, (w - 1) / factor + 1, cache, known};
    transform_lazy(&s, (w - 1) / factor + 1, (h - 1) / factor + 1, a, cw, ch, fill, out);
    return 0;
}


/* ---------- ink.follow_strokes, the gray level of the paper (median of a reduced photo) ---------- */

void hw_follow_strokes(const uint8_t *inked, const uint8_t *dark, int n, int first, int last, double gap, int *out)
{
    int j = last + 1;
    while (j < n && (double)(j - last) <= gap && !dark[j]) {
        if (inked[j])
            last = j;
        j++;
    }
    j = first - 1;
    while (j >= 0 && (double)(first - j) <= gap && !dark[j]) {
        if (inked[j])
            first = j;
        j--;
    }
    out[0] = first;
    out[1] = last;
}

/* the k-th smallest of a histogram of bytes */
static int histogram_rank(const size_t *count, size_t k)
{
    size_t seen = 0;
    for (int v = 0; v < 256; v++) {
        seen += count[v];
        if (seen > k)
            return v;
    }
    return 255;
}

int hw_reduced_median(const uint8_t *photo, int w, int h, int factor, uint8_t *work)
{
    if (w < 1 || h < 1 || factor < 1)
        return -1;
    const int rw = (w - 1) / factor + 1, rh = (h - 1) / factor + 1;
    const size_t n = (size_t)rw * rh;
    hw_reduce_l(photo, w, h, factor, work);
    size_t count[256] = {0};
    for (size_t i = 0; i < n; i++)
        count[work[i]]++;
    /* int(np.median(a)): the middle value, or the mean of the two middle ones truncated */
    if (n % 2)
        return histogram_rank(count, n / 2);
    return (histogram_rank(count, n / 2 - 1) + histogram_rank(count, n / 2)) / 2;
}


/* ---------- fingerprint.FingerprintReading.probabilities ---------- */

static int finite_d(double x)
{
    return x == x && x - x == 0.0;
}

/* shifted_probabilities of one fingerprint (digit indices d, length L) for the line read with L - 1 (minus) or L + 1
   digits: np.prod of the digit probabilities in order, summed as Python sums np.float64 values (plainly) */
static double fp_shifted(const double *digits, const int32_t *d, int L, int minus)
{
    double acc = 0.0;
    for (int i = 0; i < (minus ? L : L + 1); i++) {
        double p;
        if (minus) {   /* digit i missed: the line holds d without it */
            p = 1.0;
            int first = 1;
            for (int j = 0, k = 0; k < L; k++) {
                if (k == i)
                    continue;
                const double v = digits[(size_t)j * 16 + d[k]];
                p = first ? v : p * v;
                first = 0;
                j++;
            }
        } else {   /* a digit too many before position i: prod(d[:i] at j) * prod(d[i:] at j + 1) */
            double a = 1.0, b = 1.0;
            for (int j = 0; j < i; j++)
                a = j ? a * digits[(size_t)j * 16 + d[j]] : digits[(size_t)j * 16 + d[j]];
            for (int j = i; j < L; j++)
                b = j > i ? b * digits[(size_t)(j + 1) * 16 + d[j]] : digits[(size_t)(j + 1) * 16 + d[j]];
            p = a * b;
        }
        acc = i ? acc + p : 0.0 + p;
    }
    return acc / (double)(minus ? L * 16 : L + 1);
}

void hw_fp_mixture(const double *scores, int count, int L, double log_likelihood, int shifts, const double *shift_ll,
                   const double *digits_minus, const double *digits_plus, const int32_t *fps, double shift_prior,
                   int compensated, double *out)
{
    /* exact_probabilities */
    for (int i = 0; i < count; i++)
        out[i] = finite_d(log_likelihood) ? hw_exp(scores[i] - log_likelihood) : 0.0;
    if (!shifts)
        return;
    /* shift_weights: L, L - 1, L + 1 in the order of the Python dict */
    double logs[3] = {hw_log(1 - 2 * shift_prior) + log_likelihood, hw_log(shift_prior) + shift_ll[0],
                      hw_log(shift_prior) + shift_ll[1]};
    double w[3] = {0.0, 0.0, 0.0}, top = 0.0;
    int any = 0;
    for (int k = 0; k < 3; k++)
        if (finite_d(logs[k]) && (!any || logs[k] > top)) {
            top = logs[k];
            any = 1;
        }
    if (any) {
        for (int k = 0; k < 3; k++)
            w[k] = finite_d(logs[k]) ? hw_exp(logs[k] - top) : 0.0;
        const double total = py_sum(w, 3, compensated);
        for (int k = 0; k < 3; k++)
            w[k] = w[k] / total;
    }
    /* probabilities: weights[L] * p + sum(weights[n] * shifted[n][i] for n in (L - 1, L + 1)) */
    for (int i = 0; i < count; i++) {
        const int32_t *d = fps + (size_t)i * L;
        const double sm = finite_d(shift_ll[0]) ? fp_shifted(digits_minus, d, L, 1) : 0.0;
        const double sp = finite_d(shift_ll[1]) ? fp_shifted(digits_plus, d, L, 0) : 0.0;
        out[i] = w[0] * out[i] + ((0.0 + w[1] * sm) + w[2] * sp);
    }
}


/* ---------- grouping: lines in columns ---------- */

/* boxes.stacked: overlapping along the text by more than a third of the shorter one (min and max of Python) */
static int gl_stacked(const double *a0, const double *a1, int a, int b)
{
    const double lo = a1[b] < a1[a] ? a1[b] : a1[a], hi = a0[b] > a0[a] ? a0[b] : a0[a];
    const double la = a1[a] - a0[a], lb = a1[b] - a0[b];
    return lo - hi > 0.33 * (lb < la ? lb : la);
}

/* Box.merge of box b into box a (in place) */
static void gl_merge(double *a0, double *a1, double *c, double *h, int64_t *px, int a, int b)
{
    a0[a] = a0[b] < a0[a] ? a0[b] : a0[a];
    a1[a] = a1[b] > a1[a] ? a1[b] : a1[a];
    const int64_t n = px[a] + px[b];
    c[a] = (c[a] * (double)px[a] + c[b] * (double)px[b]) / (double)n;
    h[a] = h[b] > h[a] ? h[b] : h[a];
    px[a] = n;
}

typedef struct {
    const double *x, *y;
} gl_keys;

static int gl_cmp_span(const void *pa, const void *pb, const void *context)
{
    const gl_keys *k = context;
    const int a = *(const int32_t *)pa, b = *(const int32_t *)pb;
    if (k->x[a] != k->x[b])
        return k->x[a] < k->x[b] ? -1 : 1;
    return k->y[a] < k->y[b] ? -1 : 0;
}

static int gl_cmp_key(const void *pa, const void *pb, const void *context)
{
    const double *key = context;
    return key[*(const int32_t *)pa] < key[*(const int32_t *)pb] ? -1 : 0;
}

int hw_group_lines(int n, double *a0, double *a1, double *c, double *h, int64_t *px, double column_gap,
                   double same_word, double same_line, int32_t *heads, int32_t *column_lengths, void *work,
                   size_t work_size)
{
    if (n < 1)
        return 0;
    hw_arena ar = hw_arena_of(work, work_size);
    int32_t *order = hw_take(&ar, (size_t)n * sizeof(int32_t)), *tmp = hw_take(&ar, (size_t)n * sizeof(int32_t));
    double *key = hw_take(&ar, (size_t)n * sizeof(double)), *col = hw_take(&ar, 2 * (size_t)n * sizeof(double));
    if (ar.failed)
        return -1;
    /* h = median of the heights (np.median) */
    double hm;
    memcpy(key, h, (size_t)n * sizeof(double));
    if (hw_median_np(key, (size_t)n, col, &hm))
        hm = 0.0 / 0.0;
    /* columns: sorted (a0, a1) spans, split by an empty corridor of column_gap heights */
    for (int i = 0; i < n; i++)
        order[i] = i;
    gl_keys spans = {a0, a1};
    hw_stable_sort(order, (size_t)n, sizeof(int32_t), gl_cmp_span, &spans, tmp);
    int ncols = 0;
    double s0 = a0[order[0]], s1 = a1[order[0]];
    for (int k = 1; k < n; k++) {
        const double x0 = a0[order[k]], x1 = a1[order[k]];
        if (x0 - s1 > column_gap * hm) {
            col[2 * ncols] = s0, col[2 * ncols + 1] = s1, ncols++;
            s0 = x0, s1 = x1;
        } else
            s1 = x1 > s1 ? x1 : s1;
    }
    col[2 * ncols] = s0, col[2 * ncols + 1] = s1, ncols++;
    /* lines of each column, top to bottom, the boxes of the column (middle within it, at that time) by their center */
    int at = 0;
    for (int j = 0; j < ncols; j++) {
        int m = 0;
        for (int i = 0; i < n; i++) {
            const double mid = (a0[i] + a1[i]) / 2;
            if (col[2 * j] <= mid && mid <= col[2 * j + 1])
                order[m++] = i;
        }
        memcpy(key, c, (size_t)n * sizeof(double));
        hw_stable_sort(order, (size_t)m, sizeof(int32_t), gl_cmp_key, key, tmp);
        int lines = 0;
        for (int k = 0; k < m; k++) {
            const int b = order[k];
            int merged = 0;
            if (lines) {
                const int last = heads[at + lines - 1];
                const double d = c[b] - c[last], gap = d < 0 ? -d : d, hb = h[b] > hm ? h[b] : hm;
                if (gap < same_word * hb || (gap < same_line * hb && !gl_stacked(a0, a1, last, b))) {
                    gl_merge(a0, a1, c, h, px, last, b);
                    merged = 1;
                }
            }
            if (!merged)
                heads[at + lines++] = b;
        }
        column_lengths[j] = lines;
        at += lines;
    }
    return ncols;
}

/* grouping.split_row: the boxes of a row sorted by a0 (stable), merged in place into pieces unless separated by more
   than gap * h or stacked; writes the head of each piece, returns their count. work: 2 * n int32 values. */
int hw_split_row(int n, double *a0, double *a1, double *c, double *h, int64_t *px, double gap, double hm,
                 int32_t *heads, int32_t *work)
{
    if (n < 1)
        return 0;
    int32_t *order = work, *tmp = work + n;
    for (int i = 0; i < n; i++)
        order[i] = i;
    hw_stable_sort(order, (size_t)n, sizeof(int32_t), gl_cmp_key, a0, tmp);   /* (a0 is not changed by the sort) */
    int count = 0;
    heads[count++] = order[0];
    for (int k = 1; k < n; k++) {
        const int b = order[k], last = heads[count - 1];
        if (a0[b] - a1[last] > gap * hm || gl_stacked(a0, a1, last, b))
            heads[count++] = b;
        else
            gl_merge(a0, a1, c, h, px, last, b);
    }
    return count;
}

/* split_row on the boxes idx[0..k) of the arrays (in that order before the stable sort by a0); heads written to out */
static int gl_split(const int32_t *idx, int k, double *a0, double *a1, double *c, double *h, int64_t *px, double gap,
                    double hm, int32_t *out, int32_t *tmp)
{
    if (k < 1)
        return 0;
    memcpy(out, idx, (size_t)k * sizeof(int32_t));
    hw_stable_sort(out, (size_t)k, sizeof(int32_t), gl_cmp_key, a0, tmp);
    int count = 1;
    for (int i = 1; i < k; i++) {
        const int b = out[i], last = out[count - 1];
        if (a0[b] - a1[last] > gap * hm || gl_stacked(a0, a1, last, b))
            out[count++] = b;
        else
            gl_merge(a0, a1, c, h, px, last, b);
    }
    return count;
}

int hw_grid_columns(int n, double *a0, double *a1, double *c, double *h, int64_t *px, double grid_word_gap,
                    double min_rows_share, double same_line, int numpy2, int32_t *cells, int32_t *rows_out,
                    void *work, size_t work_size)
{
    if (n < 4)
        return 0;
    hw_arena ar = hw_arena_of(work, work_size);
    int32_t *order = hw_take(&ar, (size_t)n * sizeof(int32_t)), *tmp = hw_take(&ar, (size_t)n * sizeof(int32_t));
    int32_t *row = hw_take(&ar, (size_t)n * sizeof(int32_t)), *words = hw_take(&ar, (size_t)n * sizeof(int32_t));
    int32_t *start = hw_take(&ar, ((size_t)n + 1) * sizeof(int32_t)), *len = hw_take(&ar, ((size_t)n + 1) * sizeof(int32_t));
    double *v = hw_take(&ar, 2 * (size_t)n * sizeof(double)), *sc = hw_take(&ar, 2 * (size_t)n * sizeof(double));
    if (ar.failed)
        return -1;
    double hm;
    memcpy(v, h, (size_t)n * sizeof(double));
    if (hw_median_np(v, (size_t)n, sc, &hm))
        hm = 0.0 / 0.0;
    /* rows_across: boxes sorted by c, a row while within same_line of the mean center of the row above */
    for (int i = 0; i < n; i++)
        order[i] = i;
    hw_stable_sort(order, (size_t)n, sizeof(int32_t), gl_cmp_key, c, tmp);
    for (int i = 0; i < n; i++) {
        sc[i] = c[order[i]];
        sc[n + i] = h[order[i]];
    }
    const int nrows = hw_rows_across(sc, sc + n, n, hm, same_line, numpy2, row);
    /* words of each row: split_row (merges in place) */
    int at = 0, m = 0;
    for (int r = 0, i = 0; r < nrows; r++) {
        int k = 0;
        while (i + k < n && row[i + k] == r)
            k++;
        start[r] = at;
        len[r] = gl_split(order + i, k, a0, a1, c, h, px, grid_word_gap, hm, words + at, tmp);
        at += len[r];
        m = len[r] > m ? len[r] : m;
        i += k;
    }
    if (m < 2 || nrows < 2)
        return 0;
    int full = 0;
    for (int r = 0; r < nrows; r++) {
        if (r < nrows - 1 && len[r] != m)
            return 0;
        full += len[r] == m;
    }
    if ((double)full < min_rows_share * (double)nrows)
        return 0;
    /* columns may not overlap: start of column j + 1 after the end of column j less half a height (medians) */
    double prev_end = 0.0;
    for (int j = 0; j < m; j++) {
        int k = 0;
        for (int r = 0; r < nrows; r++)
            if (j < len[r])
                v[k++] = a0[words[start[r] + j]];
        double s;
        if (hw_median_np(v, (size_t)k, sc, &s))
            s = 0.0 / 0.0;   /* (np.median of a NaN: NaN) */
        if (j > 0 && s <= prev_end - 0.5 * hm)
            return 0;
        k = 0;
        for (int r = 0; r < nrows; r++)
            if (j < len[r])
                v[k++] = a1[words[start[r] + j]];
        if (hw_median_np(v, (size_t)k, sc, &prev_end))
            prev_end = 0.0 / 0.0;
    }
    for (int r = 0; r < nrows; r++)
        for (int j = 0; j < m; j++)
            cells[(size_t)r * m + j] = j < len[r] ? words[start[r] + j] : -1;
    *rows_out = nrows;
    return m;
}

int hw_row_words(int n, double *a0, double *a1, double *c, double *h, int64_t *px, int chained, int min_row_words,
                 double min_row_word_length, double grid_word_gap, double same_line, int numpy2, int32_t *words,
                 int32_t *lengths, void *work, size_t work_size)
{
    if (n < min_row_words)
        return 0;
    hw_arena ar = hw_arena_of(work, work_size);
    int32_t *order = hw_take(&ar, (size_t)n * sizeof(int32_t)), *tmp = hw_take(&ar, (size_t)n * sizeof(int32_t));
    int32_t *row = hw_take(&ar, (size_t)n * sizeof(int32_t)), *rstart = hw_take(&ar, ((size_t)n + 1) * sizeof(int32_t));
    int32_t *rlen = hw_take(&ar, ((size_t)n + 1) * sizeof(int32_t)), *member = hw_take(&ar, (size_t)n * n * sizeof(int32_t));
    int32_t *rorder = hw_take(&ar, ((size_t)n + 1) * sizeof(int32_t));
    double *v = hw_take(&ar, 2 * (size_t)n * sizeof(double)), *sc = hw_take(&ar, 2 * (size_t)n * sizeof(double));
    double *mean = hw_take(&ar, ((size_t)n + 1) * sizeof(double));
    if (ar.failed)
        return -1;
    double hm;
    memcpy(v, h, (size_t)n * sizeof(double));
    if (hw_median_np(v, (size_t)n, sc, &hm))
        hm = 0.0 / 0.0;
    int nrows = 0, at = 0;
    if (chained) {
        /* chained_rows: from the start of the rows, each box joins the row whose last box is nearest across the text
           (gap, then the first row), within same_line heights and not stacked; rows sorted by their mean center */
        for (int i = 0; i < n; i++)
            order[i] = i;
        hw_stable_sort(order, (size_t)n, sizeof(int32_t), gl_cmp_key, a0, tmp);
        for (int k = 0; k < n; k++) {
            const int b = order[k];
            int best = -1;
            double best_gap = 0.0;
            for (int r = 0; r < nrows; r++) {
                const int last = member[(size_t)r * n + rlen[r] - 1];
                const double d = c[b] - c[last], gap = d < 0 ? -d : d, hb = h[b] > hm ? h[b] : hm;
                if (gap < same_line * hb && !gl_stacked(a0, a1, last, b) && (best < 0 || gap < best_gap))
                    best = r, best_gap = gap;
            }
            if (best < 0)
                best = nrows, rlen[nrows++] = 0;
            member[(size_t)best * n + rlen[best]++] = b;
        }
        for (int r = 0; r < nrows; r++) {
            for (int i = 0; i < rlen[r]; i++)
                v[i] = c[member[(size_t)r * n + i]];
            mean[r] = hw_mean_np_v(v, (size_t)rlen[r], numpy2);
            rorder[r] = r;
        }
        hw_stable_sort(rorder, (size_t)nrows, sizeof(int32_t), gl_cmp_key, mean, tmp);
        for (int q = 0; q < nrows; q++) {
            const int r = rorder[q];
            rstart[q] = at;
            memcpy(words + at, member + (size_t)r * n, (size_t)rlen[r] * sizeof(int32_t));
            hw_stable_sort(words + at, (size_t)rlen[r], sizeof(int32_t), gl_cmp_key, a0, tmp);   /* by a0 */
            lengths[q] = rlen[r];
            at += rlen[r];
        }
    } else {
        /* rows_across, then split_row of each row */
        for (int i = 0; i < n; i++)
            order[i] = i;
        hw_stable_sort(order, (size_t)n, sizeof(int32_t), gl_cmp_key, c, tmp);
        for (int i = 0; i < n; i++) {
            sc[i] = c[order[i]];
            sc[n + i] = h[order[i]];
        }
        nrows = hw_rows_across(sc, sc + n, n, hm, same_line, numpy2, row);
        for (int r = 0, i = 0; r < nrows; r++) {
            int k = 0;
            while (i + k < n && row[i + k] == r)
                k++;
            rstart[r] = at;
            lengths[r] = gl_split(order + i, k, a0, a1, c, h, px, grid_word_gap, hm, words + at, tmp);
            at += lengths[r];
            i += k;
        }
    }
    for (int r = 0; r + 1 < nrows; r++)
        if (lengths[r] < min_row_words)
            return 0;
    for (int r = 0; r < nrows; r++)
        for (int i = 0; i < lengths[r]; i++) {
            const int b = words[rstart[r] + i];
            if (a1[b] - a0[b] < min_row_word_length * hm)
                return 0;
        }
    return nrows;
}

/* np.median of n doubles (NaN if n is 0 or a value is NaN); work: 2 * n doubles (x is not changed) */
double hw_median(const double *x, int n, double *work)
{
    double m;
    if (n < 1)
        return 0.0 / 0.0;
    memcpy(work, x, (size_t)n * sizeof(double));
    return hw_median_np(work, (size_t)n, work + n, &m) ? 0.0 / 0.0 : m;
}


/* ---------- detector.Detection: cover of the word kernels, card of a point, link score ---------- */

void hw_kernel_cover(const intptr_t *pixels, const int32_t *ends, int count, const uint8_t *mask, int w, double *out)
{
    for (int k = 0; k < count; k++) {
        int64_t on = 0;
        const int32_t b = k ? ends[k - 1] : 0, e = ends[k];
        for (int32_t i = b; i < e; i++)
            on += mask[(size_t)pixels[2 * (size_t)i] * w + pixels[2 * (size_t)i + 1]] != 0;
        out[k] = (double)on / (double)(e - b);   /* the mean of a boolean array: an exact count over n */
    }
}

void hw_card_centers(const intptr_t *pixels, const int32_t *ends, int count, double *out)
{
    for (int k = 0; k < count; k++) {
        int64_t sy = 0, sx = 0;
        const int32_t b = k ? ends[k - 1] : 0, e = ends[k];
        for (int32_t i = b; i < e; i++)
            sy += pixels[2 * (size_t)i], sx += pixels[2 * (size_t)i + 1];
        out[2 * k] = (double)sx / (double)(e - b);       /* pixels[:, 1].mean(): an exact sum over n */
        out[2 * k + 1] = (double)sy / (double)(e - b);   /* pixels[:, 0].mean() */
    }
}

/* int() of Python for a finite double within the range of int32 (truncation toward zero); 0 with *ok = 0 beyond */
static int py_int(double v, int *ok)
{
    *ok = v > -2147483648.0 && v < 2147483648.0;
    return *ok ? (int)v : 0;
}

int hw_card_of(double x, double y, int count, const double *centers, const int32_t *labels, const uint8_t *card_area,
               int h, int w, double shrink)
{
    for (int i = 0; i < count; i++) {
        const double cx = centers[2 * i] + 0.5, cy = centers[2 * i + 1] + 0.5;
        const double u = cx + shrink * (x - cx), v = cy + shrink * (y - cy);
        int ou, ov;
        const int iu = py_int(u, &ou), iv = py_int(v, &ov);
        if (ou && ov && 0 <= iv && iv < h && 0 <= iu && iu < w && labels[(size_t)iv * w + iu] == i + 1)
            return i;
    }
    int ox, oy;
    const int ix = py_int(x, &ox), iy = py_int(y, &oy);
    if (count && ox && oy && 0 <= iy && iy < h && 0 <= ix && ix < w && card_area[(size_t)iy * w + ix]) {
        int best = 0;
        double best_d = 0.0;
        for (int i = 0; i < count; i++) {
            const double d = hw_hypot(x - centers[2 * i] - 0.5, y - centers[2 * i + 1] - 0.5);
            if (i == 0 || d < best_d)
                best = i, best_d = d;
        }
        return best;
    }
    return -1;
}

double hw_link_score(const float *link, int h, int w, double ax, double ay, double bx, double by, int numpy2,
                     void *work)
{
    int ok;
    const int len = py_int(hw_hypot(bx - ax, by - ay), &ok), n = ok && len > 2 ? len : 2;
    float *values = work;
    const int div = n - 1;
    const double dx = bx - ax, dy = by - ay, sx = dx / div, sy = dy / div;
    for (int i = 0; i < n; i++) {
        /* np.linspace (last value exactly the end), astype(int), np.clip */
        double px = sx == 0 ? ((double)i / div) * dx + ax : i * sx + ax;
        double py = sy == 0 ? ((double)i / div) * dy + ay : i * sy + ay;
        if (i == n - 1)
            px = bx, py = by;
        int okx, oky, ix = py_int(px, &okx), iy = py_int(py, &oky);
        ix = !okx ? (px < 0 ? 0 : w - 1) : ix < 0 ? 0 : ix > w - 1 ? w - 1 : ix;
        iy = !oky ? (py < 0 ? 0 : h - 1) : iy < 0 ? 0 : iy > h - 1 ? h - 1 : iy;
        values[i] = link[(size_t)iy * w + ix];
    }
    hw_sigmoid_f(values, (size_t)n, values);
    return (double)(float)((double)hw_sum_f_np_v(values, (size_t)n, numpy2) / (double)n);
}


/* ---------- numbers: numbers before the words, links of the numbers, words cut at the numbers ---------- */

/* boxes as rows of 6 doubles: a0, a1, c, h, ux, uy */
#define NB_A0(b, i) (b)[6 * (size_t)(i)]
#define NB_A1(b, i) (b)[6 * (size_t)(i) + 1]
#define NB_C(b, i) (b)[6 * (size_t)(i) + 2]
#define NB_H(b, i) (b)[6 * (size_t)(i) + 3]
#define NB_UX(b, i) (b)[6 * (size_t)(i) + 4]
#define NB_UY(b, i) (b)[6 * (size_t)(i) + 5]

static double nb_abs(double x) { return x < 0 ? -x : x; }
static double nb_max(double a, double b) { return b > a ? b : a; }   /* max(a, b) of Python */

int hw_numbers_before(const double *lines, int nl, const double *numbers, int nn, double same_line)
{
    int count = 0;
    for (int j = 0; j < nn; j++) {
        const double nm = (NB_A0(numbers, j) + NB_A1(numbers, j)) / 2;
        for (int i = 0; i < nl; i++) {
            const double m = nb_max(NB_H(lines, i), NB_H(numbers, j));
            if (nb_abs(NB_C(lines, i) - NB_C(numbers, j)) < same_line * m && nm < NB_A0(lines, i) + 0.5 * NB_H(lines, i)
                && NB_A0(lines, i) - nm < 3 * m) {
                count++;
                break;
            }
        }
    }
    return count >= 3;
}

typedef struct {
    double key, gap;
    int32_t i, j;
} nb_pair;

static int nb_cmp_pair(const void *pa, const void *pb, const void *context)
{
    (void)context;
    const nb_pair *a = pa, *b = pb;
    if (a->key != b->key)
        return a->key < b->key ? -1 : 1;
    if (a->gap != b->gap)
        return a->gap < b->gap ? -1 : 1;
    if (a->i != b->i)
        return a->i < b->i ? -1 : 1;
    return a->j < b->j ? -1 : a->j > b->j;
}

int hw_link_numbers(const double *lines, int nl, const double *numbers, int nn, const float *link, int h, int w,
                    int link_channel, double link_threshold, double number_gap, double same_line, int numpy2,
                    int32_t *out, void *work, size_t work_size)
{
    hw_arena ar = hw_arena_of(work, work_size);
    nb_pair *pairs = hw_take(&ar, ((size_t)nl * nn + 1) * sizeof(nb_pair)), *tmp = hw_take(&ar, ((size_t)nl * nn + 1) * sizeof(nb_pair));
    uint8_t *linked = hw_take(&ar, (size_t)nl + 1), *used = hw_take(&ar, (size_t)nn + 1);
    float *lwork = hw_take(&ar, 4096 * sizeof(float));
    if (ar.failed)
        return -1;
    int np_ = 0;
    for (int j = 0; j < nn; j++) {
        const double nm = (NB_A0(numbers, j) + NB_A1(numbers, j)) / 2;
        for (int i = 0; i < nl; i++) {
            const double m = nb_max(NB_H(lines, i), NB_H(numbers, j));
            if (nb_abs(NB_C(lines, i) - NB_C(numbers, j)) > same_line * m * 1.6)
                continue;
            const double gap = nb_max(NB_A0(lines, i) - nm, nm - NB_A1(lines, i));
            if (gap < -0.3 * NB_H(lines, i))
                continue;   /* inside the word */
            double s = 0.0;
            if (link_channel) {
                /* n.center to b.start (number before the word) or b.center: Box.point */
                const double nc = NB_C(numbers, j), nux = NB_UX(numbers, j), nuy = NB_UY(numbers, j);
                const double ax = nm * nux - nc * nuy, ay = nm * nuy + nc * nux;
                const double along = nm < NB_A0(lines, i) ? NB_A0(lines, i) : (NB_A0(lines, i) + NB_A1(lines, i)) / 2;
                const double bc = NB_C(lines, i), bux = NB_UX(lines, i), buy = NB_UY(lines, i);
                const double bx = along * bux - bc * buy, by = along * buy + bc * bux;
                if (hw_hypot(bx - ax, by - ay) >= 4090.0)
                    return -1;   /* (a segment longer than the work: never on a detector map) */
                s = hw_link_score(link, h, w, ax, ay, bx, by, numpy2, lwork);
            }
            const int near = gap <= number_gap * m;
            if (s >= link_threshold || near) {
                pairs[np_].key = -(s + (near ? 0.5 : 0.0));
                pairs[np_].gap = gap;
                pairs[np_].i = i;
                pairs[np_].j = j;
                np_++;
            }
        }
    }
    hw_stable_sort(pairs, (size_t)np_, sizeof(nb_pair), nb_cmp_pair, NULL, tmp);
    memset(linked, 0, (size_t)nl + 1);
    memset(used, 0, (size_t)nn + 1);
    int count = 0;
    for (int k = 0; k < np_; k++)
        if (!linked[pairs[k].i] && !used[pairs[k].j]) {
            linked[pairs[k].i] = used[pairs[k].j] = 1;
            out[2 * count] = pairs[k].i;
            out[2 * count + 1] = pairs[k].j;
            count++;
        }
    return count;
}

int hw_split_at_numbers(const double *words, const int64_t *pixels, int nw, const double *numbers, int nn,
                        double same_line, int32_t *src, double *spans, int64_t *out_pixels, int32_t *tmp)
{
    int count = 0;
    for (int k = 0; k < nw; k++) {
        int nc = 0;
        for (int j = 0; j < nn; j++) {
            const double nm = (NB_A0(numbers, j) + NB_A1(numbers, j)) / 2;
            if (nb_abs(NB_C(numbers, j) - NB_C(words, k)) < same_line * nb_max(NB_H(words, k), NB_H(numbers, j))
                && NB_A0(words, k) + 0.5 * NB_H(numbers, j) < nm && nm < NB_A1(words, k) - 0.5 * NB_H(numbers, j))
                tmp[nc++] = j;
        }
        if (!nc) {   /* the box itself (not a copy) */
            src[count] = k;
            spans[2 * count] = spans[2 * count + 1] = 0.0 / 0.0;
            out_pixels[count] = -1;
            count++;
            continue;
        }
        /* cuts sorted by a0 (stable, insertion) */
        for (int a = 1; a < nc; a++)
            for (int b = a; b > 0 && NB_A0(numbers, tmp[b]) < NB_A0(numbers, tmp[b - 1]); b--) {
                const int32_t t = tmp[b];
                tmp[b] = tmp[b - 1];
                tmp[b - 1] = t;
            }
        for (int p = 0; p <= nc; p++) {
            const double a0 = p == 0 ? NB_A0(words, k) : NB_A1(numbers, tmp[p - 1]);
            const double a1 = p == nc ? NB_A1(words, k) : NB_A0(numbers, tmp[p]);
            if (a1 - a0 > 0.5 * NB_H(words, k)) {   /* Box.part */
                const long long r = hw_round_np((double)pixels[k] * (a1 - a0) / (NB_A1(words, k) - NB_A0(words, k)));
                src[count] = k;
                spans[2 * count] = a0;
                spans[2 * count + 1] = a1;
                out_pixels[count] = r > 1 ? r : 1;
                count++;
            }
        }
    }
    return count;
}


/* ---------- checkcode: the check code of a seed (Reed-Solomon over GF(2^12)) ---------- */

#define CC_Q 4096
#define CC_POLY 0x1053
#define CC_VERSION_TAG 0x5C1

static uint16_t cc_exp[2 * CC_Q], cc_log[CC_Q];
static int cc_ready;

static void cc_init(void)
{
    if (cc_ready)
        return;
    int x = 1;
    for (int i = 0; i < CC_Q - 1; i++) {
        cc_exp[i] = (uint16_t)x;
        cc_log[x] = (uint16_t)i;
        x <<= 1;
        if (x & CC_Q)
            x ^= CC_POLY;
    }
    for (int i = CC_Q - 1; i < 2 * CC_Q; i++)
        cc_exp[i] = cc_exp[i - (CC_Q - 1)];
    cc_ready = 1;
}

static int cc_mul(int a, int b) { return a == 0 || b == 0 ? 0 : cc_exp[cc_log[a] + cc_log[b]]; }
static int cc_mod(long v) { v %= CC_Q - 1; return (int)(v < 0 ? v + CC_Q - 1 : v); }   /* % of Python */
static int cc_pow(int a, int k) { return a == 0 ? 0 : cc_exp[cc_mod((long)cc_log[a] * k)]; }
static int cc_div(int a, int b) { return a == 0 ? 0 : cc_exp[cc_mod((long)cc_log[a] - cc_log[b])]; }

/* the message: version tag, number of words, word indices; then the symbols */
static int cc_codeword(const int32_t *idx, int n, const int32_t *sym, int r, int32_t *c)
{
    c[0] = CC_VERSION_TAG;
    c[1] = n;
    for (int i = 0; i < n; i++)
        c[2 + i] = idx[i];
    for (int j = 0; j < r; j++)
        c[2 + n + j] = sym ? sym[j] : 0;
    return 2 + n + r;
}

int hw_cc_parity(const int32_t *idx, int n, int r, int32_t *out)
{
    if (n < 0 || n > 64 || r < 1 || r > 8)
        return -1;
    cc_init();
    int32_t g[9] = {1}, ng[9], rem[2 + 64 + 8];   /* g: r + 1 coefficients */
    int gl = 1;
    for (int j = 1; j <= r; j++) {   /* g(x) = (x - a)...(x - a^r) */
        const int root = cc_exp[j];
        for (int i = 0; i <= gl; i++)
            ng[i] = (i < gl ? g[i] : 0) ^ cc_mul(root, i > 0 ? g[i - 1] : 0);
        gl++;
        memcpy(g, ng, (size_t)gl * sizeof(int32_t));
    }
    const int len = cc_codeword(idx, n, NULL, r, rem);
    for (int i = 0; i < len - r; i++) {
        const int c = rem[i];
        if (c)
            for (int j = 1; j <= r; j++)
                rem[i + j] ^= cc_mul(g[j], c);
    }
    memcpy(out, rem + len - r, (size_t)r * sizeof(int32_t));
    return 0;
}

static void cc_syndromes(const int32_t *c, int len, int r, int32_t *out)
{
    for (int j = 1; j <= r; j++) {
        const int a = cc_exp[j];
        int s = 0;
        for (int i = 0; i < len; i++)
            s = cc_mul(s, a) ^ c[i];
        out[j - 1] = s;
    }
}

int hw_cc_syndromes(const int32_t *idx, int n, const int32_t *sym, int r, int32_t *out)
{
    if (n < 0 || n > 64 || r < 1 || r > 8)
        return -1;
    cc_init();
    int32_t c[2 + 64 + 8];
    cc_syndromes(c, cc_codeword(idx, n, sym, r, c), r, out);
    return 0;
}

/* checkcode._solve: Gauss-Jordan over GF(2^12) of a k x k system (k <= 8); 0 if singular */
static int cc_solve(int32_t a[8][9], int k, int32_t *x)
{
    for (int col = 0; col < k; col++) {
        int piv = -1;
        for (int i = col; i < k && piv < 0; i++)
            if (a[i][col])
                piv = i;
        if (piv < 0)
            return 0;
        int32_t t[9];
        memcpy(t, a[col], sizeof t);
        memcpy(a[col], a[piv], sizeof t);
        memcpy(a[piv], t, sizeof t);
        const int inv = cc_div(1, a[col][col]);
        for (int m = 0; m <= k; m++)
            a[col][m] = cc_mul(a[col][m], inv);
        for (int i = 0; i < k; i++)
            if (i != col && a[i][col]) {
                const int f = a[i][col];
                for (int m = 0; m <= k; m++)
                    a[i][m] ^= cc_mul(f, a[col][m]);
            }
    }
    for (int i = 0; i < k; i++)
        x[i] = a[i][k];
    return 1;
}

static int cc_in(const int32_t *v, int n, int x)
{
    for (int i = 0; i < n; i++)
        if (v[i] == x)
            return 1;
    return 0;
}

int hw_cc_decode(const int32_t *idx, int n, const int32_t *symbols_in, int r, const int32_t *erasures_in, int ne,
                 const int32_t *parity_erasures_in, int npe, int32_t *out_idx, int32_t *out_sym, int32_t *out_pos,
                 int *npos)
{
    cc_init();
    if (n < 1 || n > 64 || r < 1 || r > 8)
        return -1;
    const int N = 2 + n + r;
    int32_t sym[8], s[8], er[64 + 8], pe[8], erased[72], pos[73], c[2 + 64 + 8], best_c[2 + 64 + 8], best_pos[8];
    int ner = 0, npe_u = 0, nerased = 0, have = 0, best_np = 0;
    for (int i = 0; i < ne; i++)
        if (erasures_in[i] < 0 || erasures_in[i] >= n)
            return -1;
    for (int i = 0; i < npe; i++)
        if (parity_erasures_in[i] < 0 || parity_erasures_in[i] >= r)
            return -1;
    /* set(parity_erasures), sorted; symbols erased read as 0 (at most r distinct values) */
    for (int i = 0; i < npe; i++)
        if (!cc_in(pe, npe_u, parity_erasures_in[i]))
            pe[npe_u++] = parity_erasures_in[i];
    for (int a = 1; a < npe_u; a++)
        for (int b = a; b > 0 && pe[b] < pe[b - 1]; b--) { const int32_t t = pe[b]; pe[b] = pe[b - 1]; pe[b - 1] = t; }
    for (int j = 0; j < r; j++)
        sym[j] = cc_in(pe, npe_u, j) ? 0 : symbols_in[j];
    cc_syndromes(c, cc_codeword(idx, n, sym, r, c), r, s);
    /* sorted(set(erasures)); more erasures than symbols: none (f > r), before they would fill er */
    for (int i = 0; i < ne; i++)
        if (!cc_in(er, ner, erasures_in[i])) {
            if (ner + npe_u >= r)
                return 0;
            er[ner++] = erasures_in[i];
        }
    for (int a = 1; a < ner; a++)
        for (int b = a; b > 0 && er[b] < er[b - 1]; b--) { const int32_t t = er[b]; er[b] = er[b - 1]; er[b - 1] = t; }
    const int f = ner + npe_u;
    if (f > r)
        return 0;
    const int max_errors = (r - f) / 2;
    for (int i = 0; i < ner; i++)
        erased[nerased++] = 2 + er[i];
    for (int i = 0; i < npe_u; i++)
        erased[nerased++] = 2 + n + pe[i];
    /* candidates: no extra error, then one extra error at each free position */
    const int ncand = 1 + (max_errors >= 1 ? N - 2 : 0);
    for (int cand = 0; cand < ncand; cand++) {
        int np_ = nerased;
        memcpy(pos, erased, (size_t)nerased * sizeof(int32_t));
        if (cand > 0) {
            const int p = 2 + cand - 1;
            if (cc_in(erased, nerased, p))
                continue;
            pos[np_++] = p;
        }
        if (!np_) {
            int zero = 1;
            for (int j = 0; j < r; j++)
                zero &= s[j] == 0;
            if (zero && hw_bip39_checksum_ok(idx, n) == 1) {
                memcpy(out_idx, idx, (size_t)n * sizeof(int32_t));
                memcpy(out_sym, sym, (size_t)r * sizeof(int32_t));
                *npos = 0;
                return 1;
            }
            continue;
        }
        if (np_ > 8)
            continue;
        int32_t X[8], e[8], a[8][9];
        for (int i = 0; i < np_; i++)
            X[i] = cc_exp[N - 1 - pos[i]];
        for (int j = 1; j <= np_; j++) {
            for (int i = 0; i < np_; i++)
                a[j - 1][i] = cc_pow(X[i], j);
            a[j - 1][np_] = s[j - 1];
        }
        if (!cc_solve(a, np_, e))
            continue;
        int ok = 1;
        for (int j = np_ + 1; j <= r && ok; j++) {
            int sum = 0;
            for (int i = 0; i < np_; i++)
                sum ^= cc_mul(e[i], cc_pow(X[i], j));
            ok = s[j - 1] == sum;
        }
        for (int i = 0; i < np_ && ok; i++)
            if (!cc_in(erased, nerased, pos[i]) && e[i] == 0)
                ok = 0;
        if (!ok)
            continue;
        cc_codeword(idx, n, sym, r, c);
        for (int i = 0; i < np_; i++)
            c[pos[i]] ^= e[i];
        int words_ok = 1;
        for (int i = 0; i < n; i++)
            words_ok &= c[2 + i] < 2048;
        if (!words_ok || hw_bip39_checksum_ok(c + 2, n) != 1)
            continue;
        if (have)
            return 0;   /* more than one solution */
        have = 1;
        memcpy(best_c, c, (size_t)N * sizeof(int32_t));
        best_np = 0;
        for (int i = 0; i < np_; i++)
            if (e[i] && pos[i] < 2 + n)
                best_pos[best_np++] = pos[i] - 2;
        for (int a2 = 1; a2 < best_np; a2++)
            for (int b = a2; b > 0 && best_pos[b] < best_pos[b - 1]; b--) { const int32_t t = best_pos[b]; best_pos[b] = best_pos[b - 1]; best_pos[b - 1] = t; }
        if (cand == 0)
            break;
    }
    if (!have)
        return 0;
    memcpy(out_idx, best_c + 2, (size_t)n * sizeof(int32_t));
    memcpy(out_sym, best_c + 2 + n, (size_t)r * sizeof(int32_t));
    memcpy(out_pos, best_pos, (size_t)best_np * sizeof(int32_t));
    *npos = best_np;
    return 1;
}

/* the free reading of reader outputs: the sum over the frames of the best class (lp.max(0).sum(), float32) */
double hw_free_reading(const float *lp, int classes, int frames, int numpy2, float *work)
{
    for (int t = 0; t < frames; t++) {
        float m = lp[t];
        for (int k = 1; k < classes; k++) {
            const float v = lp[(size_t)k * frames + t];
            if (v > m || v != v)
                m = m != m ? m : v;   /* np.max: NaN propagates */
        }
        work[t] = m;
    }
    return (double)hw_sum_f_np_v(work, (size_t)frames, numpy2);
}

typedef struct {
    double score;
    int32_t parent, letter;
} cc_beam;

static int cc_cmp_beam(const void *pa, const void *pb, const void *context)
{
    (void)context;
    const double a = -((const cc_beam *)pa)->score, b = -((const cc_beam *)pb)->score;
    return a < b ? -1 : 0;
}

int hw_cc_top_beam(const double *letters, int length, int width, int32_t *codes, void *work, size_t work_size)
{
    hw_arena ar = hw_arena_of(work, work_size);
    cc_beam *levels = hw_take(&ar, (size_t)length * width * 16 * sizeof(cc_beam));
    cc_beam *tmp = hw_take(&ar, (size_t)width * 16 * sizeof(cc_beam));
    if (ar.failed || width < 1)
        return -1;
    int size = 1;
    const cc_beam root = {0.0, -1, -1};
    const cc_beam *prev = &root;
    for (int j = 0; j < length; j++) {
        double p[16];
        for (int c = 0; c < 16; c++) {
            const double v = letters[(size_t)j * 16 + c];
            p[c] = hw_log(v > 1e-30 || v != v ? v : 1e-30);   /* np.log(np.maximum(v, 1e-30)) */
        }
        cc_beam *level = levels + (size_t)j * width * 16;
        int m = 0;
        for (int i = 0; i < size; i++)
            for (int c = 0; c < 16; c++) {
                level[m].score = prev[i].score + p[c];
                level[m].parent = i;
                level[m].letter = c;
                m++;
            }
        hw_stable_sort(level, (size_t)m, sizeof(cc_beam), cc_cmp_beam, NULL, tmp);
        size = m < width ? m : width;
        prev = level;
    }
    for (int i = 0; i < size; i++) {
        int at = i;
        for (int j = length - 1; j >= 0; j--) {
            const cc_beam *e = levels + (size_t)j * width * 16 + at;
            codes[(size_t)i * length + j] = e->letter;
            at = e->parent;
        }
    }
    return size;
}

typedef struct {
    double a, i;
} al_start;

static int al_cmp_start(const void *pa, const void *pb, const void *context)
{
    (void)context;
    const al_start *a = pa, *b = pb;
    if (a->a != b->a)
        return a->a < b->a ? -1 : 1;
    return a->i < b->i ? -1 : 0;
}

int hw_aligned_columns(int n, int capacity, double *a0, double *a1, double *c, double *h, int64_t *px, int32_t *origin,
                       double piece_gap, double alignment, double min_rows_share, double min_cut_length,
                       double min_word_length, double same_line, int numpy2, int32_t *cells, int32_t *rows_out,
                       int32_t *records_out, void *work, size_t work_size)
{
    if (n < 4)
        return 0;
    hw_arena ar = hw_arena_of(work, work_size);
    int32_t *order = hw_take(&ar, (size_t)capacity * sizeof(int32_t)), *tmp = hw_take(&ar, (size_t)capacity * sizeof(int32_t));
    int32_t *row = hw_take(&ar, (size_t)n * sizeof(int32_t));
    int32_t *cur = hw_take(&ar, (size_t)capacity * sizeof(int32_t)), *next = hw_take(&ar, (size_t)capacity * sizeof(int32_t));
    int32_t *rs = hw_take(&ar, ((size_t)n + 1) * sizeof(int32_t)), *rl = hw_take(&ar, ((size_t)n + 1) * sizeof(int32_t));
    int32_t *cell = hw_take(&ar, (size_t)capacity * sizeof(int32_t)), *seen = hw_take(&ar, ((size_t)n + 1) * sizeof(int32_t));
    double *col = hw_take(&ar, (size_t)capacity * sizeof(double)), *v = hw_take(&ar, 2 * (size_t)capacity * sizeof(double));
    double *sc = hw_take(&ar, 2 * (size_t)capacity * sizeof(double));
    al_start *starts = hw_take(&ar, (size_t)capacity * sizeof(al_start)), *stmp = hw_take(&ar, (size_t)capacity * sizeof(al_start));
    if (ar.failed)
        return -1;
    int records = n;
    for (int i = 0; i < n; i++)
        origin[i] = i;
    double hm;
    memcpy(v, h, (size_t)n * sizeof(double));
    if (hw_median_np(v, (size_t)n, sc, &hm))
        hm = 0.0 / 0.0;
    /* rows across, then the pieces of each row (split_row with piece_gap) */
    for (int i = 0; i < n; i++)
        order[i] = i;
    hw_stable_sort(order, (size_t)n, sizeof(int32_t), gl_cmp_key, c, tmp);
    for (int i = 0; i < n; i++) {
        sc[i] = c[order[i]];
        sc[n + i] = h[order[i]];
    }
    const int nrows = hw_rows_across(sc, sc + n, n, hm, same_line, numpy2, row);
    if (nrows < 2)
        return 0;
    int at = 0, total = 0;
    for (int r = 0, i = 0; r < nrows; r++) {
        int k = 0;
        while (i + k < n && row[i + k] == r)
            k++;
        rs[r] = at;
        rl[r] = gl_split(order + i, k, a0, a1, c, h, px, piece_gap, hm, cur + at, tmp);
        at += rl[r];
        i += k;
    }
    total = at;
    /* columns: sorted (start, row) pairs, clusters of steps of at most alignment heights, kept if they start pieces of
       enough rows; a column starts at the least start of its cluster */
    int ns = 0;
    for (int r = 0; r < nrows; r++)
        for (int q = 0; q < rl[r]; q++) {
            starts[ns].a = a0[cur[rs[r] + q]];
            starts[ns].i = r;
            ns++;
        }
    hw_stable_sort(starts, (size_t)ns, sizeof(al_start), al_cmp_start, NULL, stmp);
    int m = 0;
    for (int s = 0; s < ns;) {
        int e = s + 1;
        while (e < ns && starts[e].a - starts[e - 1].a <= alignment * hm)
            e++;
        int distinct = 0;
        double least = starts[s].a;
        for (int r = 0; r < nrows; r++)
            seen[r] = 0;
        for (int q = s; q < e; q++) {
            if (!seen[(int)starts[q].i])
                seen[(int)starts[q].i] = 1, distinct++;
            least = starts[q].a < least ? starts[q].a : least;
        }
        if ((double)distinct >= min_rows_share * (double)nrows)
            col[m++] = least;
        s = e;
    }
    if (m < 2)
        return 0;
    /* a piece running over the start of the next column is cut there (Box.part) */
    for (int j = 1; j < m; j++) {
        int ne = 0;
        for (int q = 0; q < total; q++) {
            const int p = cur[q];
            if (col[j - 1] - alignment * hm <= a0[p] && a0[p] <= col[j - 1] + alignment * hm && a1[p] < col[j])
                v[ne++] = a1[p];
        }
        if (!ne)
            continue;
        double med;
        if (hw_median_np(v, (size_t)ne, sc, &med))
            med = 0.0 / 0.0;
        const double cut = (med + col[j]) / 2;
        int nat = 0;
        for (int r = 0; r < nrows; r++) {
            const int start = nat;
            for (int q = 0; q < rl[r]; q++) {
                const int p = cur[rs[r] + q];
                if (a0[p] < cut - min_cut_length * hm && a1[p] > col[j] + min_cut_length * hm) {
                    if (records + 2 > capacity)
                        return -1;
                    const double spans[2][2] = {{a0[p], cut}, {col[j], a1[p]}};
                    for (int part = 0; part < 2; part++) {
                        const int x = records++;
                        const long long rr = hw_round_np((double)px[p] * (spans[part][1] - spans[part][0]) / (a1[p] - a0[p]));
                        a0[x] = spans[part][0], a1[x] = spans[part][1], c[x] = c[p], h[x] = h[p];
                        px[x] = rr > 1 ? rr : 1;
                        origin[x] = origin[p];
                        next[nat++] = x;
                    }
                } else
                    next[nat++] = p;
            }
            rs[r] = start;
            rl[r] = nat - start;
        }
        memcpy(cur, next, (size_t)nat * sizeof(int32_t));
        total = nat;
    }
    /* grid: each piece in the last column starting before it (alignment heights of slack), merged there */
    for (int r = 0; r < nrows; r++) {
        int32_t *cl = cell + (size_t)r * m;
        for (int j = 0; j < m; j++)
            cl[j] = -1;
        for (int q = 0; q < rl[r]; q++) {
            const int p = cur[rs[r] + q];
            int j = 0;
            for (int t = 0; t < m; t++)
                if (col[t] <= a0[p] + alignment * hm)
                    j = t;
            if (cl[j] >= 0)
                gl_merge(a0, a1, c, h, px, cl[j], p);
            else
                cl[j] = p;
        }
        /* every row full but the last, which fills its first columns */
        int filled = 0;
        for (int j = 0; j < m; j++)
            filled += cl[j] >= 0;
        if (r < nrows - 1 && filled != m)
            return 0;
        if (r == nrows - 1 && filled != m) {
            for (int j = 0; j < m; j++)
                if ((j < filled) != (cl[j] >= 0))
                    return 0;
        }
    }
    for (int j = 0; j < m; j++) {
        int k = 0;
        for (int r = 0; r < nrows; r++) {
            const int p = cell[(size_t)r * m + j];
            if (p >= 0)
                v[k++] = a1[p] - a0[p];
        }
        double med;
        if (hw_median_np(v, (size_t)k, sc, &med))
            med = 0.0 / 0.0;
        if (med < min_word_length * hm)
            return 0;
    }
    memcpy(cells, cell, (size_t)nrows * m * sizeof(int32_t));
    *rows_out = nrows;
    *records_out = records;
    return m;
}

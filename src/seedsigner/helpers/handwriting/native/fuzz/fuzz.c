/*
 * Fuzzing targets of the harness in C : each target turns arbitrary bytes into valid
 * arguments of the functions of harness.c (sizes and values bounded as the Python callers bound them) and calls them.
 * Built with -fsanitize=address,undefined, a memory error or an undefined behaviour stops the run.
 *
 *   libFuzzer (clang):  make -C .. fuzz       then  ./fuzz_<target> [-max_total_time=N] [corpus]
 *   without libFuzzer:  make -C .. fuzz-gcc   then  ./fuzz_<target>_run N   (N pseudo-random inputs, seed fixed)
 *
 * Target chosen at compile time: -DHW_FUZZ_WORD, -DHW_FUZZ_READER, -DHW_FUZZ_CROP, -DHW_FUZZ_INK.
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "../handwriting.h"
#include "../harness.h"

/* ---------- reading of the input bytes ---------- */

typedef struct {
    const uint8_t *p;
    size_t n;
} input;

static uint32_t take_u32(input *in)
{
    uint32_t v = 0;
    for (int i = 0; i < 4; i++) {
        v = v << 8 | (in->n ? *in->p : 0);
        if (in->n) {
            in->p++;
            in->n--;
        }
    }
    return v;
}

static int take_int(input *in, int lo, int hi)   /* in [lo, hi] */
{
    return lo + (int)(take_u32(in) % (uint32_t)(hi - lo + 1));
}

static double take_real(input *in, double lo, double hi)
{
    return lo + (hi - lo) * (take_u32(in) / 4294967295.0);
}

static __attribute__((unused)) uint8_t take_byte(input *in)
{
    return (uint8_t)take_u32(in);
}

/* ---------- targets ---------- */

#ifdef HW_FUZZ_WORD
/* preprocess.locate_word, unread_ink, Image.reduce on a line of 1 to 420 rows and 1 to 1 400 columns */
static void run(input *in)
{
    const int h = take_int(in, 1, 420), w = take_int(in, 1, 1400), base = take_int(in, 0, 255),
              spread = take_int(in, 0, 255);
    uint8_t *gray = malloc((size_t)w * h);
    for (size_t i = 0; i < (size_t)w * h; i++)
        gray[i] = in->n ? (uint8_t)(base + (take_byte(in) % (spread + 1)) * (i % 3 ? 1 : -1)) : (uint8_t)base;
    hw_word_settings s = {take_int(in, 0, 1), 32, 256, 64, take_int(in, 0, 3) ? 3.0 : -1.0, 1.6};
    const size_t size = hw_word_work_size(w, h, &s);
    void *work = malloc(size);
    uint8_t *out = malloc(32 * 256);
    int box[4];
    double unread;
    hw_locate_word(gray, w, h, &s, work, size, out, box);
    hw_unread_ink(gray, w, h, take_real(in, 0.0, 1.0), &s, work, size, &unread);
    const int f = take_int(in, 1, 9);
    uint8_t *small = malloc((size_t)((w - 1) / f + 1) * ((h - 1) / f + 1));
    hw_reduce_l(gray, w, h, f, small);
    free(small);
    free(out);
    free(work);
    free(gray);
}
#endif

#ifdef HW_FUZZ_READER
/* decoder.merge_space, combine_forms, number_probabilities, fingerprint.digit_posteriors, forward,
   text_log_likelihood, numbers CTC, on outputs of 0 to 200 frames whose values may be -inf */

/* tables of fingerprint.Lattice for the prefixes "", "fp", "xfp", "mfp", "fingerprint" */
static const char *const PREFIXES[] = {"", "fp", "xfp", "mfp", "fingerprint"};
enum { COUNT = 5, LONGEST = 11 };

static void lattice_tables(int32_t *labels, double *valid, double *differs, int32_t *last, uint8_t *same,
                           int32_t *hexes)
{
    static const char *const hex = "0123456789abcdef";
    for (int c = 0; c < 16; c++)
        hexes[c] = c < 10 ? HW_FIRST_DIGIT + c : 1 + (hex[c] - 'a');
    for (int k = 0; k < COUNT; k++) {
        const char *p = PREFIXES[k];
        const int n = (int)strlen(p);
        for (int i = 0; i < LONGEST; i++) {
            labels[k * LONGEST + i] = i < n ? 1 + (p[i] - 'a') : 0;
            valid[k * LONGEST + i] = i < n;
            differs[k * LONGEST + i] = i < n && i > 0 && p[i] != p[i - 1];
        }
        last[k] = n - 1;
        for (int c = 0; c < 16; c++)
            same[k * 16 + c] = n > 0 && hexes[c] == labels[k * LONGEST + n - 1];
    }
}

static void run(input *in)
{
    const int frames = take_int(in, 0, 200), classes = take_int(in, 0, 1) ? HW_MAX_CLASSES : HW_NUM_CLASSES;
    float *lp = malloc(sizeof(float) * (size_t)classes * (frames + 1));
    for (size_t i = 0; i < (size_t)classes * frames; i++) {
        const uint32_t v = take_u32(in);
        lp[i] = v % 97 == 0 ? -__builtin_inff() : -(float)(v % 100000) / 256.0f;
    }
    float *merged = malloc(sizeof(float) * HW_NUM_CLASSES * (frames + 1));
    hw_merge_space(lp, classes, frames, merged);
    float full[64], shortf[64], out[64], lead[64];
    for (int i = 0; i < 64; i++) {
        full[i] = -(float)take_int(in, 0, 100000) / 64.0f;
        shortf[i] = take_int(in, 0, 2) ? -(float)take_int(in, 0, 100000) / 64.0f : -__builtin_inff();
    }
    hw_combine_forms(full, shortf, 64, (float)take_real(in, 0, 20), take_int(in, 0, 1), out, lead);
    if (frames) {
        const int count = take_int(in, 1, 24);
        double *work = malloc(hw_number_work_size(frames, count)), probabilities[24];
        hw_number_probabilities(lp, classes, frames, count, work, probabilities);
        free(work);
    }
    int32_t labels[COUNT * LONGEST], last[COUNT], hexes[16];
    double valid[COUNT * LONGEST], differs[COUNT * LONGEST];
    uint8_t same[COUNT * 16];
    lattice_tables(labels, valid, differs, last, same, hexes);
    const int length = take_int(in, 1, 9);
    double *work = malloc(hw_digit_posteriors_work_size(frames, length, COUNT, LONGEST));
    double ll, posterior[9 * 16];
    hw_digit_posteriors(lp, classes, frames, length, COUNT, LONGEST, labels, valid, differs, last, same, hexes, work,
                        &ll, posterior);
    free(work);
    const int batch = take_int(in, 1, 8);
    double *mask = malloc(sizeof(double) * batch * 8 * 16), totals[8];
    for (int i = 0; i < batch * 8 * 16; i++)
        mask[i] = take_int(in, 0, 3) == 0;
    work = malloc(hw_fp_forward_work_size(frames, batch, 8, COUNT, LONGEST));
    hw_fp_forward(lp, classes, frames, mask, batch, 8, COUNT, LONGEST, labels, valid, differs, last, same, hexes, work,
                  totals);
    free(work);
    free(mask);
    if (frames) {
        int32_t text[12];
        const int n = take_int(in, 1, 12);
        for (int i = 0; i < n; i++)
            text[i] = take_int(in, 1, HW_NUM_CLASSES - 1);
        double scratch[2 * 25];
        hw_text_log_likelihood(merged, frames, text, n, scratch);
        int32_t pairs[2 * 40], lengths[40], values[40];
        for (int i = 0; i < 40; i++) {
            pairs[2 * i] = HW_FIRST_DIGIT + take_int(in, 0, 9);
            pairs[2 * i + 1] = HW_FIRST_DIGIT + take_int(in, 0, 9);
            lengths[i] = take_int(in, 1, 2);
            values[i] = take_int(in, 0, 23);
        }
        double numbers[24], nwork[24 + 10];
        hw_number_ctc(merged, frames, 40, pairs, lengths, values, 24, nwork, numbers);
    }
    free(merged);
    free(lp);
}
#endif

#ifdef HW_FUZZ_CROP
/* boxes.rectified_crop: any quad (even degenerate or outside the photo) of a photo of 1 to 300 x 300 pixels */
static void run(input *in)
{
    const int w = take_int(in, 1, 300), h = take_int(in, 1, 300);
    uint8_t *photo = malloc((size_t)w * h);
    for (size_t i = 0; i < (size_t)w * h; i++)
        photo[i] = in->n ? take_byte(in) : (uint8_t)i;
    double quad[8];
    for (int i = 0; i < 8; i++)
        quad[i] = take_real(in, -400, 700);
    int cw, ch, size[2];
    hw_crop_size(quad, &cw, &ch);
    if ((long long)cw * ch <= 4 * 1024 * 1024) {
        uint8_t *out = malloc((size_t)cw * ch);
        hw_rectified_crop(photo, w, h, quad, take_int(in, 0, 255), cw * ch, out, size);
        free(out);
    }
    free(photo);
}
#endif

#ifdef HW_FUZZ_INK
/* ink.InkReach.columns on a strip of 1 to 80 rows and 1 to 900 columns */
static void run(input *in)
{
    const int rows = take_int(in, 1, 80), width = take_int(in, 1, 900);
    uint8_t *strip = malloc((size_t)rows * width);
    for (size_t i = 0; i < (size_t)rows * width; i++)
        strip[i] = in->n ? take_byte(in) : (uint8_t)(i * 7);
    hw_ink_settings s = {take_int(in, 0, 1), 0.5, take_real(in, 0, 60), 2.0, 0.95, 0.15, 0.5};
    const size_t size = hw_ink_work_size(rows, width);
    void *work = malloc(size);
    uint8_t *inked = malloc(width), *dark = malloc(width);
    double *middle = malloc(sizeof(double) * width);
    const int top = take_int(in, -5, rows + 5), bottom = take_int(in, -5, rows + 5);
    const int c0 = take_int(in, -5, width + 5), c1 = take_int(in, -5, width + 5);
    hw_ink_columns(strip, rows, width, top, bottom, c0, c1, &s, work, size, inked, dark, middle);
    free(middle);
    free(dark);
    free(inked);
    free(work);
    free(strip);
}
#endif

/* ---------- entry points ---------- */

#ifdef HW_FUZZ_STANDALONE
#include <stdio.h>
/* N inputs of pseudo-random bytes (xorshift, fixed seed), of 0 to 64 KB */
int main(int argc, char **argv)
{
    const long n = argc > 1 ? atol(argv[1]) : 1000;
    uint64_t s = argc > 2 ? strtoull(argv[2], NULL, 10) : 88172645463325252ull;
    uint8_t *buffer = malloc(1 << 16);
    for (long k = 0; k < n; k++) {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        const size_t size = (size_t)(s % (1 << 16));
        for (size_t i = 0; i < size; i++) {
            s ^= s << 13; s ^= s >> 7; s ^= s << 17;
            buffer[i] = (uint8_t)(s >> 32);
        }
        input in = {buffer, size};
        run(&in);
    }
    free(buffer);
    printf("%ld entries\n", n);
    return 0;
}
#else
int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size)
{
    input in = {data, size};
    run(&in);
    return 0;
}
#endif

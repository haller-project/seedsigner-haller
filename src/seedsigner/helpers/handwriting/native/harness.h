/*
 * Harness of the handwriting reader ported to C: the
 * same operations in the same order as the Python modules of the package,
 * with the same results bit for bit. Compiled into libhandwriting.so with
 * handwriting.c; no allocation (work buffers given by the caller) and no
 * function of the C math library, for the ESP32-P4.
 *
 * The Python reference does not give the same bits under numpy 1 and
 * numpy 2 (promotion of Python scalars, NEP 50): the functions take the
 * semantics to follow (numpy2 = 0 for numpy 1, as on the Raspberry Pi).
 */
#ifndef HW_HARNESS_H
#define HW_HARNESS_H

#include <stddef.h>
#include <stdint.h>

/*
 * Image.reduce(factor) of Pillow for a grayscale image (h x w bytes), square
 * factor >= 1 (libImaging/Reduce.c, unchanged from Pillow 9.4 to 13.0, with
 * its specialized loops for factors 2 to 5 and the partial last row and
 * column). out: ((h - 1) / factor + 1) x ((w - 1) / factor + 1) bytes.
 */
void hw_reduce_l(const uint8_t *in, int w, int h, int factor, uint8_t *out);

/*
 * Settings of preprocess.py (module constants, read at each call on the
 * Python side so that a bench may change them).
 */
typedef struct {
    int numpy2;                /* semantics of numpy 2 (1) or numpy 1 (0) */
    int input_height;          /* INPUT_HEIGHT */
    int max_input_width;       /* MAX_INPUT_WIDTH */
    int working_height;        /* WORKING_HEIGHT */
    double rule_text_heights;  /* RULE_TEXT_HEIGHTS, or < 0 for None */
    double rule_crop_heights;  /* RULE_CROP_HEIGHTS */
} hw_word_settings;

/*
 * preprocess.locate_word of a grayscale line (h x w bytes): the ink map of
 * the word (input_height rows of width bytes, written contiguously to out,
 * width returned) and its box (left, top, right, bottom) in line
 * coordinates. Returns 0 if no word is found (None), -1 for an invalid
 * argument or too small a work. out: input_height x max_input_width bytes.
 * hw_word_work_size: bytes of work for a line of these sizes.
 */
size_t hw_word_work_size(int w, int h, const hw_word_settings *s);
int hw_locate_word(const uint8_t *gray, int w, int h, const hw_word_settings *s, void *work, size_t work_size,
                   uint8_t *out, int *box);

/*
 * preprocess.unread_ink(line, share) of a grayscale line (h x w bytes),
 * written to *out. Returns 0, or -1 for an invalid argument or too small a
 * work (hw_word_work_size).
 */
int hw_unread_ink(const uint8_t *gray, int w, int h, double share, const hw_word_settings *s, void *work,
                  size_t work_size, double *out);


/*
 * decoder.merge_space: the HW_NUM_CLASSES x frames log-probabilities of
 * outputs of `classes` rows (float32), the space of a multitask reader
 * merged into the blank (np.logaddexp in float32, as numpy computes it).
 */
void hw_merge_space(const float *lp, int classes, int frames, float *out);

/*
 * decoder.combine_forms of n words: scores (out) and leads of the
 * abbreviated forms (penalty already in float32; abbreviations: the module
 * switch ABBREVIATIONS).
 */
void hw_combine_forms(const float *full, const float *shortf, int n, float penalty, int abbreviations, float *out,
                      float *lead);

/*
 * decoder.number_probabilities of numbers 1 to count (out, doubles) on the
 * outputs lp (classes x frames, float32). work: hw_number_work_size bytes.
 */
size_t hw_number_work_size(int frames, int count);
void hw_number_probabilities(const float *lp, int classes, int frames, int count, double *work, double *out);

/*
 * fingerprint.digit_posteriors on the outputs lp (classes x frames,
 * float32): log-likelihood and (length x 16) posteriors, the lattice tables
 * being those of fingerprint.Lattice (count prefixes of at most longest
 * letters; see hw_fp_lattice). work: hw_digit_posteriors_work_size bytes.
 */
size_t hw_digit_posteriors_work_size(int frames, int length, int count, int longest);
int hw_digit_posteriors(const float *lp, int classes, int frames, int length, int count, int longest,
                        const int32_t *labels, const double *valid, const double *differs, const int32_t *last,
                        const uint8_t *same_as_last, const int32_t *hex_classes, double *work,
                        double *log_likelihood, double *posterior);

/*
 * boxes.rectified_crop of a grayscale photo (h x w bytes): the quad (x, y of
 * its 4 corners, clockwise from the top left, doubles) cut out and
 * straightened, as Image.transform(PERSPECTIVE, BILINEAR, fillcolor=fill)
 * of Pillow does it (Geometry.c, the same from Pillow 10.0 to 13.0) with
 * the coefficients of page.homography. size: width and height of the crop
 * (hw_crop_size); out: at least capacity bytes. Returns 0, 1 for a singular
 * system (Python falls back), 2 if the crop exceeds capacity.
 * hw_homography: page.homography of 4 points (src, dst as x, y pairs).
 * hw_transform_perspective: the transform alone, coefficients a[8].
 */
void hw_crop_size(const double *quad, int *w, int *h);
int hw_homography(const double *src, const double *dst, double *coefficients);
void hw_transform_perspective(const uint8_t *in, int w, int h, const double *a, int ow, int oh, int fill,
                              uint8_t *out);
int hw_rectified_crop(const uint8_t *photo, int w, int h, const double *quad, int fill, int capacity, uint8_t *out,
                      int *size);

/*
 * ink.InkReach.columns of a strip (rows x width gray levels, bytes): inked
 * and dark columns (bytes 0 or 1) and the height of the strokes of each
 * column (InkReach.middle, NaN without ink). top, bottom: rows of the
 * central band; c0, c1: columns of the reference part (numpy slices).
 * Returns 1, 0 if the strip has too little contrast (None), -1 for an
 * invalid argument. work: hw_ink_work_size bytes.
 */
typedef struct {
    int numpy2;
    double level, contrast, rule, dark, thick, edge;   /* INK_LEVEL, INK_CONTRAST, INK_RULE, INK_DARK, INK_THICK, INK_EDGE */
} hw_ink_settings;

size_t hw_ink_work_size(int rows, int width);
int hw_ink_columns(const uint8_t *strip, int rows, int width, int top, int bottom, int c0, int c1,
                   const hw_ink_settings *s, void *work, size_t work_size, uint8_t *inked, uint8_t *dark,
                   double *middle);

/*
 * fingerprint.forward on the outputs lp (classes x frames, float32): the
 * log-likelihood of the line under each of `batch` masks (batch x length x
 * 16 doubles, 0 or 1), written to out. Tables: see hw_digit_posteriors.
 * work: hw_fp_forward_work_size bytes.
 */
size_t hw_fp_forward_work_size(int frames, int batch, int length, int count, int longest);
void hw_fp_forward(const float *lp, int classes, int frames, const double *mask, int batch, int length, int count,
                   int longest, const int32_t *labels, const double *valid, const double *differs,
                   const int32_t *last, const uint8_t *same_as_last, const int32_t *hex_classes, double *work,
                   double *out);

/*
 * fingerprint.text_log_likelihood of a text of `length` labels (classes) on
 * merged outputs lp (HW_NUM_CLASSES x frames, float32). work: 2 * (2 *
 * length + 1) doubles.
 * hw_number_ctc: numbers.number_probabilities after the reading of the ink:
 * probabilities of the values 1 to max_number (out) from the CTC
 * probability of `count` digit strings (labels: 2 classes each, lengths 1
 * or 2; values: value - 1 of each). work: max_number + 10 doubles.
 */
double hw_text_log_likelihood(const float *lp, int frames, const int32_t *labels, int length, double *work);
void hw_number_ctc(const float *lp, int frames, int count, const int32_t *labels, const int32_t *lengths,
                   const int32_t *values, int max_number, double *work, double *out);

/* Entry points of the tests of the base library (hw_base.h): np.median (float64, float32), mean, float32 sum,
   stable argsort. */
int hw_test_median(const double *x, int n, double *work, double *out);
int hw_test_median_f(const float *x, int n, float *work, float *out);
double hw_test_mean(const double *x, int n);
float hw_test_sum_f(const float *x, int n);
void hw_test_argsort(const double *keys, int n, int32_t *out, int32_t *tmp);

/*
 * Trace of the intermediate state of the modules (hw_base.h, HW_TRACE): hw_trace_begin sets the buffer that
 * receives the records until hw_trace_end, which returns the bytes used and the number of records dropped (buffer
 * full). Read by native.trace on the Python side. One trace at a time (not thread safe).
 */
void hw_trace_begin(void *buffer, size_t size);
size_t hw_trace_end(int *dropped);

#endif
